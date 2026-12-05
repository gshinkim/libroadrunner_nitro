//! Python bindings (module `roadrunner_nitro`).
use crate::model::{EventDef, Key, Model, Rows, Rules, Work};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};
use rayon::prelude::*;

/// Compiled reaction network (Rust engine).
///
/// Model(species, init, volumes, reactions, rates, stoich, param_names, param_values,
///       rate_rules=None, assignment_rules=None, events=None)
///   species/init/volumes: floating species, initial concentrations, compartment volumes.
///   rates: kinetic-law formulas (amount/time) over species concentrations, parameters, `time`.
///   stoich: (nSpecies, nReactions).
///   rate_rules: [(target, formula)]; target is a reaction-less species (formula: conc/time) or a
///     parameter, which then becomes ODE state (appended to state_ids).
///   assignment_rules: [(id, formula)]: extra output variables.
///   events: [(trigger, [(target, formula)], delay|None, priority|None, initial_value, persistent,
///     use_values_from_trigger_time)]; targets are species (concentration) or parameters.
///
/// state_ids = species + promoted rate-rule parameters (columns of states, rows of `jacobian`).
/// output_ids = state_ids + assignment-rule ids + reaction ids (rates) + parameters + 'time'.
/// Formulas must not reference assignment-rule ids (inline them).
#[pyclass(frozen, name = "Model")]
pub(crate) struct PyModel { pub(crate) m: Model, pool: std::sync::Mutex<Vec<Work>>, names: std::sync::OnceLock<Vec<Py<PyString>>> }

fn verr(e: String) -> PyErr { PyValueError::new_err(e) }

/// Pre-resolved key or output ids (Model.resolve_keys / Model.resolve_outputs): skips per-call
/// string conversion and lookup in simulate_one.
#[pyclass(frozen)]
struct Resolved { keys: Vec<Key>, outs: Vec<u32> }

fn keys_of(m: &Model, k: &Bound<'_, PyAny>) -> PyResult<Vec<Key>> {
    match k.cast::<Resolved>() {
        Ok(r) => Ok(r.get().keys.clone()),
        Err(_) => m.resolve(&k.extract::<Vec<String>>()?).map_err(verr),
    }
}

type PyEvent = (String, Vec<(String, String)>, Option<String>, Option<String>, bool, bool, bool, Vec<Option<String>>, Vec<(String, String)>);

/// Run f(work, sample) for 0..n: serially for threads=1, else on rayon (all cores for None).
fn run_batch(m: &Model, n: usize, threads: Option<usize>, f: impl Fn(&mut Work, usize) + Sync + Send) -> PyResult<()> {
    match threads {
        Some(0) => Err(verr("threads must be >= 1".into())),
        Some(1) => { let mut w = m.work(); (0..n).for_each(|i| f(&mut w, i)); Ok(()) }
        None => { m.par(n, f); Ok(()) }
        Some(t) => {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(t).build().map_err(|e| verr(e.to_string()))?;
            pool.install(|| (0..n).into_par_iter().with_min_len(4).for_each_init(|| m.work(), |w, i| f(w, i)));
            Ok(())
        }
    }
}

fn arr<'py>(py: Python<'py>, v: Vec<f64>, shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    Ok(PyArray1::from_vec(py, v).reshape(shape)?.into_any())
}

struct Batch { keys: Vec<Key>, vals: Vec<f64>, n: usize }

fn check_times(times: PyReadonlyArray1<f64>) -> PyResult<Vec<f64>> {
    let times: Vec<f64> = times.as_array().iter().copied().collect();
    if times.is_empty() || times.windows(2).any(|t| !(t[1] >= t[0])) {
        return Err(verr("times must be non-empty and non-decreasing".into()));
    }
    Ok(times)
}

impl PyModel {
    fn batch(&self, keys: Vec<String>, values: PyReadonlyArray2<f64>) -> PyResult<Batch> {
        let keys = self.m.resolve(&keys).map_err(verr)?;
        let a = values.as_array();
        let (n, k) = a.dim();
        if k != keys.len() { return Err(verr(format!("values has {k} columns but {} keys", keys.len()))); }
        Ok(Batch { keys, vals: a.iter().copied().collect(), n })
    }

    /// Output registers for `outputs` (default: floating species).
    fn outs(&self, outputs: Option<Vec<String>>) -> PyResult<Vec<u32>> {
        match outputs {
            None => Ok((0..self.m.ns as u32).collect()),
            Some(ids) => self.m.output_regs(&ids).map_err(verr),
        }
    }

    /// Time courses (ODE, or SSA with seed) for every sample -> (n, T, len(outs)), NaN rows on failure.
    #[allow(clippy::too_many_arguments)]
    fn time_courses<'py>(&self, py: Python<'py>, keys: Vec<String>, values: PyReadonlyArray2<f64>,
                         times: PyReadonlyArray1<f64>, threads: Option<usize>, outputs: Option<Vec<String>>,
                         ode: Option<(f64, f64)>, seed: u64, atol_scale: Option<Vec<f64>>) -> PyResult<Bound<'py, PyAny>> {
        let b = self.batch(keys, values)?;
        if atol_scale.as_ref().is_some_and(|a| a.len() != self.m.nx) { return Err(verr("atol_scale must have one entry per state".into())); }
        let times = check_times(times)?;
        let outs = self.outs(outputs)?;
        let m = &self.m;
        let (no, nt, n, nk) = (outs.len(), times.len(), b.n, b.keys.len());
        let mut out = vec![f64::NAN; n * nt * no];
        py.detach(|| {
            let rows = Rows::new(&mut out, nt * no);
            run_batch(m, n, threads, |w, i| {
                let r = unsafe { rows.row(i) }; // SAFETY: one row per sample
                m.load(w, &b.keys, &b.vals[i * nk..(i + 1) * nk]);
                match &atol_scale { Some(a) => w.atol_scale.copy_from_slice(a), None => w.atol_scale.fill(1.0) }
                let ok = match ode {
                    Some((rtol, atol)) => { m.reseed(w, seed.wrapping_add(i as u64)); m.simulate(w, &times, rtol, atol, &outs, r) }
                    None => m.gillespie(w, &times, seed.wrapping_add(i as u64), &outs, r),
                };
                if !ok { r.fill(f64::NAN); }
            })
        })?;
        arr(py, out, &[n, nt, no])
    }

    /// Steady states (+ optional MCA) for every sample. Returns flat buffers.
    fn solve(&self, py: Python<'_>, b: &Batch, threads: Option<usize>, mca: bool) -> PyResult<Vec<Vec<f64>>> {
        let m = &self.m;
        let (nx, ns, nr, n, nk) = (m.nx, m.ns, m.nr, b.n, b.keys.len());
        let sizes = [nx, nr, nr * nx, 1, ns * nr, nr * nr, ns * nr, nr * nr, nr * ns];
        let nbuf = if mca { 9 } else { 4 };
        let mut bufs: Vec<Vec<f64>> = sizes[..nbuf].iter().map(|&s| vec![f64::NAN; s * n]).collect();
        py.detach(|| {
            let rows: Vec<Rows> = bufs.iter_mut().zip(sizes).map(|(v, s)| Rows::new(v, s)).collect();
            run_batch(m, n, threads, |w, i| {
                // SAFETY: sample i writes only row i of each buffer.
                let r = |q: usize| unsafe { rows[q].row(i) };
                m.load(w, &b.keys, &b.vals[i * nk..(i + 1) * nk]);
                let mut ok = m.steady_state(w);
                if ok && mca {
                    ok = m.mca(w, r(2), r(4), r(5), r(6), r(7), r(8));
                } else if ok {
                    m.elasticity_into(w, r(2));
                }
                if ok {
                    r(0).copy_from_slice(&w.s);
                    r(1).copy_from_slice(&w.v[..nr]);
                    r(3)[0] = 1.0;
                } else {
                    for q in [2, 4, 5, 6, 7, 8] { if q < rows.len() { r(q).fill(f64::NAN); } }
                }
            })
        })?;
        Ok(bufs)
    }
}

#[pymethods]
impl PyModel {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (species, init, volumes, reactions, rates, stoich, param_names, param_values,
                        rate_rules=None, assignment_rules=None, events=None, delays=None, algebraic=None))]
    fn new(species: Vec<String>, init: Vec<f64>, volumes: Vec<f64>, reactions: Vec<String>, rates: Vec<String>,
           stoich: PyReadonlyArray2<f64>, param_names: Vec<String>, param_values: Vec<f64>,
           rate_rules: Option<Vec<(String, String)>>, assignment_rules: Option<Vec<(String, String)>>,
           events: Option<Vec<PyEvent>>, delays: Option<Vec<(String, String, String, String)>>,
           algebraic: Option<Vec<String>>) -> PyResult<Self> {
        let a = stoich.as_array();
        if a.dim() != (species.len(), reactions.len()) {
            return Err(verr(format!("stoich shape {:?} != (nSpecies, nReactions)", a.dim())));
        }
        let st = a.iter().copied().collect();
        let x = Rules {
            rate: rate_rules.unwrap_or_default(),
            assign: assignment_rules.unwrap_or_default(),
            events: events.unwrap_or_default().into_iter().map(|(trigger, assign, delay, priority, initial_value, persistent, u, div, rescale)|
                EventDef { trigger, assign, delay, priority, initial_value, persistent, use_trigger_values: u, div, rescale }).collect(),
            delays: delays.unwrap_or_default(),
            algebraic: algebraic.unwrap_or_default(),
        };
        Model::new(species, init, volumes, reactions, rates, st, param_names, param_values, x)
            .map(|m| PyModel { m, pool: Default::default(), names: Default::default() }).map_err(verr)
    }

    /// Resolved keys for simulate_one (same as passing the id list, without per-call lookup).
    fn resolve_keys(&self, keys: Vec<String>) -> PyResult<Resolved> {
        Ok(Resolved { keys: self.m.resolve(&keys).map_err(verr)?, outs: vec![] })
    }

    /// Resolved outputs for simulate_one.
    fn resolve_outputs(&self, outputs: Vec<String>) -> PyResult<Resolved> {
        Ok(Resolved { keys: vec![], outs: self.m.output_regs(&outputs).map_err(verr)? })
    }

    #[getter]
    fn state_ids(&self) -> Vec<String> { self.m.state_ids.clone() }
    #[getter]
    fn output_ids(&self) -> Vec<String> { self.m.outputs.iter().map(|o| o.0.clone()).collect() }

    #[getter]
    fn species(&self) -> Vec<String> { self.m.species.clone() }
    #[getter]
    fn reactions(&self) -> Vec<String> { self.m.reactions.clone() }

    /// (NR, L, indep): reduced stoichiometry, link matrix (rows in state_ids order), independent states.
    /// With rate rules the columns are reactions + one unit column per rate rule.
    fn conservation<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Vec<usize>)> {
        let m = &self.m;
        let (ns, nr, ni) = (m.nx, m.nv, m.ni());
        let nrm: Vec<f64> = m.indep.iter().flat_map(|&i| m.stoich[i * nr..(i + 1) * nr].iter().copied()).collect();
        let mut l = vec![0.0; ns * ni];
        for (b, &i) in m.indep.iter().enumerate() { l[i * ni + b] = 1.0; }
        for (d, &i) in m.dep.iter().enumerate() { l[i * ni..(i + 1) * ni].copy_from_slice(&m.l0[d * ni..(d + 1) * ni]); }
        Ok((arr(py, nrm, &[ni, nr])?, arr(py, l, &[ns, ni])?, m.indep.clone()))
    }

    /// (S[n, nState], v[n, nReactions], E[n, nReactions, nState], ok[n]) at steady state for each
    /// sample row (events ignored, rate-rule states solved too; ok=False if singular/not found).
    #[pyo3(signature = (keys, values, threads=None))]
    fn steady_state_batch<'py>(&self, py: Python<'py>, keys: Vec<String>, values: PyReadonlyArray2<f64>,
                               threads: Option<usize>) -> PyResult<Bound<'py, PyAny>> {
        let b = self.batch(keys, values)?;
        let (ns, nr, n) = (self.m.nx, self.m.nr, b.n);
        let mut o = self.solve(py, &b, threads, false)?.into_iter();
        let mut nx = || o.next().unwrap();
        let (s, v, e, ok) = (nx(), nx(), nx(), nx());
        let ok: Vec<bool> = ok.iter().map(|&x| x == 1.0).collect();
        Ok((arr(py, s, &[n, ns])?, arr(py, v, &[n, nr])?, arr(py, e, &[n, nr, ns])?, PyArray1::from_vec(py, ok))
            .into_pyobject(py)?.into_any())
    }

    /// dict(ccc, fcc, elasticities, uccc, ufcc, S, v, ok). S is the full state (state_ids); the
    /// coefficients cover species x reactions. With rate rules, as roadrunner: steady state of the
    /// whole system, then MCA of the reaction network with rate-rule states held at their values.
    #[pyo3(signature = (keys, values, threads=None))]
    fn mca_batch<'py>(&self, py: Python<'py>, keys: Vec<String>, values: PyReadonlyArray2<f64>,
                      threads: Option<usize>) -> PyResult<Bound<'py, PyDict>> {
        let b = self.batch(keys, values)?;
        let (nx, ns, nr, n) = (self.m.nx, self.m.ns, self.m.nr, b.n);
        let o = self.solve(py, &b, threads, true)?;
        let [s, v, _e, ok, uc, uf, cc, fc, el]: [Vec<f64>; 9] = o.try_into().unwrap();
        let d = PyDict::new(py);
        d.set_item("ccc", arr(py, cc, &[n, ns, nr])?)?;
        d.set_item("fcc", arr(py, fc, &[n, nr, nr])?)?;
        d.set_item("elasticities", arr(py, el, &[n, nr, ns])?)?;
        d.set_item("uccc", arr(py, uc, &[n, ns, nr])?)?;
        d.set_item("ufcc", arr(py, uf, &[n, nr, nr])?)?;
        d.set_item("S", arr(py, s, &[n, nx])?)?;
        d.set_item("v", arr(py, v, &[n, nr])?)?;
        d.set_item("ok", PyArray1::from_vec(py, ok.iter().map(|&x| x == 1.0).collect::<Vec<bool>>()))?;
        Ok(d)
    }

    /// (n, len(times), len(outputs)) time courses (solver as in simulate, events root-located);
    /// outputs default to the floating species (concentrations). NaN rows where integration failed.
    /// atol_scale: per-state multipliers of atol, as in Session.advance.
    #[pyo3(signature = (keys, values, times, threads=None, rtol=1e-6, atol=1e-12, outputs=None, atol_scale=None, seed=0))]
    #[allow(clippy::too_many_arguments)]
    fn simulate_batch<'py>(&self, py: Python<'py>, keys: Vec<String>, values: PyReadonlyArray2<f64>,
                           times: PyReadonlyArray1<f64>, threads: Option<usize>, rtol: f64, atol: f64,
                           outputs: Option<Vec<String>>, atol_scale: Option<Vec<f64>>, seed: u64) -> PyResult<Bound<'py, PyAny>> {
        self.time_courses(py, keys, values, times, threads, outputs, Some((rtol, atol)), seed, atol_scale)
    }

    /// One time course -> (trajectory[len(times), len(outputs)], final) where final maps every
    /// output id (states, rules, rates, parameters incl. event-changed ones, time) to its value at
    /// times[-1]. Raises RuntimeError if integration fails.
    /// event_state: None (events start fresh, returns a 2-tuple) or the state returned by a previous
    /// call (an empty tuple () starts fresh) to continue as consecutive roadrunner simulate calls do;
    /// then returns (trajectory, final, event_state) with event_state = (trigger values,
    /// [(time, event index, values fixed at trigger time)]) for the next call.
    /// final_array=True gives final as an array in output_ids order instead of a dict.
    /// atol_scale: per-state (state_ids) multipliers of atol, as roadrunner's CVODE scales a scalar
    /// atol by the initial values.
    #[pyo3(signature = (keys, values, times, outputs=None, rtol=1e-6, atol=1e-12, event_state=None, final_array=false, atol_scale=None))]
    #[allow(clippy::too_many_arguments)]
    fn simulate_one<'py>(&self, py: Python<'py>, keys: Bound<'py, PyAny>, values: Vec<f64>, times: PyReadonlyArray1<f64>,
                         outputs: Option<Bound<'py, PyAny>>, rtol: f64, atol: f64, event_state: Option<Bound<'py, PyAny>>,
                         final_array: bool, atol_scale: Option<PyReadonlyArray1<f64>>) -> PyResult<Bound<'py, PyAny>> {
        let m = &self.m;
        let keys = keys_of(m, &keys)?;
        if values.len() != keys.len() { return Err(verr("values and keys differ in length".into())); }
        let times = check_times(times)?;
        let outs = match outputs {
            Some(o) => match o.cast::<Resolved>() { Ok(r) => r.get().outs.clone(), Err(_) => self.outs(Some(o.extract()?))? },
            None => self.outs(None)?,
        };
        let all: Vec<u32> = m.outputs.iter().map(|o| o.1).collect();
        let (no, nt) = (outs.len(), times.len());
        let mut out = vec![0.0; nt * no];
        let mut fin = vec![0.0; all.len()];
        let mut w = self.pool.lock().unwrap().pop().unwrap_or_else(|| m.work()); // reuse workspaces across calls
        match &atol_scale {
            Some(a) if a.len()? != m.nx => return Err(verr("atol_scale must have one entry per state".into())),
            Some(a) => w.atol_scale.copy_from_slice(a.as_slice()?),
            None => w.atol_scale.fill(1.0),
        }
        let cont = match &event_state {
            None => false,
            Some(e) if e.len()? == 0 => { m.events_reset(&mut w); true }
            Some(e) => {
                let (prev, pend): (Vec<bool>, Vec<(f64, usize, Vec<f64>)>) = e.extract()?;
                m.set_event_state(&mut w, prev, pend).map_err(verr)?;
                true
            }
        };
        let ok = py.detach(|| {
            m.load(&mut w, &keys, &values);
            let ok = if cont { m.simulate_cont(&mut w, &times, rtol, atol, &outs, &mut out) }
                     else { m.simulate(&mut w, &times, rtol, atol, &outs, &mut out) };
            if ok { m.record(&mut w, times[nt - 1], &all, &mut fin); }
            ok
        });
        let es = m.event_state(&w);
        self.pool.lock().unwrap().push(w);
        if !ok { return Err(PyRuntimeError::new_err("roadrunner_nitro: integration failed")); }
        let d = if final_array { PyArray1::from_vec(py, fin).into_any() } else {
            let names = self.names.get_or_init(|| m.outputs.iter().map(|o| PyString::intern(py, &o.0).unbind()).collect());
            let d = PyDict::new(py);
            for (o, x) in names.iter().zip(fin) { d.set_item(o.bind(py), x)?; }
            d.into_any()
        };
        let y = arr(py, out, &[nt, no])?;
        Ok(if cont { (y, d, es).into_pyobject(py)?.into_any() } else { (y, d).into_pyobject(py)?.into_any() })
    }

    /// Outputs (all, in output_ids order, or `outputs`) at the keyed state and `time`, without integrating.
    #[pyo3(signature = (keys, values, time=0.0, outputs=None))]
    fn outputs_at<'py>(&self, py: Python<'py>, keys: Bound<'py, PyAny>, values: Vec<f64>, time: f64,
                       outputs: Option<Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
        let m = &self.m;
        let keys = keys_of(m, &keys)?;
        if values.len() != keys.len() { return Err(verr("values and keys differ in length".into())); }
        let outs = match outputs {
            Some(o) => match o.cast::<Resolved>() { Ok(r) => r.get().outs.clone(), Err(_) => self.outs(Some(o.extract()?))? },
            None => m.outputs.iter().map(|o| o.1).collect(),
        };
        let mut w = self.pool.lock().unwrap().pop().unwrap_or_else(|| m.work());
        let mut row = vec![0.0; outs.len()];
        m.load(&mut w, &keys, &values);
        m.record(&mut w, time, &outs, &mut row);
        self.pool.lock().unwrap().push(w);
        Ok(PyArray1::from_vec(py, row).into_any())
    }

    /// (n, len(times), len(outputs)) Gillespie direct-method trajectories (outputs as concentrations).
    /// Sample i uses an xoshiro256++ stream seeded from seed + i (seed=None: from the clock).
    #[pyo3(signature = (keys, values, times, seed=None, threads=None, outputs=None))]
    #[allow(clippy::too_many_arguments)]
    fn gillespie_batch<'py>(&self, py: Python<'py>, keys: Vec<String>, values: PyReadonlyArray2<f64>,
                            times: PyReadonlyArray1<f64>, seed: Option<u64>, threads: Option<usize>,
                            outputs: Option<Vec<String>>) -> PyResult<Bound<'py, PyAny>> {
        if self.m.has_algebraic() { return Err(verr("gillespie_batch: algebraic rules are not supported".into())); }
        let seed = seed.unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64));
        self.time_courses(py, keys, values, times, threads, outputs, None, seed, None)
    }

    /// Full Jacobian d(dx/dt)/dx (nState x nState, concentrations, state_ids order) at the state
    /// given by the model values overridden by keys/values, at `time`. Exact (symbolic) derivatives.
    #[pyo3(signature = (keys, values, time=0.0))]
    fn jacobian<'py>(&self, py: Python<'py>, keys: Vec<String>, values: Vec<f64>, time: f64) -> PyResult<Bound<'py, PyAny>> {
        let m = &self.m;
        let keys = m.resolve(&keys).map_err(verr)?;
        if values.len() != keys.len() { return Err(verr("values and keys differ in length".into())); }
        let mut w = m.work();
        m.load(&mut w, &keys, &values);
        let mut j = vec![0.0; m.nx * m.nx];
        m.jacobian(&mut w, time, &mut j);
        arr(py, j, &[m.nx, m.nx])
    }
}

/// A running simulation of one Model: keeps the event state (trigger values, pending delayed
/// events) between advance() calls, as consecutive roadrunner simulate/oneStep calls do.
///
/// Session(model); advance(keys, values, times, outputs=None, rtol=1e-6, atol=1e-12, atol_scale=None)
///   -> (trajectory[len(times), len(outputs)], final values of all outputs in output_ids order).
/// A failed run is retried once with atol <= 1e-12 (a loose atol can let tiny species go astray),
/// leaving the event state as it was before the call; RuntimeError if that fails too.
/// stats: solver counters of the last advance (solver, bdf_steps, rodas_steps, rejected, switched, atol).
#[pyclass(name = "Session")]
pub(crate) struct Session { model: Py<PyModel>, w: Work, fresh: bool, stats: ([usize; 4], f64, bool) }

#[pymethods]
impl Session {
    #[new]
    fn new(model: Py<PyModel>) -> Self {
        let w = model.get().m.work();
        Session { model, w, fresh: true, stats: ([0; 4], 0.0, false) }
    }

    /// Start the next advance with fresh event triggers (roadrunner's reset()).
    fn reset_events(&mut self) { self.fresh = true; }

    #[pyo3(signature = (keys, values, times, outputs=None, rtol=1e-6, atol=1e-12, atol_scale=None))]
    #[allow(clippy::too_many_arguments)]
    fn advance<'py>(&mut self, py: Python<'py>, keys: Bound<'py, PyAny>, values: Vec<f64>, times: PyReadonlyArray1<f64>,
                    outputs: Option<Bound<'py, PyAny>>, rtol: f64, atol: f64,
                    atol_scale: Option<PyReadonlyArray1<f64>>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let pm = self.model.get();
        let m = &pm.m;
        let keys = keys_of(m, &keys)?;
        if values.len() != keys.len() { return Err(verr("values and keys differ in length".into())); }
        let times = check_times(times)?;
        let outs = match outputs {
            Some(o) => match o.cast::<Resolved>() { Ok(r) => r.get().outs.clone(), Err(_) => pm.outs(Some(o.extract()?))? },
            None => pm.outs(None)?,
        };
        let all: Vec<u32> = m.outputs.iter().map(|o| o.1).collect();
        let (no, nt) = (outs.len(), times.len());
        let mut out = vec![0.0; nt * no];
        let mut fin = vec![0.0; all.len()];
        let w = &mut self.w;
        match &atol_scale {
            Some(a) if a.len()? != m.nx => return Err(verr("atol_scale must have one entry per state".into())),
            Some(a) => w.atol_scale.copy_from_slice(a.as_slice()?),
            None => w.atol_scale.fill(1.0),
        }
        if self.fresh { m.events_reset(w); }
        let saved = m.event_state(w);
        let fresh = &mut self.fresh;
        let stats = &mut self.stats;
        let ok = py.detach(|| {
            let mut tried = f64::NAN;
            for a in [atol, atol.min(1e-12)] {
                if a == tried { break; }
                tried = a;
                w.stats = [0; 4];
                let hist = w.hist.save(); // a continued run keeps its delay() history
                m.load(w, &keys, &values);
                if !*fresh { w.hist.restore(hist); }
                if m.simulate_cont(w, &times, rtol, a, &outs, &mut out) {
                    m.record(w, times[nt - 1], &all, &mut fin);
                    *fresh = false;
                    *stats = (w.stats, a, true);
                    return true;
                }
                let _ = m.set_event_state(w, saved.0.clone(), saved.1.clone()); // undo the failed attempt
            }
            *stats = (w.stats, tried, false);
            false
        });
        if !ok { return Err(PyRuntimeError::new_err("roadrunner_nitro: integration failed")); }
        Ok((arr(py, out, &[nt, no])?, PyArray1::from_vec(py, fin).into_any()))
    }

    /// Outputs at `time` from the session's own state (as the last advance left it, with its delay()
    /// history): (outputs) -> array.
    #[pyo3(signature = (time, outputs=None))]
    fn outputs_now<'py>(&mut self, py: Python<'py>, time: f64, outputs: Option<Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
        let pm = self.model.get();
        let outs = match outputs {
            Some(o) => match o.cast::<Resolved>() { Ok(r) => r.get().outs.clone(), Err(_) => pm.outs(Some(o.extract()?))? },
            None => pm.m.outputs.iter().map(|o| o.1).collect(),
        };
        let mut row = vec![0.0; outs.len()];
        pm.m.record(&mut self.w, time, &outs, &mut row);
        Ok(PyArray1::from_vec(py, row).into_any())
    }

    /// Counters of the last advance: dict(solver='bdf'|'rodas4'|'bdf+rodas4', bdf_steps, rodas_steps,
    /// rejected, switched, atol (the one that succeeded), ok).
    #[getter]
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let ([b, r, rej, sw], a, ok) = self.stats;
        let d = PyDict::new(py);
        d.set_item("solver", if b > 0 && r > 0 { "bdf+rodas4" } else if b > 0 { "bdf" } else { "rodas4" })?;
        d.set_item("bdf_steps", b)?;
        d.set_item("rodas_steps", r)?;
        d.set_item("rejected", rej)?;
        d.set_item("switched", sw > 0)?;
        d.set_item("atol", a)?;
        d.set_item("ok", ok)?;
        Ok(d)
    }
}

/// Antimony source -> SBML Level 3 Version 2 text. ValueError lists the diagnostics on any error.
#[pyfunction]
fn antimony_to_sbml(source: &str) -> PyResult<String> {
    let loaded = antimony::parse(source);
    if loaded.has_errors() {
        return Err(pyo3::exceptions::PyValueError::new_err(loaded.diagnostics.to_string()));
    }
    Ok(antimony::sbml::write_sbml(&loaded.document))
}

/// Eigenvalues of a square matrix (list of rows) in libroadrunner's order (ls::getEigenValues:
/// CLAPACK zgeev on the transpose, parts rounded to 1e-12), as a complex array.
#[pyfunction]
fn eigenvalues<'py>(py: Python<'py>, rows: Vec<Vec<f64>>) -> PyResult<Bound<'py, PyAny>> {
    let n = rows.len();
    if rows.iter().any(|r| r.len() != n) { return Err(pyo3::exceptions::PyValueError::new_err("eigenvalues: the matrix must be square")); }
    cplx(py, crate::rr::eigenvalues(&rows.concat(), n))
}

/// Flatten a hierarchical (comp) SBML document into SBML core text. ``base``: directory external
/// model definitions are relative to. ValueError if it cannot be flattened.
#[pyfunction]
#[pyo3(signature = (sbml, base=None))]
fn flatten_comp(sbml: &str, base: Option<String>) -> PyResult<String> {
    crate::sbml::comp::flatten(sbml, base.as_deref().map(std::path::Path::new)).map_err(verr)
}

/// SBML text -> (Model, info dict), without roadrunner or libsbml (see crate::sbml::from_sbml).
/// NotImplementedError: SBML the engine does not cover (comp: flatten first); ValueError: invalid SBML.
#[pyfunction]
fn from_sbml<'py>(py: Python<'py>, sbml: &str) -> PyResult<(PyModel, Bound<'py, PyDict>)> {
    use crate::sbml::Error;
    let (m, i) = crate::sbml::from_sbml(sbml).map_err(|e| match e {
        Error::NotImplemented(s) => pyo3::exceptions::PyNotImplementedError::new_err(s),
        Error::Invalid(s) => PyValueError::new_err(s),
    })?;
    let d = PyDict::new(py);
    let [f, b, g, c, r] = i.ids;
    d.set_item("ids", (f, b, g, c, r))?;
    let nr = i.n.len().checked_div(i.rows.len()).unwrap_or(0);
    let n = numpy::ndarray::Array2::from_shape_vec((i.rows.len(), nr), i.n).map_err(|e| verr(e.to_string()))?;
    d.set_item("N", numpy::PyArray2::from_owned_array(py, n))?;
    d.set_item("rows", i.rows)?;
    d.set_item("comp_of", i.comp_of)?;
    d.set_item("general", i.general)?;
    d.set_item("changing", i.changing)?;
    d.set_item("amount_params", i.amount_params)?;
    d.set_item("rate_rule_ids", i.rate_rule_ids)?;
    d.set_item("ia", i.ia.into_iter().collect::<std::collections::HashMap<_, _>>())?;
    d.set_item("fdefs", i.fdefs.into_iter().collect::<std::collections::HashMap<_, _>>())?;
    d.set_item("values", i.values)?;
    d.set_item("n_events", i.n_events)?;
    d.set_item("rule_vars", i.rule_vars)?;
    d.set_item("hosu", i.hosu)?;
    d.set_item("conversion_factors", i.conversion_factors)?;
    d.set_item("srefs", i.srefs)?;
    Ok((PyModel { m, pool: Default::default(), names: Default::default() }, d))
}

/// libroadrunner's "euler" / "rk4" / "rk45" integrators (see crate::fixed) from the model's initial
/// state -> array (len(times), len(outputs)). outputs default: floating species.
#[pyfunction]
#[pyo3(signature = (model, method, times, step=0.0, rtol=1e-6, atol=1e-12, outputs=None))]
#[allow(clippy::too_many_arguments)]
fn simulate_fixed<'py>(py: Python<'py>, model: &PyModel, method: &str, times: PyReadonlyArray1<f64>, step: f64, rtol: f64,
                       atol: f64, outputs: Option<Vec<String>>) -> PyResult<Bound<'py, PyAny>> {
    use crate::fixed::{integrate_fixed, Method};
    let method = match method { "euler" => Method::Euler, "rk4" => Method::Rk4, "rk45" => Method::Rk45,
                                _ => return Err(verr(format!("unknown method '{method}' (euler, rk4, rk45)"))) };
    let (m, times, outs) = (&model.m, check_times(times)?, model.outs(outputs)?);
    let mut out = vec![0.0; times.len() * outs.len()];
    let mut w = m.work();
    m.load(&mut w, &[], &[]);
    m.events_reset(&mut w);
    integrate_fixed(m, &mut w, method, &times, step, rtol, atol, &outs, &mut out).map_err(verr)?;
    arr(py, out, &[times.len(), outs.len()])
}

/// Model editing and queries (crate::sbml::edit): ``sbml_edit("add_parameter", sbml, "k", 1.0)`` ->
/// new SBML (get_kinetic_law: the formula; validate_current_sbml: ""; the get_* queries: their value).
/// ValueError as libroadrunner raises.
#[pyfunction]
#[pyo3(signature = (op, sbml, *args))]
fn sbml_edit<'py>(py: Python<'py>, op: &str, sbml: &str, args: &Bound<'py, pyo3::types::PyTuple>) -> PyResult<Bound<'py, PyAny>> {
    use crate::sbml::edit::*;
    let s = |i: usize| args.get_item(i)?.extract::<String>();
    // queries (get_model_name/_id, get_species_compartment: str; get_*_ids: list; get_has_only_substance_units: bool)
    let text = |r: Result<String, String>| Ok(r.map_err(PyValueError::new_err)?.into_pyobject(py)?.into_any());
    let list = |r: Result<Vec<String>, String>| Ok(r.map_err(PyValueError::new_err)?.into_pyobject(py)?.into_any());
    match op {
        "get_model_name" => return text(get_model_name(sbml)),
        "get_model_id" => return text(get_model_id(sbml)),
        "get_species_compartment" => return text(get_species_compartment(sbml, &s(0)?)),
        "get_assignment_rule_ids" => return list(get_assignment_rule_ids(sbml)),
        "get_initial_assignment_ids" => return list(get_initial_assignment_ids(sbml)),
        "get_has_only_substance_units" => {
            let b = get_has_only_substance_units(sbml, &s(0)?).map_err(PyValueError::new_err)?;
            return Ok(pyo3::types::PyBool::new(py, b).to_owned().into_any());
        }
        _ => {}
    }
    let f = |i: usize| args.get_item(i)?.extract::<f64>();
    let b = |i: usize| args.get_item(i)?.extract::<bool>();
    let v = |i: usize| args.get_item(i)?.extract::<Vec<String>>();
    let r = match op {
        "add_species_amount" => add_species_amount(sbml, &s(0)?, &s(1)?, f(2)?, b(3)?, b(4)?, &s(5)?),
        "add_species_concentration" => add_species_concentration(sbml, &s(0)?, &s(1)?, f(2)?, b(3)?, b(4)?, &s(5)?),
        "remove_species" => remove_species(sbml, &s(0)?),
        "set_boundary" => set_boundary(sbml, &s(0)?, b(1)?),
        "set_has_only_substance_units" => set_has_only_substance_units(sbml, &s(0)?, b(1)?),
        "set_init_amount" => set_init_amount(sbml, &s(0)?, f(1)?),
        "set_init_concentration" => set_init_concentration(sbml, &s(0)?, f(1)?),
        "set_constant" => set_constant(sbml, &s(0)?, b(1)?),
        "add_reaction_from_sbml" => add_reaction_from_sbml(sbml, &s(0)?),
        "add_reaction" => {
            let (re, pr) = (v(1)?, v(2)?);
            let re: Vec<&str> = re.iter().map(String::as_str).collect();
            let pr: Vec<&str> = pr.iter().map(String::as_str).collect();
            add_reaction(sbml, &s(0)?, &re, &pr, &s(3)?)
        }
        "remove_reaction" => remove_reaction(sbml, &s(0)?, b(1)?),
        "set_reversible" => set_reversible(sbml, &s(0)?, b(1)?),
        "set_kinetic_law" => set_kinetic_law(sbml, &s(0)?, &s(1)?),
        "get_kinetic_law" => get_kinetic_law(sbml, &s(0)?),
        "add_parameter" => add_parameter(sbml, &s(0)?, f(1)?),
        "remove_parameter" => remove_parameter(sbml, &s(0)?),
        "add_compartment" => add_compartment(sbml, &s(0)?, f(1)?),
        "remove_compartment" => remove_compartment(sbml, &s(0)?),
        "add_initial_assignment" => add_initial_assignment(sbml, &s(0)?, &s(1)?),
        "add_assignment_rule" => add_assignment_rule(sbml, &s(0)?, &s(1)?),
        "add_rate_rule" => add_rate_rule(sbml, &s(0)?, &s(1)?),
        "remove_rules" => remove_rules(sbml, &s(0)?),
        "add_event" => add_event(sbml, &s(0)?, b(1)?, &s(2)?),
        "add_trigger" => add_trigger(sbml, &s(0)?, &s(1)?),
        "set_persistent" => set_persistent(sbml, &s(0)?, b(1)?),
        "set_trigger_initial_value" => set_trigger_initial_value(sbml, &s(0)?, b(1)?),
        "add_priority" => add_priority(sbml, &s(0)?, &s(1)?),
        "add_delay" => add_delay(sbml, &s(0)?, &s(1)?),
        "add_event_assignment" => add_event_assignment(sbml, &s(0)?, &s(1)?, &s(2)?),
        "remove_event_assignments" => remove_event_assignments(sbml, &s(0)?, &s(1)?),
        "remove_event" => remove_event(sbml, &s(0)?),
        "validate_current_sbml" => validate_current_sbml(sbml).map(|_| String::new()),
        "get_param_promoted_sbml" => get_param_promoted_sbml(sbml),
        _ => return Err(PyValueError::new_err(format!("unknown edit '{op}'"))),
    };
    Ok(r.map_err(PyValueError::new_err)?.into_pyobject(py)?.into_any())
}

/// The raw engine binding, `roadrunner_nitro.core`. The public `roadrunner_nitro` package (python/)
/// wraps it in libroadrunner's Python API.
#[pymodule]
#[pyo3(name = "core")]
fn roadrunner_nitro(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(simulate_fixed, m)?)?;
    crate::sens::register(m)?;
    crate::fit::py::register(m)?;
    m.add_function(wrap_pyfunction!(antimony_to_sbml, m)?)?;
    m.add_function(wrap_pyfunction!(flatten_comp, m)?)?;
    m.add_function(wrap_pyfunction!(eigenvalues, m)?)?;
    m.add_function(wrap_pyfunction!(from_sbml, m)?)?;
    m.add_function(wrap_pyfunction!(sbml_edit, m)?)?;
    m.add_class::<Session>()?;
    m.add_class::<PyRR>()?;
    m.add_class::<PyModel>()
}

// ---------------------------------------------------------------- RoadRunner (the Rust core)

use crate::rr::{Matrix, RoadRunner, Value};

type Mat<'py> = (Bound<'py, PyAny>, Vec<String>, Vec<String>);

/// libroadrunner-like instance on the Rust core (crate::rr): RoadRunner(sbml=None, base=None).
/// Matrices come back as (array, row ids, column ids).
/// Usable from any thread: every method takes `&mut self`, so PyO3's borrow flag gives one caller at a time
/// (another thread meanwhile gets RuntimeError "Already borrowed"), and the long runs release the GIL.
#[pyclass(name = "RoadRunner")]
struct PyRR { r: RoadRunner }

impl PyRR {
    fn rr(&mut self) -> &mut RoadRunner { &mut self.r }
}

/// RoadRunner's errors: roadrunner_nitro.RoadRunnerError, a ValueError and, as libroadrunner raises, a RuntimeError.
fn rerr(e: String) -> PyErr {
    static T: pyo3::sync::PyOnceLock<Py<pyo3::types::PyType>> = pyo3::sync::PyOnceLock::new();
    Python::attach(|py| match T.import(py, "roadrunner_nitro.roadrunner", "RoadRunnerError") {
        Ok(t) => PyErr::from_type(t.clone(), e),
        Err(_) => PyValueError::new_err(e), // the package is not importable: the raw core alone
    })
}

fn m3<'py>(py: Python<'py>, m: Result<Matrix, String>) -> PyResult<Mat<'py>> {
    let m = m.map_err(rerr)?;
    Ok((arr(py, m.data, &[m.nr, m.nc])?, m.rows, m.cols))
}

fn to_value(v: &Bound<'_, PyAny>) -> PyResult<Value> {
    Ok(if let Ok(b) = v.cast::<pyo3::types::PyBool>() { Value::Bool(b.is_true()) }
       else if let Ok(i) = v.extract::<i64>() { Value::Int(i) }
       else if let Ok(u) = v.extract::<u64>() { Value::UInt(u) }
       else if let Ok(f) = v.extract::<f64>() { Value::Double(f) }
       else if let Ok(s) = v.extract::<String>() { Value::Str(s) }
       else { Value::Doubles(v.extract::<Vec<f64>>()?) })
}

fn from_value<'py>(py: Python<'py>, v: &Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match v {
        Value::Bool(b) => pyo3::types::PyBool::new(py, *b).to_owned().into_any(),
        Value::Int(i) => i.into_pyobject(py)?.into_any(),
        Value::UInt(u) => u.into_pyobject(py)?.into_any(),
        Value::Double(d) => d.into_pyobject(py)?.into_any(),
        Value::Str(s) => s.into_pyobject(py)?.into_any(),
        Value::Doubles(d) => d.clone().into_pyobject(py)?.into_any(),
    })
}

fn cplx(py: Python<'_>, e: Result<Vec<(f64, f64)>, String>) -> PyResult<Bound<'_, PyAny>> {
    let e = e.map_err(rerr)?;
    Ok(PyArray1::from_vec(py, e.into_iter().map(|(re, im)| numpy::Complex64::new(re, im)).collect()).into_any())
}

#[allow(non_snake_case)]
#[pymethods]
impl PyRR {
    #[new]
    #[pyo3(signature = (sbml=None, base=None))]
    fn new(sbml: Option<&str>, base: Option<String>) -> PyResult<Self> {
        let mut r = RoadRunner::new();
        if let Some(s) = sbml { r.load_sbml(s, base.as_deref().map(std::path::Path::new)).map_err(rerr)?; }
        Ok(PyRR { r })
    }
    #[pyo3(signature = (sbml, base=None))]
    fn load(&mut self, sbml: &str, base: Option<String>) -> PyResult<()> { self.rr().load_sbml(sbml, base.as_deref().map(std::path::Path::new)).map_err(rerr) }
    fn isModelLoaded(&mut self) -> bool { self.rr().is_model_loaded() }
    fn clearModel(&mut self) { self.rr().clear_model() }
    #[pyo3(signature = (level=0, version=0))]
    fn getSBML(&mut self, level: u32, version: u32) -> PyResult<String> {
        self.rr().sbml_converted(level, version).map_err(rerr)
    }
    /// The loaded SBML with comp models flattened, for structure queries (core.sbml_edit's get_* ops).
    fn getFlattenedSBML(&mut self) -> PyResult<String> { self.rr().flattened_sbml().map_err(rerr) }
    #[pyo3(signature = (level=0, version=0))]
    fn getCurrentSBML(&mut self, level: u32, version: u32) -> PyResult<String> {
        self.rr().current_sbml_converted(level, version).map_err(rerr)
    }
    #[pyo3(signature = (reset=false))]
    fn regenerate(&mut self, reset: bool) -> PyResult<()> { self.rr().regenerate_opt(reset).map_err(rerr) }
    fn saveState(&mut self, path: &str) -> PyResult<()> { self.rr().save_state(std::path::Path::new(path)).map_err(rerr) }
    fn loadState(&mut self, path: &str) -> PyResult<()> { self.rr().load_state(std::path::Path::new(path)).map_err(rerr) }

    /// simulate(start=None, end=None, points=None, selections=None) -> array (points x selections)
    #[pyo3(signature = (start=None, end=None, points=None, selections=None))]
    fn simulate<'py>(&mut self, py: Python<'py>, start: Option<f64>, end: Option<f64>, points: Option<usize>,
                     selections: Option<Vec<String>>) -> PyResult<Bound<'py, PyAny>> {
        if let Some(s) = start { self.rr().start = s; }
        if let Some(e) = end { self.rr().end = e; }
        if let Some(p) = points { self.rr().points = p; }
        if let Some(s) = selections { self.rr().set_selections(&s).map_err(rerr)?; }
        let r = self.rr();
        let (d, nr, nc) = py.detach(|| r.simulate().map(|m| (m.data.clone(), m.nr, m.nc))).map_err(rerr)?;
        arr(py, d, &[nr, nc])
    }
    /// simulateTimes(times, selections=None) -> array (len(times) x selections): output at exactly `times`.
    #[pyo3(signature = (times, selections=None))]
    fn simulateTimes<'py>(&mut self, py: Python<'py>, times: Vec<f64>, selections: Option<Vec<String>>) -> PyResult<Bound<'py, PyAny>> {
        if let Some(s) = selections { self.rr().set_selections(&s).map_err(rerr)?; }
        let r = self.rr();
        r.times = Some(times);
        let m = py.detach(|| r.simulate().map(|m| (m.data.clone(), m.nr, m.nc)));
        r.times = None;
        let (d, nr, nc) = m.map_err(rerr)?;
        arr(py, d, &[nr, nc])
    }
    /// Replace the model's SBML text (an edited document); with `regenerate`, recompile keeping current values.
    #[pyo3(signature = (sbml, regenerate=true))]
    fn setSBML(&mut self, sbml: String, regenerate: bool) -> PyResult<()> { self.rr().edit(|s| { *s = sbml; Ok(()) }, regenerate).map_err(rerr) }
    fn getFluxThreshold(&mut self) -> f64 { self.rr().flux_threshold }
    fn setFluxThreshold(&mut self, v: f64) { self.rr().flux_threshold = v; }
    fn getSteadyStateSolverSettings(&mut self) -> Vec<&'static str> { self.rr().steady_state_solver().params.iter().map(|p| p.name).collect() }
    fn oneStep(&mut self, t: f64, h: f64) -> PyResult<f64> { self.rr().one_step(t, h).map_err(rerr) }
    fn getCurrentTime(&mut self) -> f64 { self.rr().time() }

    #[getter]
    fn get_timeCourseSelections(&mut self) -> Vec<String> { self.rr().selections().to_vec() }
    #[setter]
    fn set_timeCourseSelections(&mut self, s: Vec<String>) -> PyResult<()> { self.rr().set_selections(&s).map_err(rerr) }
    #[getter]
    fn get_steadyStateSelections(&mut self) -> Vec<String> { self.rr().steady_state_selections().to_vec() }
    #[setter]
    fn set_steadyStateSelections(&mut self, s: Vec<String>) -> PyResult<()> { self.rr().set_steady_state_selections(&s).map_err(rerr) }
    #[getter]
    fn get_conservedMoietyAnalysis(&mut self) -> bool { self.rr().conservation_laws() }
    #[setter]
    fn set_conservedMoietyAnalysis(&mut self, on: bool) -> PyResult<()> { self.rr().set_conservation_laws(on).map_err(rerr) }
    #[getter]
    fn get_diffStepSize(&mut self) -> f64 { self.rr().diff_step }
    #[setter]
    fn set_diffStepSize(&mut self, v: f64) { self.rr().diff_step = v; }

    fn setIntegrator(&mut self, name: &str) -> PyResult<()> { self.rr().set_integrator(name).map_err(rerr) }
    fn getIntegratorName(&mut self) -> &'static str { self.rr().integrator().name }
    fn setIntegratorSetting(&mut self, key: &str, v: &Bound<'_, PyAny>) -> PyResult<()> { self.rr().integrator_mut().set(key, to_value(v)?).map_err(rerr) }
    fn getIntegratorSetting<'py>(&mut self, py: Python<'py>, key: &str) -> PyResult<Bound<'py, PyAny>> { from_value(py, self.rr().integrator().get(key).map_err(rerr)?) }
    /// CVODEIntegrator.setIndividualTolerance(sid, value): absolute tolerance on one variable's amount.
    fn setIndividualTolerance(&mut self, sid: &str, value: f64) -> PyResult<()> { self.rr().set_individual_tolerance(sid, value).map_err(rerr) }
    fn getAbsoluteToleranceVector(&mut self) -> PyResult<Vec<f64>> { self.rr().absolute_tolerance_vector().map_err(rerr) }
    fn getIntegratorSettings(&mut self) -> Vec<&'static str> { self.rr().integrator().params.iter().map(|p| p.name).collect() }
    fn setSteadyStateSolver(&mut self, name: &str) -> PyResult<()> { self.rr().set_steady_state_solver(name).map_err(rerr) }
    fn getSteadyStateSolverName(&mut self) -> &'static str { self.rr().steady_state_solver().name }
    fn setSteadyStateSolverSetting(&mut self, key: &str, v: &Bound<'_, PyAny>) -> PyResult<()> { self.rr().steady_state_solver_mut().set(key, to_value(v)?).map_err(rerr) }
    fn getSteadyStateSolverSetting<'py>(&mut self, py: Python<'py>, key: &str) -> PyResult<Bound<'py, PyAny>> { from_value(py, self.rr().steady_state_solver().get(key).map_err(rerr)?) }
    fn getSeed(&mut self) -> u64 { self.rr().seed() }
    fn setSeed(&mut self, s: u64) -> PyResult<()> { self.rr().set_seed(s).map_err(rerr) }

    fn getValue(&mut self, sel: &str) -> PyResult<f64> { self.rr().get_value(sel).map_err(rerr) }
    fn setValue(&mut self, sel: &str, v: f64) -> PyResult<()> { self.rr().set_value(sel, v).map_err(rerr) }
    fn __getitem__(&mut self, sel: &str) -> PyResult<f64> { self.getValue(sel) }
    fn __setitem__(&mut self, sel: &str, v: f64) -> PyResult<()> { self.setValue(sel, v) }
    fn getValues(&mut self, sels: Vec<String>) -> PyResult<Vec<f64>> { self.rr().values(&sels).map_err(rerr) }

    fn getFloatingSpeciesIds(&mut self) -> Vec<String> { self.rr().floating_ids() }
    fn getFloatingSpeciesConcentrationIds(&mut self) -> Vec<String> { self.rr().floating_concentration_ids() }
    fn getBoundarySpeciesConcentrationIds(&mut self) -> Vec<String> { self.rr().boundary_concentration_ids() }
    fn getFloatingSpeciesInitialConcentrationIds(&mut self) -> Vec<String> { self.rr().floating_init_ids() }
    fn getBoundarySpeciesIds(&mut self) -> Vec<String> { self.rr().boundary_ids() }
    fn getGlobalParameterIds(&mut self) -> Vec<String> { self.rr().global_parameter_ids() }
    fn getCompartmentIds(&mut self) -> Vec<String> { self.rr().compartment_ids() }
    fn getReactionIds(&mut self) -> Vec<String> { self.rr().reaction_ids() }
    fn getRateRuleIds(&mut self) -> Vec<String> { self.rr().rate_rule_ids() }
    fn getIndependentFloatingSpeciesIds(&mut self) -> Vec<String> { self.rr().independent_ids() }
    fn getDependentFloatingSpeciesIds(&mut self) -> Vec<String> { self.rr().dependent_ids() }
    fn getConservedMoietyIds(&mut self) -> Vec<String> { self.rr().conserved_moiety_ids() }
    fn getEigenValueIds(&mut self) -> Vec<String> { self.rr().eigenvalue_ids() }
    fn getRatesOfChangeIds(&mut self) -> Vec<String> { self.rr().rates_of_change_ids() }
    /// The groups libroadrunner's C API lists (and this C API): coefficient groups as [(reaction, ids), ...].
    fn getAvailableTimeCourseSymbols<'py>(&mut self, py: Python<'py>) -> PyResult<Vec<(&'static str, Bound<'py, PyAny>)>> {
        self.rr().available_time_course_symbols().into_iter().map(|(k, g)| Ok((k, match g {
            crate::rr::Symbols::Ids(ids) => ids.into_pyobject(py)?.into_any(),
            crate::rr::Symbols::Groups(v) => v.into_pyobject(py)?.into_any(),
        }))).collect()
    }
    fn getFloatingSpeciesConcentrations(&mut self) -> PyResult<Vec<f64>> { self.rr().floating_concentrations().map_err(rerr) }
    fn getFloatingSpeciesAmounts(&mut self) -> PyResult<Vec<f64>> { self.rr().floating_amounts().map_err(rerr) }
    fn getFloatingSpeciesInitConcentrations(&mut self) -> PyResult<Vec<f64>> { self.rr().floating_init_concentrations().map_err(rerr) }
    fn getBoundarySpeciesConcentrations(&mut self) -> PyResult<Vec<f64>> { self.rr().boundary_concentrations().map_err(rerr) }
    fn getGlobalParameterValues(&mut self) -> PyResult<Vec<f64>> { self.rr().global_parameter_values().map_err(rerr) }
    fn getCompartmentVolumes(&mut self) -> PyResult<Vec<f64>> { self.rr().compartment_volumes().map_err(rerr) }
    fn getReactionRates(&mut self) -> PyResult<Vec<f64>> { self.rr().reaction_rates().map_err(rerr) }
    fn getRatesOfChange(&mut self) -> PyResult<Vec<f64>> { self.rr().rates_of_change().map_err(rerr) }

    fn reset(&mut self) -> PyResult<()> { self.rr().reset().map_err(rerr) }
    fn resetAll(&mut self) -> PyResult<()> { self.rr().reset_all().map_err(rerr) }
    fn resetToOrigin(&mut self) -> PyResult<()> { self.rr().reset_to_origin().map_err(rerr) }
    fn resetParameter(&mut self) -> PyResult<()> { self.rr().reset_parameter().map_err(rerr) }

    fn steadyState(&mut self, py: Python<'_>) -> PyResult<f64> { let r = self.rr(); py.detach(|| r.steady_state()).map_err(rerr) }
    fn getSteadyStateValues(&mut self) -> PyResult<Vec<f64>> { self.rr().steady_state_values().map_err(rerr) }

    fn getFullStoichiometryMatrix<'py>(&mut self, py: Python<'py>) -> PyResult<Mat<'py>> { m3(py, self.rr().stoichiometry_matrix()) }
    fn getNrMatrix<'py>(&mut self, py: Python<'py>) -> PyResult<Mat<'py>> { m3(py, self.rr().reduced_stoichiometry_matrix()) }
    fn getLinkMatrix<'py>(&mut self, py: Python<'py>) -> PyResult<Mat<'py>> { m3(py, self.rr().link_matrix()) }
    fn getL0Matrix<'py>(&mut self, py: Python<'py>) -> PyResult<Mat<'py>> { m3(py, self.rr().l0_matrix()) }
    fn getConservationMatrix<'py>(&mut self, py: Python<'py>) -> PyResult<Mat<'py>> { m3(py, self.rr().conservation_matrix()) }
    fn getFullJacobian<'py>(&mut self, py: Python<'py>) -> PyResult<Mat<'py>> { m3(py, self.rr().full_jacobian()) }
    fn getReducedJacobian<'py>(&mut self, py: Python<'py>) -> PyResult<Mat<'py>> { m3(py, self.rr().reduced_jacobian()) }
    fn getFullEigenValues<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> { cplx(py, self.rr().full_eigenvalues()) }
    fn getReducedEigenValues<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> { cplx(py, self.rr().reduced_eigenvalues()) }
    #[pyo3(signature = (scaled=false))]
    fn getElasticityMatrix<'py>(&mut self, py: Python<'py>, scaled: bool) -> PyResult<Mat<'py>> { m3(py, self.rr().elasticity_matrix(scaled)) }
    #[pyo3(signature = (scaled=false))]
    fn getConcentrationControlCoefficientMatrix<'py>(&mut self, py: Python<'py>, scaled: bool) -> PyResult<Mat<'py>> { m3(py, self.rr().cc_matrix(scaled)) }
    #[pyo3(signature = (scaled=false))]
    fn getFluxControlCoefficientMatrix<'py>(&mut self, py: Python<'py>, scaled: bool) -> PyResult<Mat<'py>> { m3(py, self.rr().fcc_matrix(scaled)) }
    fn getCC(&mut self, var: &str, par: &str) -> PyResult<f64> { self.rr().get_cc(var, par).map_err(rerr) }
    fn getuCC(&mut self, var: &str, par: &str) -> PyResult<f64> { self.rr().get_ucc(var, par).map_err(rerr) }
    #[pyo3(signature = (reaction, x, steady=true))]
    fn getEE(&mut self, reaction: &str, x: &str, steady: bool) -> PyResult<f64> { self.rr().get_ee(reaction, x, steady).map_err(rerr) }
    #[pyo3(signature = (reaction, x, steady=true))]
    fn getuEE(&mut self, reaction: &str, x: &str, steady: bool) -> PyResult<f64> { self.rr().get_uee(reaction, x, steady).map_err(rerr) }

    /// gillespie(start, end, points=None) -> array: on a grid of `points`, or a row per firing.
    #[pyo3(signature = (start, end, points=None))]
    fn gillespie<'py>(&mut self, py: Python<'py>, start: f64, end: f64, points: Option<usize>) -> PyResult<Bound<'py, PyAny>> {
        let r = self.rr();
        let (d, nr, nc) = py.detach(|| r.gillespie(start, end, points).map(|m| (m.data.clone(), m.nr, m.nc))).map_err(rerr)?;
        arr(py, d, &[nr, nc])
    }
    /// gillespieRuns(n, start, end, points, seed=None) -> array (n, points, selections), all cores.
    #[pyo3(signature = (n, start, end, points, seed=None))]
    fn gillespieRuns<'py>(&mut self, py: Python<'py>, n: usize, start: f64, end: f64, points: usize, seed: Option<u64>) -> PyResult<Bound<'py, PyAny>> {
        let nc = self.rr().selections().len();
        let r = self.rr();
        let y = py.detach(|| r.gillespie_runs(n, start, end, points, seed)).map_err(rerr)?;
        arr(py, y, &[n, points, nc])
    }
    fn gillespieMeanSD<'py>(&mut self, py: Python<'py>, n: usize, start: f64, end: f64, points: usize) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let r = self.rr();
        let (a, b) = py.detach(|| r.gillespie_mean_sd(n, start, end, points)).map_err(rerr)?;
        Ok((arr(py, a.data, &[a.nr, a.nc])?, arr(py, b.data, &[b.nr, b.nc])?))
    }

    fn getKMatrix<'py>(&mut self, py: Python<'py>) -> PyResult<Mat<'py>> {
        m3(py, self.rr().k_matrix())
    }
    fn getExtendedStoichiometryMatrix<'py>(&mut self, py: Python<'py>) -> PyResult<Mat<'py>> {
        m3(py, self.rr().extended_stoichiometry_matrix())
    }
    #[pyo3(signature = (boundary=false))]
    fn getReactantsStoichiometryMatrix<'py>(&mut self, py: Python<'py>, boundary: bool) -> PyResult<Mat<'py>> {
        m3(py, self.rr().reactants_products_matrix(true, boundary))
    }
    #[pyo3(signature = (boundary=false))]
    fn getProductsStoichiometryMatrix<'py>(&mut self, py: Python<'py>, boundary: bool) -> PyResult<Mat<'py>> {
        m3(py, self.rr().reactants_products_matrix(false, boundary))
    }
    fn getStoichiometryIds(&mut self) -> PyResult<Vec<String>> { self.rr().stoichiometry_ids().map_err(rerr) }
    fn getStoichiometryId(&mut self, index: usize) -> PyResult<String> { self.rr().stoichiometry_id(index).map_err(rerr) }
    #[pyo3(signature = (id, reaction=None))]
    fn getStoichiometryIndex(&mut self, id: &str, reaction: Option<&str>) -> PyResult<isize> {
        self.rr().stoichiometry_index(id, reaction).map_err(rerr)
    }
    #[pyo3(signature = (index, reaction=None))]
    fn getStoichiometry(&mut self, index: usize, reaction: Option<usize>) -> PyResult<f64> {
        match reaction {
            Some(ri) => self.rr().stoichiometry_cell(index, ri, false),
            None => self.rr().stoichiometry(index),
        }.map_err(rerr)
    }
    #[pyo3(signature = (index, reaction=None))]
    fn getInitStoichiometry(&mut self, index: isize, reaction: Option<isize>) -> PyResult<f64> {
        if index < 0 || reaction.is_some_and(|r| r < 0) { return Ok(f64::NAN); }
        match reaction {
            Some(ri) => self.rr().stoichiometry_cell(index as usize, ri as usize, true),
            None => self.rr().init_stoichiometry(index as usize),
        }.map_err(rerr)
    }
    #[pyo3(signature = (index, value_or_reaction, value=None))]
    fn setStoichiometry(&mut self, index: usize, value_or_reaction: &Bound<'_, PyAny>, value: Option<f64>) -> PyResult<i32> {
        match value {
            Some(v) => self.rr().set_stoichiometry_cell(index, value_or_reaction.extract()?, v),
            None => self.rr().set_stoichiometry(index, value_or_reaction.extract()?),
        }.map_err(rerr)
    }
    fn getSteadyStateThreshold(&mut self) -> f64 { self.rr().steady_state_threshold() }
    fn setSteadyStateThreshold(&mut self, value: f64) { self.rr().set_steady_state_threshold(value); }
    #[getter(steadyStateThresh)]
    fn steady_state_thresh(&mut self) -> f64 { self.rr().steady_state_threshold() }
    #[setter(steadyStateThresh)]
    fn set_steady_state_thresh(&mut self, value: f64) { self.rr().set_steady_state_threshold(value); }
    fn resetSeed(&mut self) -> PyResult<()> { self.rr().reset_seed().map_err(rerr) }

    #[allow(clippy::too_many_arguments)]
    fn getFrequencyResponse<'py>(&mut self, py: Python<'py>, startFrequency: f64, numberOfDecades: f64,
                                  numberOfPoints: usize, parameterName: &str, variableName: &str,
                                  useDB: bool, useHz: bool) -> PyResult<Bound<'py, PyAny>> {
        let r = self.rr();
        let data = py.detach(|| r.frequency_response(startFrequency, numberOfDecades, numberOfPoints,
                                                     parameterName, variableName, useDB, useHz)).map_err(rerr)?;
        arr(py, data, &[numberOfPoints, 3])
    }
    /// Bode data (rr::RoadRunner::bode) as a dict: frequency, magnitude, magnitude_db, phase (outputs x points),
    /// outputs, input, hz, unstable. Wrapped by roadrunner_nitro.RoadRunner.bode.
    #[pyo3(signature = (input, outputs, fmin=0.0, fmax=0.0, points=200, hz=false))]
    fn _bode<'py>(&mut self, py: Python<'py>, input: &str, outputs: Vec<String>, fmin: f64, fmax: f64, points: usize,
                  hz: bool) -> PyResult<Bound<'py, PyDict>> {
        let r = self.rr();
        let b = py.detach(|| r.bode(input, &outputs, fmin, fmax, points, hz)).map_err(rerr)?;
        let (no, np) = (b.outputs.len(), b.frequency.len());
        let d = PyDict::new(py);
        d.set_item("frequency", arr(py, b.frequency, &[np])?)?;
        d.set_item("magnitude", arr(py, b.magnitude.concat(), &[no, np])?)?;
        d.set_item("magnitude_db", arr(py, b.magnitude_db.concat(), &[no, np])?)?;
        d.set_item("phase", arr(py, b.phase.concat(), &[no, np])?)?;
        d.set_item("outputs", b.outputs)?;
        d.set_item("input", b.input)?;
        d.set_item("hz", b.hz)?;
        d.set_item("unstable", b.unstable)?;
        Ok(d)
    }
    #[pyo3(signature = (currentTime, stepSize, reset=true))]
    fn internalOneStep(&mut self, currentTime: f64, stepSize: f64, reset: bool) -> PyResult<f64> {
        self.rr().internal_one_step(currentTime, stepSize, reset).map_err(rerr)
    }
    #[pyo3(signature = (types=-1, eigen=true))]
    fn getIds(&mut self, types: i64, eigen: bool) -> Vec<String> { self.rr().ids_of_type(types, eigen) }
    #[pyo3(signature = (road_runner=true))]
    fn getSupportedIdTypes(&mut self, road_runner: bool) -> i64 { self.rr().supported_id_types(road_runner) }

    fn getEventIds(&mut self) -> Vec<String> { self.rr().event_ids() }
    /// Ids of events whose trigger tests equality (`time == 20`), for the load-time warning.
    fn _equality_trigger_events(&mut self) -> Vec<String> { self.rr().equality_trigger_events() }
    fn getNumEvents(&mut self) -> usize { self.rr().num_events() }
    fn getStateVectorIds(&mut self) -> Vec<String> { self.rr().state_vector_ids() }

    /// Parameters a bifurcation analysis can vary (roadrunner_nitro.bifurcation wraps these two).
    fn _bifurcation_parameter_ids(&mut self) -> PyResult<Vec<String>> { self.rr().bifurcation_parameter_ids().map_err(rerr) }
    /// One analysis (`analysis`: "steady", "curve", "cycles", "cycle_curve" or "diagram"; `kind` for the curves)
    /// with its settings in `opts` (the names of crate::rr::BifOptions, CycleSettings and DiagramSettings), as a dict
    /// of plain values and arrays (crate::rr::BifDiagram).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (analysis, parameter, lo, hi, second=None, kind=None, opts=None))]
    fn _bifurcation_run<'py>(&mut self, py: Python<'py>, analysis: &str, parameter: &str, lo: f64, hi: f64, second: Option<&str>,
                             kind: Option<&str>, opts: Option<Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyDict>> {
        use crate::rr::{BifOptions, CycleSettings, DiagramSettings};
        let (mut o, mut c, mut g) = (BifOptions::default(), CycleSettings::default(), DiagramSettings::default());
        if let Some(opts) = opts {
            for (k, v) in opts.iter() {
                let k: String = k.extract()?;
                if v.is_none() { continue; }
                match k.as_str() {
                    "direction" => o.direction = v.extract()?,
                    "switch" => o.switch = v.extract()?,
                    "max_points" => o.max_points = Some(v.extract()?),
                    "initial_step" => o.initial_step = Some(v.extract()?),
                    "min_step" => o.min_step = Some(v.extract()?),
                    "max_step" => o.max_step = Some(v.extract()?),
                    "detect" => o.detect = Some(v.extract()?),
                    "normal_forms" => o.normal_forms = Some(v.extract()?),
                    "from_simulation" => c.from_simulation = v.extract()?,
                    "intervals" => { c.intervals = v.extract()?; g.cycle.intervals = c.intervals; }
                    "coll_points" => { c.coll_points = v.extract()?; g.cycle.coll_points = c.coll_points; }
                    "settle" => c.settle = v.extract()?,
                    "search" => c.search = v.extract()?,
                    "step" => c.step = v.extract()?,
                    "max_depth" => g.max_depth = v.extract()?,
                    "max_branches" => g.max_branches = Some(v.extract()?),
                    "max_total_points" => g.max_total_points = Some(v.extract()?),
                    "cycles" => g.cycles = v.extract()?,
                    "max_cycle_branches" => g.max_cycle_branches = Some(v.extract()?),
                    "max_cycle_points" => g.max_cycle_points = Some(v.extract()?),
                    "cycle_points_per_branch" => g.cycle_points_per_branch = v.extract()?,
                    "time_limit" => g.time_limit = Some(v.extract()?),
                    _ => return Err(verr(format!("unknown bifurcation option '{k}'"))),
                }
            }
        }
        fn need<'a>(x: Option<&'a str>, what: &str) -> PyResult<&'a str> { x.ok_or_else(|| verr(format!("this analysis needs {what}"))) }
        let r = match analysis {
            "steady" => self.rr().bifurcation(parameter, lo, hi, &o),
            "curve" => self.rr().bifurcation_curve(parameter, need(second, "a second parameter")?, lo, hi, need(kind, "a kind")?, &o),
            "cycles" => self.rr().bifurcation_cycles(parameter, lo, hi, &o, &c),
            "cycle_curve" => self.rr().bifurcation_cycle_curve(parameter, need(second, "a second parameter")?, lo, hi, need(kind, "a kind")?, &o, &c),
            "diagram" => self.rr().bifurcation_diagram(parameter, lo, hi, &o, &g),
            _ => return Err(verr(format!("unknown bifurcation analysis '{analysis}'"))),
        }.map_err(rerr)?;
        let (n, ni) = (r.state_ids.len(), r.independent_ids.len());
        let d = PyDict::new(py);
        let branches = pyo3::types::PyList::empty(py);
        for b in &r.branches {
            let e = PyDict::new(py);
            let np = b.parameter.len();
            e.set_item("id", b.id)?;
            e.set_item("kind", &b.kind)?;
            e.set_item("parent", b.parent)?;
            e.set_item("origin", b.origin)?;
            e.set_item("parameter", arr(py, b.parameter.clone(), &[np])?)?;
            e.set_item("parameter2", if b.parameter2.is_empty() { py.None().into_bound(py) } else { arr(py, b.parameter2.clone(), &[np])? })?;
            e.set_item("states", arr(py, b.states.clone(), &[np, n])?)?;
            e.set_item("unstable", b.unstable.clone())?;
            let ev: Vec<numpy::Complex64> = b.eigenvalues.iter().map(|&(re, im)| numpy::Complex64::new(re, im)).collect();
            let rows = if ni > 0 && ev.len() == np * ni { np } else { 0 };
            e.set_item("eigenvalues", numpy::PyArray1::from_vec(py, if rows > 0 { ev } else { vec![] }).reshape([rows, ni])?)?;
            if b.kind == "cycle" {
                e.set_item("period", arr(py, b.period.clone(), &[np])?)?;
                e.set_item("state_min", arr(py, b.state_min.clone(), &[np, ni])?)?;
                e.set_item("state_max", arr(py, b.state_max.clone(), &[np, ni])?)?;
            }
            e.set_item("termination", &b.termination)?;
            e.set_item("termination_detail", &b.termination_detail)?;
            branches.append(e)?;
        }
        let points = pyo3::types::PyList::empty(py);
        for x in &r.bifurcations {
            let e = PyDict::new(py);
            e.set_item("id", x.id)?;
            e.set_item("branch", x.branch)?;
            e.set_item("kind", &x.kind)?;
            e.set_item("abbreviation", &x.abbreviation)?;
            e.set_item("parameter", x.parameter)?;
            e.set_item("parameter2", x.parameter2)?;
            e.set_item("period", x.period)?;
            e.set_item("states", x.states.clone())?;
            let c = PyDict::new(py);
            for (k, v) in &x.coefficients { c.set_item(k, v)?; }
            e.set_item("coefficients", c)?;
            e.set_item("classification", &x.classification)?;
            e.set_item("detail", &x.detail)?;
            points.append(e)?;
        }
        d.set_item("parameter", &r.parameter)?;
        d.set_item("parameters", r.parameters.clone())?;
        d.set_item("state_ids", r.state_ids.clone())?;
        d.set_item("independent_ids", r.independent_ids.clone())?;
        d.set_item("branches", branches)?;
        d.set_item("bifurcations", points)?;
        d.set_item("exit_code", r.exit_code)?;
        d.set_item("message", &r.message)?;
        d.set_item("declined", r.declined.clone())?;
        d.set_item("switch_failures", r.switch_failures.clone())?;
        d.set_item("json", r.json())?;
        Ok(d)
    }
    #[pyo3(signature = (time=None, y=None))]
    fn getEventRoots(&mut self, time: Option<f64>, y: Option<Vec<f64>>) -> PyResult<Vec<f64>> {
        self.rr().event_roots(time, y.as_deref()).map_err(rerr)
    }
    #[pyo3(signature = (time=None, y=None))]
    fn getPiecewiseTriggerRoots(&mut self, time: Option<f64>, y: Option<Vec<f64>>) -> PyResult<Vec<f64>> {
        self.rr().piecewise_trigger_roots(time, y.as_deref()).map_err(rerr)
    }
    fn getNumPiecewiseTriggers(&mut self) -> PyResult<usize> { self.rr().num_piecewise_triggers().map_err(rerr) }
    fn getRandom(&mut self) -> f64 { self.rr().random() }
}
