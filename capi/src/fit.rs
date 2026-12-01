//! rrc_fit.h: parameter estimation (roadrunner_nitro::fit) through the C API. Handles are boxed Rust values;
//! errors go to getLastError and no panic crosses the FFI boundary (api::run).
use crate::api::{inst, run, st};
use crate::types::*;
use libc::{c_char, c_int, c_void};
use roadrunner_nitro::fit::trf::Status;
use roadrunner_nitro::fit::{bootstrap, fisher, fit, petab, profile, Bootstrap, BootstrapOptions, End, Kind, Method, Prior, FitOptions, FitResult, Global, ProfileOptions, Profiles, Measurement, Noise, ObservableDef, ParamDef, Problem, ProblemDef, Scale, Value, PredPoint, Prediction};
use std::ptr::null_mut;

type R<T> = Result<T, String>;

pub type FitProblemHandle = *mut c_void;
pub type FitOptionsHandle = *mut c_void;
pub type FitResultHandle = *mut c_void;
pub type FitProfileHandle = *mut c_void;
pub type FitBootstrapHandle = *mut c_void;
pub type FitPredictionHandle = *mut c_void;
pub type FitProgressCallback = Option<unsafe extern "C" fn(c_int, c_int, f64, *mut c_void) -> c_int>;

/// A problem: its definition, compiled on first use and again after a change.
struct Prob { def: ProblemDef, p: Option<Problem>, tol: (f64, f64) }

impl Prob {
    fn new(def: ProblemDef) -> Prob { Prob { def, p: None, tol: (1e-8, 1e-12) } }
    fn get(&mut self) -> R<&Problem> {
        if self.p.is_none() {
            let mut p = Problem::new(self.def.clone())?;
            (p.rtol, p.atol) = self.tol;
            self.p = Some(p);
        }
        Ok(self.p.as_ref().unwrap())
    }
    fn changed(&mut self) -> &mut ProblemDef { self.p = None; &mut self.def }
}

struct Res { r: FitResult }

unsafe fn prob<'a>(h: FitProblemHandle) -> R<&'a mut Prob> { (h as *mut Prob).as_mut().ok_or_else(|| "NULL fitting problem handle".to_string()) }
unsafe fn opts<'a>(h: FitOptionsHandle) -> R<&'a mut FitOptions> { (h as *mut FitOptions).as_mut().ok_or_else(|| "NULL options handle".to_string()) }
unsafe fn res<'a>(h: FitResultHandle) -> R<&'a Res> { (h as *const Res).as_ref().ok_or_else(|| "NULL result handle".to_string()) }

/// An optional C string (NULL: "").
unsafe fn opt_st(p: *const c_char) -> String { cstr(p).unwrap_or_default() }

/// n doubles from a C array.
unsafe fn doubles(p: *const f64, n: c_int) -> R<Vec<f64>> {
    if n < 0 { return Err("negative length".into()); }
    if n == 0 { return Ok(vec![]); }
    if p.is_null() { return Err("NULL array argument".into()); }
    Ok(std::slice::from_raw_parts(p, n as usize).to_vec())
}

/// theta of the problem's length.
unsafe fn theta(pr: &Problem, p: *const f64, n: c_int) -> R<Vec<f64>> {
    let t = doubles(p, n)?;
    if t.len() != pr.n_free() { return Err(format!("expected {} parameter values, got {}", pr.n_free(), t.len())); }
    Ok(t)
}

fn status_code(s: Status) -> c_int {
    match s { Status::Failed => 0, Status::MaxEval => 1, Status::Gtol => 2, Status::Ftol => 3, Status::Xtol => 4, Status::FtolXtol => 5, Status::Cancelled => 6, Status::LineSearch => 7 }
}

fn boxed<T>(v: T) -> *mut c_void { Box::into_raw(Box::new(v)) as *mut c_void }

// ---------------------------------------------------------------- problem

#[no_mangle]
pub unsafe extern "C" fn fitLoadPEtab(yamlPath: *const c_char) -> FitProblemHandle {
    run(null_mut(), || {
        let def = petab::load(std::path::Path::new(&st(yamlPath)?))?;
        let mut p = Prob::new(def);
        p.get()?; // report problems with the files now
        Ok(boxed(p))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitCreateProblem(rr: RRHandle) -> FitProblemHandle {
    run(null_mut(), || {
        let i = inst(rr)?;
        if !i.rr.is_model_loaded() { return Err("A model needs to be loaded before one can use this method".into()); }
        Ok(boxed(Prob::new(ProblemDef { sbml: i.rr.get_sbml()?, ..Default::default() })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitCreateProblemFromSBML(sbml: *const c_char) -> FitProblemHandle {
    run(null_mut(), || {
        let sbml = st(sbml)?;
        roadrunner_nitro::sbml::from_sbml(&sbml).map_err(|e| e.to_string())?;
        Ok(boxed(Prob::new(ProblemDef { sbml, ..Default::default() })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitAddParameter(p: FitProblemHandle, id: *const c_char, scale: *const c_char, lowerBound: f64,
                                         upperBound: f64, nominalValue: f64, estimate: bool) -> bool {
    run(false, || {
        let pr = prob(p)?;
        let id = st(id)?;
        if pr.def.params.iter().any(|q| q.id == id) { return Err(format!("parameter '{id}' already added")); }
        let scale = Scale::parse(&opt_st(scale))?;
        pr.changed().params.push(ParamDef { id, scale, lb: lowerBound, ub: upperBound, nominal: nominalValue, estimate, prior: None });
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitSetParameterPrior(p: FitProblemHandle, id: *const c_char, priorType: *const c_char, a: f64, b: f64) -> bool {
    run(false, || {
        let pr = prob(p)?;
        let id = st(id)?;
        let prior = Prior::parse(&opt_st(priorType), &format!("{a};{b}"))?;
        let j = pr.def.params.iter().position(|q| q.id == id).ok_or(format!("parameter '{id}' is not in the parameter table"))?;
        pr.changed().params[j].prior = prior;
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitAddCondition(p: FitProblemHandle, id: *const c_char, n: c_int, targets: *const *const c_char,
                                         values: *const *const c_char) -> bool {
    run(false, || {
        let pr = prob(p)?;
        let id = st(id)?;
        if pr.def.conditions.iter().any(|c| c.0 == id) { return Err(format!("condition '{id}' already added")); }
        if n < 0 || (n > 0 && (targets.is_null() || values.is_null())) { return Err("bad condition arrays".into()); }
        let mut e = vec![];
        for k in 0..n as usize {
            let t = st(*targets.add(k))?;
            let v = opt_st(*values.add(k));
            let v = v.trim();
            e.push((t, match v.parse::<f64>() {
                Ok(x) => Value::Num(x),
                Err(_) if v.is_empty() || v.eq_ignore_ascii_case("nan") => Value::Num(f64::NAN),
                Err(_) => Value::Par(v.to_string()),
            }));
        }
        pr.changed().conditions.push((id, e));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitAddObservable(p: FitProblemHandle, id: *const c_char, formula: *const c_char, noiseFormula: *const c_char,
                                          transformation: *const c_char, noiseDistribution: *const c_char) -> bool {
    run(false, || {
        let pr = prob(p)?;
        let id = st(id)?;
        if pr.def.observables.iter().any(|o| o.id == id) { return Err(format!("observable '{id}' already added")); }
        let o = ObservableDef { id, formula: st(formula)?, noise_formula: st(noiseFormula)?,
                                transform: Scale::parse(&opt_st(transformation))?, noise: Noise::parse(&opt_st(noiseDistribution))? };
        pr.changed().observables.push(o);
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitAddMeasurements(p: FitProblemHandle, conditionId: *const c_char, observableId: *const c_char, n: c_int,
                                            times: *const f64, values: *const f64) -> bool {
    run(false, || {
        let pr = prob(p)?;
        let (c, o) = (st(conditionId)?, st(observableId)?);
        let (t, v) = (doubles(times, n)?, doubles(values, n)?);
        pr.changed().measurements.extend(t.into_iter().zip(v).map(|(time, value)| Measurement { condition: c.clone(), observable: o.clone(), time, value, ..Default::default() }));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitAddPreequilibratedMeasurements(p: FitProblemHandle, preequilibrationId: *const c_char, conditionId: *const c_char,
                                                           observableId: *const c_char, n: c_int, times: *const f64, values: *const f64) -> bool {
    run(false, || {
        let pr = prob(p)?;
        let (pc, c, o) = (st(preequilibrationId)?, st(conditionId)?, st(observableId)?);
        let (t, v) = (doubles(times, n)?, doubles(values, n)?);
        pr.changed().measurements.extend(t.into_iter().zip(v).map(|(time, value)|
            Measurement { condition: c.clone(), preeq_condition: pc.clone(), observable: o.clone(), time, value, ..Default::default() }));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitSetTolerances(p: FitProblemHandle, rtol: f64, atol: f64) -> bool {
    run(false, || {
        let pr = prob(p)?;
        if !(rtol > 0.0 && atol > 0.0) { return Err("tolerances must be > 0".into()); }
        pr.tol = (rtol, atol);
        if let Some(q) = pr.p.as_mut() { (q.rtol, q.atol) = (rtol, atol); }
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitFreeProblem(p: FitProblemHandle) -> bool {
    run(false, || { if !p.is_null() { drop(Box::from_raw(p as *mut Prob)); } Ok(true) })
}

#[no_mangle]
pub unsafe extern "C" fn fitGetNumFreeParameters(p: FitProblemHandle) -> c_int {
    run(-1, || Ok(prob(p)?.get()?.n_free() as c_int))
}

#[no_mangle]
pub unsafe extern "C" fn fitGetFreeParameterIds(p: FitProblemHandle) -> *mut RRStringArray {
    run(null_mut(), || Ok(string_array(&prob(p)?.get()?.free_ids())))
}

#[no_mangle]
pub unsafe extern "C" fn fitGetFreeParameterScales(p: FitProblemHandle) -> *mut RRStringArray {
    run(null_mut(), || {
        let q = prob(p)?.get()?;
        Ok(string_array(&q.free.iter().map(|&j| q.params[j].scale.name()).collect::<Vec<_>>()))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitGetLowerBounds(p: FitProblemHandle) -> *mut RRVector { run(null_mut(), || Ok(vector(&prob(p)?.get()?.bounds().0))) }

#[no_mangle]
pub unsafe extern "C" fn fitGetUpperBounds(p: FitProblemHandle) -> *mut RRVector { run(null_mut(), || Ok(vector(&prob(p)?.get()?.bounds().1))) }

#[no_mangle]
pub unsafe extern "C" fn fitGetNominalValues(p: FitProblemHandle) -> *mut RRVector { run(null_mut(), || Ok(vector(&prob(p)?.get()?.nominal()))) }

#[no_mangle]
pub unsafe extern "C" fn fitIsLeastSquares(p: FitProblemHandle) -> c_int { run(-1, || Ok(prob(p)?.get()?.least_squares as c_int)) }

#[no_mangle]
pub unsafe extern "C" fn fitGetNumMeasurements(p: FitProblemHandle) -> c_int { run(-1, || Ok(prob(p)?.get()?.measurements.len() as c_int)) }

// ---------------------------------------------------------------- objective

#[no_mangle]
pub unsafe extern "C" fn fitObjective(p: FitProblemHandle, theta_: *const f64, n: c_int, value: *mut f64) -> bool {
    run(false, || {
        let q = prob(p)?.get()?;
        if value.is_null() { return Err("NULL output argument".into()); }
        *value = q.evaluate(&theta(q, theta_, n)?, false, false)?.nllh;
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitGradient(p: FitProblemHandle, theta_: *const f64, n: c_int, value: *mut f64) -> *mut RRVector {
    run(null_mut(), || {
        let q = prob(p)?.get()?;
        let e = q.evaluate(&theta(q, theta_, n)?, true, false)?;
        if !value.is_null() { *value = e.nllh; }
        Ok(vector(&e.grad))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitResiduals(p: FitProblemHandle, theta_: *const f64, n: c_int) -> *mut RRVector {
    run(null_mut(), || {
        let q = prob(p)?.get()?;
        Ok(vector(&q.evaluate(&theta(q, theta_, n)?, false, true)?.res))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitResidualJacobian(p: FitProblemHandle, theta_: *const f64, n: c_int) -> *mut RRDoubleMatrix {
    run(null_mut(), || {
        let q = prob(p)?.get()?;
        let e = q.evaluate(&theta(q, theta_, n)?, false, true)?;
        Ok(matrix(e.res.len(), q.n_free(), &e.jac))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitSimulateMeasurements(p: FitProblemHandle, theta_: *const f64, n: c_int) -> *mut RRVector {
    run(null_mut(), || {
        let q = prob(p)?.get()?;
        Ok(vector(&q.simulate_measurements(&theta(q, theta_, n)?)?))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitGetResidualTable(p: FitProblemHandle, theta_: *const f64, n: c_int) -> *mut RRDoubleMatrix {
    run(null_mut(), || {
        let q = prob(p)?.get()?;
        let t = q.residual_table(&theta(q, theta_, n)?)?;
        let data: Vec<f64> = q.measurements.iter().zip(&t).flat_map(|(m, r)| std::iter::once(m.time).chain(r.iter().copied())).collect();
        Ok(matrix(t.len(), 6, &data))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitGetMeasurementObservableIds(p: FitProblemHandle) -> *mut RRStringArray {
    run(null_mut(), || Ok(string_array(&prob(p)?.get()?.measurements.iter().map(|m| m.observable.clone()).collect::<Vec<_>>())))
}

#[no_mangle]
pub unsafe extern "C" fn fitGetMeasurementConditionIds(p: FitProblemHandle) -> *mut RRStringArray {
    run(null_mut(), || Ok(string_array(&prob(p)?.get()?.measurements.iter().map(|m| m.condition.clone()).collect::<Vec<_>>())))
}

// ---------------------------------------------------------------- optimization

#[no_mangle]
pub extern "C" fn fitCreateOptions() -> FitOptionsHandle { run(null_mut(), || Ok(boxed(FitOptions::default()))) }

#[no_mangle]
pub unsafe extern "C" fn fitSetOption(o: FitOptionsHandle, name: *const c_char, value: f64) -> bool {
    run(false, || {
        let o = opts(o)?;
        let name = st(name)?;
        let count = |what: &str| -> R<usize> {
            if value >= 0.0 && value.fract() == 0.0 && value < 1e15 { Ok(value as usize) } else { Err(format!("{what} must be a whole number >= 0")) }
        };
        let tol = || -> R<f64> { if value >= 0.0 { Ok(value) } else { Err(format!("{name} must be >= 0")) } };
        match name.as_str() {
            "n_starts" => { let v = count("n_starts")?; if v == 0 { return Err("n_starts must be >= 1".into()); } o.n_starts = v }
            "seed" => o.seed = count("seed")? as u64,
            "threads" => o.threads = count("threads")?,
            // set explicitly, ftol and gtol reach L-BFGS-B too (unset, it keeps its own 1e-12 and 1e-8)
            "ftol" => { let v = tol()?; o.trf.ftol = v; o.lbfgsb.ftol = v; }
            "xtol" => o.trf.xtol = tol()?,
            "gtol" => { let v = tol()?; o.trf.gtol = v; o.lbfgsb.gtol = v; }
            "max_nfev" => { let v = count("max_nfev")?; o.trf.max_nfev = v; o.lbfgsb.max_fev = v; }
            "population" => o.global_opts.population = count("population")?,
            "max_evals" => o.global_opts.max_evals = count("max_evals")?,
            "polish" => o.polish = value != 0.0,
            _ => return Err(format!("unknown option '{name}' (n_starts, seed, threads, ftol, xtol, gtol, max_nfev, population, max_evals, polish)")),
        }
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitSetGlobalMethod(o: FitOptionsHandle, method: *const c_char) -> bool {
    run(false, || {
        let o = opts(o)?;
        o.global = if method.is_null() { None } else {
            let m = st(method)?;
            if m.is_empty() || m.eq_ignore_ascii_case("none") { None } else { Some(Global::parse(&m)?) }
        };
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitSetMethod(o: FitOptionsHandle, method: *const c_char) -> bool {
    run(false, || {
        let o = opts(o)?;
        o.method = if method.is_null() { Method::Auto } else { Method::parse(&st(method)?)? };
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitSetStartPoint(o: FitOptionsHandle, theta_: *const f64, n: c_int) -> bool {
    run(false, || {
        let o = opts(o)?;
        let t = doubles(theta_, n)?;
        o.x0 = (!t.is_empty()).then_some(t);
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitFreeOptions(o: FitOptionsHandle) -> bool {
    run(false, || { if !o.is_null() { drop(Box::from_raw(o as *mut FitOptions)); } Ok(true) })
}

/// The callback and its user pointer, shared with the worker threads (calls are serialized by fit()).
struct Cb { f: unsafe extern "C" fn(c_int, c_int, f64, *mut c_void) -> c_int, user: *mut c_void }
unsafe impl Sync for Cb {}
unsafe impl Send for Cb {}

#[no_mangle]
pub unsafe extern "C" fn fitRun(p: FitProblemHandle, o: FitOptionsHandle, callback: FitProgressCallback, user: *mut c_void) -> FitResultHandle {
    run(null_mut(), || {
        let q = prob(p)?.get()?;
        let def = FitOptions::default();
        let o = if o.is_null() { &def } else { &*opts(o)? };
        let cb = callback.map(|f| Cb { f, user });
        let progress = |done: usize, total: usize, best: f64| -> bool {
            let c = cb.as_ref().unwrap();
            unsafe { (c.f)(done as c_int, total as c_int, best, c.user) != 0 }
        };
        let r = fit(q, o, cb.is_some().then_some(&progress as &(dyn Fn(usize, usize, f64) -> bool + Sync)))?;
        Ok(boxed(Res { r }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitGetNumStarts(r: FitResultHandle) -> c_int { run(-1, || Ok(res(r)?.r.starts.len() as c_int)) }

#[no_mangle]
pub unsafe extern "C" fn fitGetBest(r: FitResultHandle, value: *mut f64) -> *mut RRVector {
    run(null_mut(), || {
        let b = res(r)?.r.best();
        if !value.is_null() { *value = b.nllh; }
        Ok(vector(&b.x))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitGetStarts(r: FitResultHandle) -> *mut RRDoubleMatrix {
    run(null_mut(), || {
        let r = &res(r)?.r;
        let n = r.ids.len();
        let data: Vec<f64> = r.starts.iter().flat_map(|s| {
            [s.start as f64, s.nllh, status_code(s.status) as f64, s.nfev as f64, s.njev as f64, s.nit as f64].into_iter().chain(s.x.iter().copied())
        }).collect();
        Ok(matrix(r.starts.len(), 6 + n, &data))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitGetStartPoints(r: FitResultHandle) -> *mut RRDoubleMatrix {
    run(null_mut(), || {
        let r = &res(r)?.r;
        Ok(matrix(r.starts.len(), r.ids.len(), &r.starts.iter().flat_map(|s| s.x0.iter().copied()).collect::<Vec<_>>()))
    })
}

#[no_mangle]
pub extern "C" fn fitGetStatusMessage(status: c_int) -> *const c_char {
    let s: &'static std::ffi::CStr = match status {
        0 => c"the starting point could not be evaluated",
        1 => c"maximum number of function evaluations reached",
        2 => c"gradient small enough (gtol)",
        3 => c"objective change small enough (ftol)",
        4 => c"step small enough (xtol)",
        5 => c"objective change and step small enough (ftol, xtol)",
        6 => c"cancelled",
        7 => c"no further decrease along the search direction (L-BFGS-B)",
        _ => c"unknown status",
    };
    s.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn fitGetInformationCriteria(r: FitResultHandle, aic: *mut f64, aicc: *mut f64, bic: *mut f64) -> bool {
    run(false, || {
        let (a, ac, b) = res(r)?.r.information_criteria();
        if !aic.is_null() { *aic = a; }
        if !aicc.is_null() { *aicc = ac; }
        if !bic.is_null() { *bic = b; }
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitFreeResult(r: FitResultHandle) -> bool {
    run(false, || { if !r.is_null() { drop(Box::from_raw(r as *mut Res)); } Ok(true) })
}

// ---------------------------------------------------------------- uncertainty

fn end_code(e: End) -> c_int { match e { End::Threshold => 0, End::Bound => 1, End::MaxPoints => 2, End::Failed => 3, End::Cancelled => 4 } }

unsafe fn prof<'a>(h: FitProfileHandle) -> R<&'a Profiles> { (h as *const Profiles).as_ref().ok_or_else(|| "NULL profile handle".to_string()) }

#[no_mangle]
pub unsafe extern "C" fn fitProfile(p: FitProblemHandle, theta_: *const f64, n: c_int, level: f64, maxPoints: c_int,
                                    callback: FitProgressCallback, user: *mut c_void) -> FitProfileHandle {
    run(null_mut(), || {
        let q = prob(p)?.get()?;
        let t = theta(q, theta_, n)?;
        if maxPoints < 0 { return Err("maxPoints must be >= 0".into()); }
        let mut o = ProfileOptions { level, ..Default::default() };
        if maxPoints > 0 { o.max_points = maxPoints as usize; }
        let cb = callback.map(|f| Cb { f, user });
        let progress = |done: usize, total: usize, best: f64| -> bool {
            let c = cb.as_ref().unwrap();
            unsafe { (c.f)(done as c_int, total as c_int, best, c.user) != 0 }
        };
        let r = profile(q, &t, &o, cb.is_some().then_some(&progress as &(dyn Fn(usize, usize, f64) -> bool + Sync)))?;
        Ok(boxed(r))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitGetNumProfiles(h: FitProfileHandle) -> c_int { run(-1, || Ok(prof(h)?.params.len() as c_int)) }

#[no_mangle]
pub unsafe extern "C" fn fitGetProfileInfo(h: FitProfileHandle, fOpt: *mut f64, threshold: *mut f64, better: *mut f64) -> bool {
    run(false, || {
        let r = prof(h)?;
        if !fOpt.is_null() { *fOpt = r.f_opt; }
        if !threshold.is_null() { *threshold = r.threshold; }
        if !better.is_null() { *better = r.better.as_ref().map_or(f64::NAN, |b| b.0); }
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitGetProfile(h: FitProfileHandle, i: c_int) -> *mut RRDoubleMatrix {
    run(null_mut(), || {
        let r = prof(h)?;
        let pp = r.params.get(usize::try_from(i).map_err(|_| "negative index")?).ok_or("profile index out of range")?;
        let n = r.ids.len();
        let data: Vec<f64> = pp.points.iter().flat_map(|q| [q.value, q.nllh].into_iter().chain(q.x.iter().copied())).collect();
        Ok(matrix(pp.points.len(), 2 + n, &data))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitGetProfileInterval(h: FitProfileHandle, i: c_int, index: *mut c_int, lower: *mut f64, upper: *mut f64,
                                               endLower: *mut c_int, endUpper: *mut c_int) -> bool {
    run(false, || {
        let r = prof(h)?;
        let pp = r.params.get(usize::try_from(i).map_err(|_| "negative index")?).ok_or("profile index out of range")?;
        if !index.is_null() { *index = pp.index as c_int; }
        if !lower.is_null() { *lower = pp.lower.unwrap_or(f64::NAN); }
        if !upper.is_null() { *upper = pp.upper.unwrap_or(f64::NAN); }
        if !endLower.is_null() { *endLower = end_code(pp.end_lower); }
        if !endUpper.is_null() { *endUpper = end_code(pp.end_upper); }
        Ok(true)
    })
}

#[no_mangle]
pub extern "C" fn fitGetProfileEndMessage(code: c_int) -> *const c_char {
    let s: &'static std::ffi::CStr = match code {
        0 => c"threshold crossed",
        1 => c"bound reached below the threshold",
        2 => c"point budget used up below the threshold",
        3 => c"re-fit failed",
        4 => c"cancelled",
        _ => c"unknown end code",
    };
    s.as_ptr()
}

unsafe fn boot<'a>(h: FitBootstrapHandle) -> R<&'a Bootstrap> { (h as *const Bootstrap).as_ref().ok_or_else(|| "NULL bootstrap handle".to_string()) }

#[no_mangle]
pub unsafe extern "C" fn fitBootstrap(p: FitProblemHandle, theta_: *const f64, n: c_int, kind: *const c_char, replicates: c_int,
                                      seed: c_int, level: f64, callback: FitProgressCallback, user: *mut c_void) -> FitBootstrapHandle {
    run(null_mut(), || {
        let q = prob(p)?.get()?;
        let t = theta(q, theta_, n)?;
        let k = if kind.is_null() { Kind::Parametric } else { Kind::parse(&st(kind)?)? };
        if replicates < 0 || seed < 0 { return Err("replicates and seed must be >= 0".into()); }
        let mut o = BootstrapOptions { kind: k, seed: seed as u64, level, ..Default::default() };
        if replicates > 0 { o.n = replicates as usize; }
        let cb = callback.map(|f| Cb { f, user });
        let progress = |done: usize, total: usize, best: f64| -> bool {
            let c = cb.as_ref().unwrap();
            unsafe { (c.f)(done as c_int, total as c_int, best, c.user) != 0 }
        };
        let r = bootstrap(q, &t, &o, cb.is_some().then_some(&progress as &(dyn Fn(usize, usize, f64) -> bool + Sync)))?;
        Ok(boxed(r))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitGetBootstrapReplicates(h: FitBootstrapHandle) -> *mut RRDoubleMatrix {
    run(null_mut(), || {
        let r = boot(h)?;
        let n = r.ids.len();
        let data: Vec<f64> = r.replicates.iter().flat_map(|q| [q.nllh, status_code(q.status) as f64].into_iter().chain(q.x.iter().copied())).collect();
        Ok(matrix(r.replicates.len(), 2 + n, &data))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitGetBootstrapIntervals(h: FitBootstrapHandle, numFailed: *mut c_int) -> *mut RRDoubleMatrix {
    run(null_mut(), || {
        let r = boot(h)?;
        if !numFailed.is_null() { *numFailed = r.n_failed as c_int; }
        let data: Vec<f64> = (0..r.ids.len()).flat_map(|k| [r.x_opt[k], r.median[k], r.lower[k], r.upper[k], r.at_bound[k] as u8 as f64]).collect();
        Ok(matrix(r.ids.len(), 5, &data))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitFreeBootstrap(h: FitBootstrapHandle) -> bool {
    run(false, || { if !h.is_null() { drop(Box::from_raw(h as *mut Bootstrap)); } Ok(true) })
}

// ---------------------------------------------------------------- predictions and bands

/// A prediction over a grid: every output at every time, time-major (point = time index * outputs + output index).
struct Pred { p: Prediction, times: Vec<f64>, nout: usize }

unsafe fn pred<'a>(h: FitPredictionHandle) -> R<&'a Pred> { (h as *const Pred).as_ref().ok_or_else(|| "NULL prediction handle".to_string()) }

#[no_mangle]
pub unsafe extern "C" fn fitCreatePrediction(p: FitProblemHandle, conditionId: *const c_char, preequilibrationId: *const c_char,
                                             nOutputs: c_int, outputs: *const *const c_char, nTimes: c_int, times: *const f64) -> FitPredictionHandle {
    run(null_mut(), || {
        let pr = prob(p)?;
        let cond = st(conditionId)?;
        let pre = opt_st(preequilibrationId);
        if nOutputs <= 0 || nTimes <= 0 { return Err("a prediction needs at least one output and one time".into()); }
        if outputs.is_null() { return Err("NULL outputs".into()); }
        let outs: Vec<String> = (0..nOutputs as usize).map(|k| st(*outputs.add(k))).collect::<R<_>>()?;
        let ts = doubles(times, nTimes)?;
        let points: Vec<PredPoint> = ts.iter().flat_map(|&t| outs.iter().map(move |o| (t, o)))
            .map(|(time, o)| PredPoint { condition: cond.clone(), preeq: pre.clone(), output: o.clone(), time }).collect();
        let p = Prediction::new(&pr.def, &[], &points, pr.tol.0, pr.tol.1)?;
        Ok(boxed(Pred { p, times: ts, nout: outs.len() }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitGetPredictionValues(h: FitPredictionHandle, theta_: *const f64, n: c_int) -> *mut RRDoubleMatrix {
    run(null_mut(), || {
        let h = pred(h)?;
        let y = h.p.values(&theta(&h.p.problem, theta_, n)?)?;
        let data: Vec<f64> = h.times.iter().enumerate()
            .flat_map(|(i, &t)| std::iter::once(t).chain(y[i * h.nout..(i + 1) * h.nout].iter().copied())).collect();
        Ok(matrix(h.times.len(), h.nout + 1, &data))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitGetPredictionBandsLinear(h: FitPredictionHandle, theta_: *const f64, n: c_int, cov: *const f64,
                                                     level: f64) -> *mut RRDoubleMatrix {
    run(null_mut(), || {
        let h = pred(h)?;
        let t = theta(&h.p.problem, theta_, n)?;
        let c = doubles(cov, n.saturating_mul(n))?;
        let b = h.p.linear(&t, &c, level)?;
        let data: Vec<f64> = b.iter().enumerate()
            .flat_map(|(k, r)| [h.times[k / h.nout], (k % h.nout) as f64, r[0], r[1], r[2], r[3]]).collect();
        Ok(matrix(b.len(), 6, &data))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitGetPredictionBandsEnsemble(h: FitPredictionHandle, thetas: *const f64, members: c_int, n: c_int,
                                                       level: f64, numFailed: *mut c_int) -> *mut RRDoubleMatrix {
    run(null_mut(), || {
        let h = pred(h)?;
        if n as usize != h.p.n_free() { return Err(format!("expected {} parameter values per member, got {n}", h.p.n_free())); }
        let t = doubles(thetas, members.saturating_mul(n))?;
        let (b, failed) = h.p.ensemble(&t, level)?;
        if !numFailed.is_null() { *numFailed = failed as c_int; }
        let data: Vec<f64> = b.iter().enumerate()
            .flat_map(|(k, r)| [h.times[k / h.nout], (k % h.nout) as f64, r[0], r[1], r[2]]).collect();
        Ok(matrix(b.len(), 5, &data))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitFreePrediction(h: FitPredictionHandle) -> bool {
    run(false, || { if !h.is_null() { drop(Box::from_raw(h as *mut Pred)); } Ok(true) })
}

#[no_mangle]
pub unsafe extern "C" fn fitFreeProfile(h: FitProfileHandle) -> bool {
    run(false, || { if !h.is_null() { drop(Box::from_raw(h as *mut Profiles)); } Ok(true) })
}

#[no_mangle]
pub unsafe extern "C" fn fitFisherIntervals(p: FitProblemHandle, theta_: *const f64, n: c_int, level: f64) -> *mut RRDoubleMatrix {
    run(null_mut(), || {
        let q = prob(p)?.get()?;
        let f = fisher(q, &theta(q, theta_, n)?, level)?;
        let k = f.x.len();
        let data: Vec<f64> = (0..k).flat_map(|i| [f.x[i], f.sd[i], f.lower[i], f.upper[i], f.identifiable[i] as u8 as f64]).collect();
        Ok(matrix(k, 5, &data))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fitFisherCovariance(p: FitProblemHandle, theta_: *const f64, n: c_int) -> *mut RRDoubleMatrix {
    run(null_mut(), || {
        let q = prob(p)?.get()?;
        let f = fisher(q, &theta(q, theta_, n)?, 0.95)?;
        let k = f.x.len();
        Ok(matrix(k, k, &f.cov))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{createRRInstance, freeRRInstance, getLastError, loadSBML};
    use crate::utilities::{freeMatrix, freeStringArray, freeVector};
    use std::ffi::{CStr, CString};

    const ANT: &str = "model decay
        compartment C = 1
        species S1 in C, S2 in C
        J1: S1 -> S2; k1*S1
        J2: S2 -> ; k2*S2
        S1 = 10; S2 = 0
        k1 = 0.5; k2 = 0.2
    end";

    fn c(s: &str) -> CString { CString::new(s).unwrap() }
    unsafe fn err() -> String { CStr::from_ptr(getLastError()).to_string_lossy().into_owned() }
    unsafe fn vec_of(v: *mut RRVector) -> Vec<f64> {
        assert!(!v.is_null(), "{}", err());
        let r = std::slice::from_raw_parts((*v).Data, (*v).Count as usize).to_vec();
        freeVector(v);
        r
    }
    unsafe fn mat_of(m: *mut RRDoubleMatrix) -> (usize, usize, Vec<f64>) {
        assert!(!m.is_null(), "{}", err());
        let (r, k) = ((*m).RSize as usize, (*m).CSize as usize);
        let d = std::slice::from_raw_parts((*m).Data, r * k).to_vec();
        freeMatrix(m);
        (r, k, d)
    }

    /// The decay problem built through the C API on a RoadRunner instance: two conditions (S1(0) estimated in the
    /// second), observables S1 and scale * S2, data from k1 = 0.4, k2 = 0.25, scale = 3, S1(0) = 20.
    unsafe fn build() -> FitProblemHandle {
        let rr = createRRInstance();
        let sbml = c(&antimony::sbml::write_sbml(&antimony::parse(ANT).document));
        assert!(loadSBML(rr, sbml.as_ptr()), "{}", err());
        let p = fitCreateProblem(rr);
        assert!(!p.is_null(), "{}", err());
        freeRRInstance(rr); // the problem keeps its own copy of the model
        let lin = c("lin");
        for (id, sc, lb, ub, nom, est) in [("k1", "log10", 1e-3, 1e2, 0.5, true), ("k2", "log10", 1e-3, 1e2, 0.2, true),
                                           ("scale", "log", 0.1, 10.0, 2.0, true), ("S1_init", "lin", 1.0, 50.0, 15.0, true)] {
            assert!(fitAddParameter(p, c(id).as_ptr(), c(sc).as_ptr(), lb, ub, nom, est), "{}", err());
        }
        assert!(fitAddCondition(p, c("c1").as_ptr(), 0, std::ptr::null(), std::ptr::null()));
        let (t, v) = (c("S1"), c("S1_init"));
        assert!(fitAddCondition(p, c("c2").as_ptr(), 1, [t.as_ptr()].as_ptr(), [v.as_ptr()].as_ptr()));
        assert!(fitAddObservable(p, c("A").as_ptr(), c("S1").as_ptr(), c("0.1").as_ptr(), lin.as_ptr(), std::ptr::null()));
        assert!(fitAddObservable(p, c("B").as_ptr(), c("scale*S2").as_ptr(), c("0.05").as_ptr(), c("log10").as_ptr(), c("normal").as_ptr()));
        let times = [0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0];
        for (cond, s10) in [("c1", 10.0), ("c2", 20.0)] {
            let (k1, k2) = (0.4f64, 0.25f64);
            let a: Vec<f64> = times.iter().map(|t| s10 * (-k1 * t).exp()).collect();
            let b: Vec<f64> = times.iter().map(|t| 3.0 * s10 * k1 / (k2 - k1) * ((-k1 * t).exp() - (-k2 * t).exp())).collect();
            assert!(fitAddMeasurements(p, c(cond).as_ptr(), c("A").as_ptr(), 7, times.as_ptr(), a.as_ptr()));
            assert!(fitAddMeasurements(p, c(cond).as_ptr(), c("B").as_ptr(), 7, times.as_ptr(), b.as_ptr()));
        }
        p
    }

    #[test]
    fn problem_objective_and_fit() {
        unsafe {
            let p = build();
            assert_eq!(fitGetNumFreeParameters(p), 4);
            assert_eq!(fitGetNumMeasurements(p), 28);
            assert_eq!(fitIsLeastSquares(p), 1);
            let ids = fitGetFreeParameterIds(p);
            assert_eq!((*ids).Count, 4);
            assert_eq!(CStr::from_ptr(*(*ids).String.add(2)).to_str().unwrap(), "scale");
            freeStringArray(ids);
            assert_eq!(vec_of(fitGetLowerBounds(p)), [-3.0, -3.0, 0.1f64.ln(), 1.0]);
            // objective and gradient against the Rust core, through a finite difference
            let th = [0.6f64.log10(), 0.15f64.log10(), 2.5f64.ln(), 12.0];
            let mut f = 0.0;
            assert!(fitObjective(p, th.as_ptr(), 4, &mut f));
            let mut f2 = 0.0;
            let g = vec_of(fitGradient(p, th.as_ptr(), 4, &mut f2));
            assert_eq!(f.to_bits(), f2.to_bits());
            let h = 1e-6;
            let mut tp = th;
            tp[0] += h;
            let mut fp = 0.0;
            assert!(fitObjective(p, tp.as_ptr(), 4, &mut fp));
            assert!(((fp - f) / h - g[0]).abs() < 1e-3 * g[0].abs(), "{} vs {}", (fp - f) / h, g[0]);
            let r = vec_of(fitResiduals(p, th.as_ptr(), 4));
            assert!((0.5 * r.iter().map(|x| x * x).sum::<f64>() - f).abs() < 30.0); // f adds constant terms
            let (m, n, _) = mat_of(fitResidualJacobian(p, th.as_ptr(), 4));
            assert_eq!((m, n), (28, 4));
            // residual table: [time, measurement, simulation, sigma, residual, standardized], data minus model
            let sim = vec_of(fitSimulateMeasurements(p, th.as_ptr(), 4));
            let (tr, tc, t) = mat_of(fitGetResidualTable(p, th.as_ptr(), 4));
            assert_eq!((tr, tc), (28, 6));
            for q in 0..28 {
                let row = &t[q * 6..q * 6 + 6];
                assert_eq!(row[2].to_bits(), sim[q].to_bits());
                assert_eq!(row[4], row[1] - row[2]);
                assert!((row[5] + r[q]).abs() < 1e-12 * r[q].abs().max(1.0), "{q}: {} vs {}", row[5], -r[q]);
            }
            let (obs_ids, cond_ids) = (fitGetMeasurementObservableIds(p), fitGetMeasurementConditionIds(p));
            assert_eq!(((*obs_ids).Count, (*cond_ids).Count), (28, 28));
            freeStringArray(obs_ids);
            freeStringArray(cond_ids);
            // wrong length: an error, not a crash
            assert!(!fitObjective(p, th.as_ptr(), 3, &mut f));
            assert!(err().contains("expected 4 parameter values"), "{}", err());

            // fit with progress and options
            let o = fitCreateOptions();
            assert!(fitSetOption(o, c("n_starts").as_ptr(), 8.0) && fitSetOption(o, c("seed").as_ptr(), 3.0));
            assert!(!fitSetOption(o, c("bogus").as_ptr(), 1.0));
            unsafe extern "C" fn cb(done: c_int, total: c_int, _best: f64, user: *mut c_void) -> c_int {
                assert!(done >= 1 && done <= total);
                *(user as *mut c_int) += 1;
                0
            }
            let mut calls: c_int = 0;
            let r = fitRun(p, o, Some(cb), &mut calls as *mut c_int as *mut c_void);
            assert!(!r.is_null(), "{}", err());
            assert_eq!(calls, 8);
            assert_eq!(fitGetNumStarts(r), 8);
            let mut best = 0.0;
            let x = vec_of(fitGetBest(r, &mut best));
            let truth = [0.4f64.log10(), 0.25f64.log10(), 3f64.ln(), 20.0];
            for k in 0..4 { assert!((x[k] - truth[k]).abs() < 1e-4 * truth[k].abs().max(1.0), "{x:?}"); }
            let (ns, nc, starts) = mat_of(fitGetStarts(r));
            assert_eq!((ns, nc), (8, 10));
            assert_eq!(starts[1].to_bits(), best.to_bits());
            assert!((2..=5).contains(&(starts[2] as c_int)), "status {}", starts[2]);
            assert_eq!(CStr::from_ptr(fitGetStatusMessage(6)).to_str().unwrap(), "cancelled");
            let (mut aic, mut aicc, mut bic) = (0.0, 0.0, 0.0);
            assert!(fitGetInformationCriteria(r, &mut aic, &mut aicc, &mut bic));
            assert!((aic - (8.0 + 2.0 * best)).abs() < 1e-9 * aic.abs().max(1.0), "{aic} {best}");
            assert!((bic - (4.0 * 28f64.ln() + 2.0 * best)).abs() < 1e-9 * bic.abs().max(1.0));
            assert!((aicc - (aic + 40.0 / 23.0)).abs() < 1e-9 * aic.abs().max(1.0));
            let (fr, fc, fi) = mat_of(fitFisherIntervals(p, x.as_ptr(), 4, 0.95));
            assert_eq!((fr, fc), (4, 5));
            for k in 0..4 { assert!(fi[k * 5 + 2] < x[k] && x[k] < fi[k * 5 + 3] && fi[k * 5 + 4] == 1.0); }

            // predictions: an observable and a formula at three times in condition c2, values and bands
            let (oa, of) = (c("A"), c("S1 + S2"));
            let pt = [1.0, 4.0, 8.0];
            let ph = fitCreatePrediction(p, c("c2").as_ptr(), std::ptr::null(), 2, [oa.as_ptr(), of.as_ptr()].as_ptr(), 3, pt.as_ptr());
            assert!(!ph.is_null(), "{}", err());
            let (vr, vc, vals) = mat_of(fitGetPredictionValues(ph, x.as_ptr(), 4));
            assert_eq!((vr, vc), (3, 3));
            let (s10, k1) = (x[3], 10f64.powf(x[0]));
            for i in 0..3 {
                assert_eq!(vals[i * 3], pt[i]);
                assert!((vals[i * 3 + 1] - s10 * (-k1 * pt[i]).exp()).abs() < 1e-5 * s10, "{i}: {}", vals[i * 3 + 1]);
            }
            let (_, _, cov) = mat_of(fitFisherCovariance(p, x.as_ptr(), 4));
            let (lr, lc, lin) = mat_of(fitGetPredictionBandsLinear(ph, x.as_ptr(), 4, cov.as_ptr(), 0.95));
            assert_eq!((lr, lc), (6, 6));
            for k in 0..6 {
                let row = &lin[k * 6..k * 6 + 6];
                assert_eq!((row[0], row[1]), (pt[k / 2], (k % 2) as f64));
                assert_eq!(row[2], vals[(k / 2) * 3 + 1 + k % 2]);
                assert!(row[3] > 0.0 && row[4] < row[2] && row[2] < row[5], "{row:?}");
            }
            // an ensemble of the fit three times: zero-width bands at the values
            let ens: Vec<f64> = [x.clone(), x.clone(), x.clone()].concat();
            let mut nf = -1;
            let (er, ec, eb) = mat_of(fitGetPredictionBandsEnsemble(ph, ens.as_ptr(), 3, 4, 0.95, &mut nf));
            assert_eq!((er, ec, nf), (6, 5, 0));
            for k in 0..6 { assert!((eb[k * 5 + 3] - eb[k * 5 + 2]).abs() < 1e-12 && (eb[k * 5 + 4] - lin[k * 6 + 2]).abs() < 1e-9); }
            assert!(fitGetPredictionBandsLinear(ph, x.as_ptr(), 4, cov.as_ptr(), 1.5).is_null());
            assert!(fitCreatePrediction(p, c("nope").as_ptr(), std::ptr::null(), 1, [oa.as_ptr()].as_ptr(), 1, pt.as_ptr()).is_null());
            assert!(fitFreePrediction(ph));

            // a global method, then polishing
            let og = fitCreateOptions();
            assert!(fitSetGlobalMethod(og, c("shade").as_ptr()), "{}", err());
            assert!(!fitSetGlobalMethod(og, c("bogus").as_ptr()));
            assert!(fitSetOption(og, c("max_evals").as_ptr(), 1500.0) && fitSetOption(og, c("n_starts").as_ptr(), 2.0));
            let mut gcalls: c_int = 0;
            let rg = fitRun(p, og, Some(cb), &mut gcalls as *mut c_int as *mut c_void);
            assert!(!rg.is_null(), "{}", err());
            assert!(gcalls > 2);
            let mut gbest = 0.0;
            let xg = vec_of(fitGetBest(rg, &mut gbest));
            for k in 0..4 { assert!((xg[k] - truth[k]).abs() < 1e-4 * truth[k].abs().max(1.0), "{xg:?}"); }
            fitFreeResult(rg);
            fitFreeOptions(og);

            // Levenberg-Marquardt and Nelder-Mead as the local method: the same optimum
            for (m, tol) in [("lm", 1e-4), ("levenberg-marquardt", 1e-4), ("nelder-mead", 1e-2)] {
                let om = fitCreateOptions();
                assert!(fitSetMethod(om, c(m).as_ptr()), "{}", err());
                assert!(fitSetOption(om, c("n_starts").as_ptr(), 4.0) && fitSetOption(om, c("max_nfev").as_ptr(), 4000.0));
                let rm = fitRun(p, om, None, std::ptr::null_mut());
                assert!(!rm.is_null(), "{m}: {}", err());
                let mut mbest = 0.0;
                let xm = vec_of(fitGetBest(rm, &mut mbest));
                for k in 0..4 { assert!((xm[k] - truth[k]).abs() < tol * truth[k].abs().max(1.0), "{m}: {xm:?}"); }
                fitFreeResult(rm);
                fitFreeOptions(om);
            }
            let ob = fitCreateOptions();
            assert!(!fitSetMethod(ob, c("bogus").as_ptr()) && err().contains("unknown method"));
            assert!(fitSetMethod(ob, std::ptr::null()));
            fitFreeOptions(ob);

            // profiles from the best fit: every parameter identifiable, intervals around it
            let ph = fitProfile(p, x.as_ptr(), 4, 0.95, 0, None, null_mut());
            assert!(!ph.is_null(), "{}", err());
            assert_eq!(fitGetNumProfiles(ph), 4);
            let (mut fopt, mut thr, mut better) = (0.0, 0.0, 0.0);
            assert!(fitGetProfileInfo(ph, &mut fopt, &mut thr, &mut better));
            assert!((thr - 1.920729).abs() < 1e-5 && better.is_nan(), "{thr} {better}");
            for i in 0..4 {
                let (mut k, mut lo, mut hi, mut el, mut eu) = (0, 0.0, 0.0, 9, 9);
                assert!(fitGetProfileInterval(ph, i, &mut k, &mut lo, &mut hi, &mut el, &mut eu));
                assert_eq!((k, el, eu), (i, 0, 0));
                assert!(lo < x[i as usize] && x[i as usize] < hi, "{i}: {lo} {hi}");
                let (rows, cols, _) = mat_of(fitGetProfile(ph, i));
                assert!(rows >= 3 && cols == 6);
            }
            assert!(fitGetProfile(ph, 4).is_null());
            assert_eq!(CStr::from_ptr(fitGetProfileEndMessage(1)).to_str().unwrap(), "bound reached below the threshold");
            assert!(fitFreeProfile(ph));

            // parametric bootstrap from the best fit: intervals around it, replicates as rows
            let bh = fitBootstrap(p, x.as_ptr(), 4, c("parametric").as_ptr(), 50, 1, 0.95, None, null_mut());
            assert!(!bh.is_null(), "{}", err());
            let mut nfail = -1;
            let (br, bc, bi) = mat_of(fitGetBootstrapIntervals(bh, &mut nfail));
            assert_eq!((br, bc), (4, 5));
            assert!(nfail >= 0 && nfail < 5, "{nfail}");
            for k in 0..4 { assert!(bi[k * 5 + 2] < x[k] && x[k] < bi[k * 5 + 3] && bi[k * 5 + 4] == 0.0, "{k}: {:?}", &bi[k * 5..k * 5 + 5]); }
            let (rr_, rc, _) = mat_of(fitGetBootstrapReplicates(bh));
            assert_eq!((rr_, rc), (50, 6));
            assert!(fitBootstrap(p, x.as_ptr(), 4, c("bogus").as_ptr(), 5, 0, 0.95, None, null_mut()).is_null());
            assert!(fitFreeBootstrap(bh));
            assert!(fitFreeResult(r));

            // cancel after the first start
            unsafe extern "C" fn stop(_d: c_int, _t: c_int, _b: f64, _u: *mut c_void) -> c_int { 1 }
            assert!(fitSetOption(o, c("threads").as_ptr(), 1.0));
            let r = fitRun(p, o, Some(stop), std::ptr::null_mut());
            let (_, _, s) = mat_of(fitGetStarts(r));
            assert_eq!(s.chunks(10).filter(|row| row[2] == 6.0).count(), 7);
            assert!(fitFreeResult(r) && fitFreeOptions(o) && fitFreeProblem(p));
        }
    }

    #[test]
    fn lbfgsb_takes_ftol_and_gtol() {
        // ftol and gtol set through fitSetOption reach L-BFGS-B; unset, it keeps its own defaults
        unsafe {
            let p = build();
            let total_nfev = |ftol: Option<f64>| -> f64 {
                let o = fitCreateOptions();
                assert!(fitSetMethod(o, c("lbfgsb").as_ptr()) && fitSetOption(o, c("n_starts").as_ptr(), 3.0));
                if let Some(v) = ftol {
                    assert!(fitSetOption(o, c("ftol").as_ptr(), v) && fitSetOption(o, c("gtol").as_ptr(), v));
                }
                let r = fitRun(p, o, None, null_mut());
                assert!(!r.is_null(), "{}", err());
                let (_, nc, s) = mat_of(fitGetStarts(r));
                fitFreeResult(r);
                fitFreeOptions(o);
                s.chunks(nc).map(|row| row[3]).sum()
            };
            let o = fitCreateOptions();
            let d = &*(o as *const FitOptions);
            assert_eq!((d.lbfgsb.ftol, d.lbfgsb.gtol), (1e-12, 1e-8));
            fitFreeOptions(o);
            let (tight, loose) = (total_nfev(None), total_nfev(Some(1e-1)));
            assert!(loose < tight, "loose {loose} tight {tight}");
            assert!(fitFreeProblem(p));
        }
    }

    #[test]
    fn errors_are_reported() {
        unsafe {
            assert!(fitLoadPEtab(c("no/such/problem.yaml").as_ptr()).is_null());
            assert!(err().contains("PEtab YAML"), "{}", err());
            assert!(fitCreateProblemFromSBML(c("<not sbml").as_ptr()).is_null());
            let p = build();
            assert!(!fitAddParameter(p, c("k1").as_ptr(), std::ptr::null(), 0.0, 1.0, 0.5, true));
            assert!(err().contains("already added"));
            assert!(fitAddObservable(p, c("bad").as_ptr(), c("nope*S1").as_ptr(), c("1").as_ptr(), std::ptr::null(), std::ptr::null()));
            assert_eq!(fitGetNumFreeParameters(p), -1); // compiling fails now
            assert!(err().contains("unknown symbol 'nope'"), "{}", err());
            assert!(fitFreeProblem(p));
            assert_eq!(fitGetNumFreeParameters(std::ptr::null_mut()), -1);
        }
    }
}
