//! Bifurcation analysis of a loaded model: continuation of steady states in one parameter with the
//! bifurcata crate (crates/bifurcata), on the engine's reduced system.
//!
//! The state is the engine's independent states (concentrations); the dependent ones follow from the moiety
//! totals. The residual and its Jacobian are the engine's own, the Jacobian exact. The parameters that can be
//! varied are the global parameters (not those set by rules), the boundary species (concentrations) and the
//! conserved moiety totals `_CSUMk` (amounts, as libroadrunner defines them). The analysis starts from the
//! steady state at the model's current values and leaves the model as it was.

use std::cell::RefCell;

use bifurcata::continuation::ContinuationOptions;
use bifurcata::matrix::Matrix as BMatrix;
use bifurcata::problem::BifurcationProblem;
use bifurcata::run::{EquilibriumRun, RunResult};
use bifurcata::serialise::{run_to_json_string, SerialiseOptions};
use bifurcata::types::BifurcationKind;

use super::{Core, RoadRunner};
use crate::model::{Key, Model, Work};

/// Settings of a run; `None` keeps bifurcata's default.
#[derive(Clone, Debug, Default)]
pub struct BifOptions {
    /// +1 (increasing parameter), -1, or 0 for both directions (default 0).
    pub direction: i32,
    /// Switch onto the other branch at each branch point and follow it both ways.
    pub switch: bool,
    pub max_points: Option<usize>,
    /// Arclength steps; by default the first is max(0.01, range / 1000) and the largest max(0.1, range / 100).
    pub initial_step: Option<f64>,
    pub min_step: Option<f64>,
    pub max_step: Option<f64>,
    /// Detect folds, branch points and Hopf points (default true).
    pub detect: Option<bool>,
    /// Normal-form coefficients at the points found (default true).
    pub normal_forms: Option<bool>,
}

/// One branch: its points, each with the parameter, every state and its stability.
#[derive(Clone, Debug)]
pub struct BifBranch {
    pub id: usize,
    /// The branch it was switched from (its id), and the branch point it starts at (index into
    /// `BifDiagram::bifurcations`).
    pub parent: Option<usize>,
    pub origin: Option<usize>,
    pub parameter: Vec<f64>,
    /// Points x states, row-major (`BifDiagram::state_ids`).
    pub states: Vec<f64>,
    /// Number of eigenvalues with positive real part at each point (0: stable).
    pub unstable: Vec<usize>,
    /// Points x independent states, (re, im), row-major.
    pub eigenvalues: Vec<(f64, f64)>,
    /// Why the branch ended: bifurcata's wire name (parameterBound, maxPoints, ...).
    pub termination: String,
    pub termination_detail: String,
}

/// A located bifurcation.
#[derive(Clone, Debug)]
pub struct BifPoint {
    /// bifurcata's number of the point on its branch.
    pub id: usize,
    pub branch: usize,
    /// "Fold", "BranchPoint", "Hopf" or "NeutralSaddle" (bifurcata's wire names).
    pub kind: String,
    /// "LP", "BP", "H", "NS0".
    pub abbreviation: String,
    pub parameter: f64,
    pub states: Vec<f64>,
    /// Normal-form coefficients: a (fold), l1, l1MatCont and omega (Hopf).
    pub coefficients: Vec<(String, f64)>,
    /// "supercritical", "subcritical", "degenerate" or "unknown".
    pub classification: String,
    pub detail: String,
}

/// The result of `RoadRunner::bifurcation`.
pub struct BifDiagram {
    pub parameter: String,
    /// Every state of the model (floating species, then other variables with rate rules), in the engine's order.
    pub state_ids: Vec<String>,
    pub independent_ids: Vec<String>,
    pub branches: Vec<BifBranch>,
    pub bifurcations: Vec<BifPoint>,
    /// 0 finished, 1 stopped at a bound of the range (normal), 2 continuation failed.
    pub exit_code: i32,
    pub message: String,
    /// Located points the analysis declined (e.g. a zero that was not confirmed), with the reason.
    pub declined: Vec<String>,
    pub switch_failures: Vec<String>,
    json: String,
}

impl BifDiagram {
    /// The run in bifurcata's `bifurcata/1` JSON schema (as websim and the Delphi Bifurcata write it).
    pub fn json(&self) -> &str { &self.json }
}

/// How a parameter of the analysis reaches the engine.
#[derive(Clone, Copy)]
enum Par {
    /// Index into the RoadRunner's value vector, and the factor from the user's value to the engine's.
    Key(usize, f64),
    /// A conserved moiety total.
    Total(usize),
}

struct Cache { w: Work, lam: Vec<f64>, tc: Vec<f64>, row: Vec<f64> }

struct Problem<'a> {
    m: &'a Model,
    kres: &'a [Key],
    base: Vec<f64>,
    pars: Vec<(String, Par)>,
    /// Totals at the start: libroadrunner's (amounts) and the engine's (concentrations), and the map between
    /// them, d tc = minv (d T) (dep x totals, row-major).
    t0: Vec<f64>,
    tc0: Vec<f64>,
    minv: Vec<f64>,
    names: Vec<String>,
    cache: RefCell<Cache>,
}

impl Problem<'_> {
    /// Load the parameters lambda into the cache's work and its totals (once per change of lambda).
    fn prepare(&self, c: &mut Cache, lambda: &[f64]) {
        if c.lam == lambda { return; }
        c.row.copy_from_slice(&self.base);
        c.tc.copy_from_slice(&self.tc0);
        let nt = self.t0.len();
        for ((_, p), &v) in self.pars.iter().zip(lambda) {
            match *p {
                Par::Key(k, f) => c.row[k] = v * f,
                Par::Total(q) => {
                    let dt = v - self.t0[q];
                    if dt != 0.0 { for (d, tc) in c.tc.iter_mut().enumerate() { *tc += self.minv[d * nt + q] * dt; } }
                }
            }
        }
        self.m.load(&mut c.w, self.kres, &c.row);
        c.lam.clear();
        c.lam.extend_from_slice(lambda);
    }

    /// The full engine state at (u, lambda).
    fn full_state(&self, u: &[f64], lambda: &[f64]) -> Vec<f64> {
        let mut c = self.cache.borrow_mut();
        self.prepare(&mut c, lambda);
        let mut s = vec![0.0; self.m.nx];
        self.m.expand_state(u, &c.tc, &mut s);
        s
    }
}

impl BifurcationProblem for Problem<'_> {
    fn state_dim(&self) -> usize { self.m.ni() }
    fn parameter_count(&self) -> usize { self.pars.len() }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        let mut c = self.cache.borrow_mut();
        self.prepare(&mut c, lambda);
        let Cache { w, tc, .. } = &mut *c;
        self.m.reduced_residual(w, u, tc, r);
    }
    fn jacobian(&self, u: &[f64], lambda: &[f64], j: &mut BMatrix) {
        let n = self.m.ni();
        let mut jr = vec![0.0; n * n];
        {
            let mut c = self.cache.borrow_mut();
            self.prepare(&mut c, lambda);
            let Cache { w, tc, .. } = &mut *c;
            self.m.reduced_jacobian(w, u, tc, &mut jr);
        }
        j.resize_zeroed(n, n);
        for a in 0..n { for b in 0..n { j[(a, b)] = jr[a * n + b]; } }
    }
    fn state_name(&self, i: usize) -> String { self.names[i].clone() }
    fn parameter_name(&self, k: usize) -> String { self.pars[k].0.clone() }
}

/// Solve a x = b for a small dense square a (row-major) by Gaussian elimination with partial pivoting;
/// None when singular.
fn inverse(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let m = nalgebra::DMatrix::from_row_slice(n, n, a);
    let inv = m.try_inverse()?;
    let scale = a.iter().fold(0.0f64, |x, v| x.max(v.abs())).max(f64::MIN_POSITIVE);
    if !inv.iter().all(|v| v.is_finite()) || inv.iter().fold(0.0f64, |x, v| x.max(v.abs())) * scale > 1e12 { return None; }
    Some((0..n * n).map(|t| inv[(t / n, t % n)]).collect())
}

/// The conserved totals that can be varied: k of `_CSUMk` and the species of the total with their coefficients,
/// for each total with a state of the engine among its species. (A species no reaction changes is a total of its
/// own in libroadrunner and no state of the engine: such a total is left out.)
fn totals(c: &Core) -> Vec<(usize, Vec<(String, f64)>)> {
    let (ls, ni) = (c.ls(), c.ls().ni);
    c.csum_dep().iter().enumerate().filter_map(|(q, &d)| {
        let mut terms = vec![(c.ls_rows[ls.order[ni + d]].clone(), 1.0)];
        terms.extend((0..ni).map(|b| (c.ls_rows[ls.order[b]].clone(), -ls.l0[d * ni + b])).filter(|t| t.1 != 0.0));
        terms.iter().any(|t| c.m.state_ids.contains(&t.0)).then_some((q, terms))
    }).collect()
}

impl RoadRunner {
    /// Names of the parameters a bifurcation analysis can vary: global parameters (not set by rules), boundary
    /// species and conserved moiety totals (`_CSUM0`, ... when the model has conservation laws).
    pub fn bifurcation_parameter_ids(&self) -> Result<Vec<String>, String> {
        let c = self.core()?;
        let mut v: Vec<String> = c.info.ids[2].iter().chain(&c.info.ids[1])
            .filter(|k| c.kpos.contains_key(*k) && !c.m.state_ids.contains(k) && !c.info.rule_vars.contains(k)
                        && !c.info.changing.contains(*k) && !c.info.conversion_factors.contains(k))
            .cloned().collect();
        let t = totals(c);
        if t.len() == c.m.dep.len() { v.extend(t.iter().map(|(q, _)| format!("_CSUM{q}"))); }
        Ok(v)
    }

    /// Continue the steady states of the model in `parameter` over [lo, hi], from the steady state at the
    /// current values (the parameter's current value must lie in the range), locating and classifying folds,
    /// branch points and Hopf points. The model's values are left unchanged.
    pub fn bifurcation(&mut self, parameter: &str, lo: f64, hi: f64, o: &BifOptions) -> Result<BifDiagram, String> {
        if !(lo < hi) { return Err(format!("bifurcation: the range needs lower < upper (got {lo}, {hi})")); }
        // the continuation does not return on an infinite range or a NaN step, and walks nowhere on a step <= 0
        if !(lo.is_finite() && hi.is_finite()) { return Err(format!("bifurcation: the range needs finite bounds (got {lo}, {hi})")); }
        for (what, v) in [("first step", o.initial_step), ("smallest step", o.min_step), ("largest step", o.max_step)] {
            if v.is_some_and(|v| !(v > 0.0 && v.is_finite())) {
                return Err(format!("bifurcation: the {what} needs a positive finite number (got {})", v.unwrap()));
            }
        }
        if o.max_points == Some(0) { return Err("bifurcation: the point limit needs to be at least 1".into()); }
        let c = self.core_mut()?;
        let m = &c.m;
        if m.has_events() { return Err("bifurcation analysis: the model has events (steady states are continued without them)".into()); }
        if m.has_delays() { return Err("bifurcation analysis: the model has delays".into()); }
        if m.has_algebraic() { return Err("bifurcation analysis: the model has algebraic rules".into()); }
        // c.nss: time anywhere in the model (a piecewise in time has no time derivative, so time_dependent misses it)
        if m.time_dependent() || c.nss { return Err("bifurcation analysis: the model's rates depend on time".into()); }
        if m.ni() == 0 { return Err("bifurcation analysis: the model has no independent states".into()); }
        let fids = c.fids().to_vec();
        for s in m.state_ids.iter().filter(|s| c.info.comp_of.contains_key(*s)) {
            if c.info.changing.contains(c.comp_of(s)) {
                return Err(format!("bifurcation analysis: the compartment of '{s}' changes (not supported)"));
            }
        }
        let nx = m.nx;
        // per engine state: (amount per engine unit, value reported per engine unit)
        let mut amt = vec![1.0; nx];
        for (j, id) in c.m.state_ids.clone().iter().enumerate() {
            if fids.contains(id) { amt[j] = c.species_raw(id)?.1; }
        }

        // parameters: the global parameters and boundary species that are plain values, then the totals
        let mut pars: Vec<(String, Par)> = vec![];
        let ids: Vec<String> = c.info.ids[2].iter().chain(&c.info.ids[1]).cloned().collect();
        for k in ids {
            let Some(&q) = c.kpos.get(&k) else { continue };
            if c.m.state_ids.contains(&k) || c.info.rule_vars.contains(&k) || c.info.changing.contains(&k) { continue; }
            if c.info.conversion_factors.contains(&k) { continue; } // compiled into the model: its value is not read
            // a boundary species held as an amount is given as a concentration
            let f = if c.info.amount_params.contains(&k) && c.info.comp_of.contains_key(&k) { c.species_raw(&k)?.1 } else { 1.0 };
            pars.push((k, Par::Key(q, f)));
        }

        // the start: the steady state at the current values
        let m = &c.m;
        let mut w = m.work();
        m.load(&mut w, &c.kres, &c.x);
        if !m.steady_state(&mut w) {
            return Err("bifurcation analysis: no steady state found at the current values (set values nearer one)".into());
        }
        let s0 = w.s.clone();
        let mut tc0 = vec![0.0; m.dep.len()];
        m.totals_of(&s0, &mut tc0);

        // libroadrunner's totals T = G a (amounts of libstruct's species) at the start, and d tc / d T
        let live = totals(c);
        let nt = live.len();
        let mut g = vec![0.0; nt * nx]; // d T / d s over the engine states
        let mut t0 = vec![0.0; nt];
        let mut ok = true;
        for (q, (_, terms)) in live.iter().enumerate() {
            for (id, coef) in terms.clone() {
                match c.m.state_ids.iter().position(|x| *x == id) {
                    Some(j) => { g[q * nx + j] += coef * amt[j]; t0[q] += coef * amt[j] * s0[j]; }
                    None => t0[q] += coef * c.species(&id, false)?, // a constant species
                }
            }
        }
        let m = &c.m;
        let nd = m.dep.len();
        let mut minv = vec![];
        if nt > 0 {
            ok &= nt == nd;
            if ok {
                let mmat: Vec<f64> = (0..nt * nd).map(|t| g[(t / nd) * nx + m.dep[t % nd]]).collect();
                match inverse(&mmat, nd) { Some(v) => minv = v, None => ok = false }
            }
            if ok {
                pars.extend(live.iter().enumerate().map(|(q, (k, _))| (format!("_CSUM{k}"), Par::Total(q))));
            }
        }
        let active = match pars.iter().position(|p| p.0 == parameter) {
            Some(a) => a,
            None if parameter.starts_with("_CSUM") && !ok =>
                return Err(format!("bifurcation analysis: conserved totals cannot be varied in this model ('{parameter}')")),
            None => return Err(format!("bifurcation analysis: '{parameter}' is not a parameter that can be varied; choose one of: {}",
                                       pars.iter().map(|p| p.0.as_str()).collect::<Vec<_>>().join(", "))),
        };
        let lambda0: Vec<f64> = pars.iter().map(|(_, p)| match *p { Par::Key(k, f) => c.x[k] / f, Par::Total(q) => t0[q] }).collect();
        let v0 = lambda0[active];
        if v0 < lo || v0 > hi {
            return Err(format!("bifurcation analysis: the current value of '{parameter}' ({v0}) is outside the range [{lo}, {hi}]; \
                                the analysis starts from it"));
        }
        let u0: Vec<f64> = m.indep.iter().map(|&i| s0[i]).collect();
        let names: Vec<String> = m.indep.iter().map(|&i| m.state_ids[i].clone()).collect();
        let prob = Problem {
            m, kres: &c.kres, base: c.x.clone(), pars, t0, tc0: tc0.clone(), minv, names: names.clone(),
            cache: RefCell::new(Cache { w: m.work(), lam: vec![f64::NAN], tc: tc0, row: c.x.clone() }),
        };

        // steps scale with the range unless given (bifurcata's defaults, 0.01 and 0.1, suit a range of about 10)
        let width = hi - lo;
        let mut opts = ContinuationOptions { parameter_min: lo, parameter_max: hi, ..Default::default() };
        opts.max_step = opts.max_step.max(width / 100.0);
        opts.initial_step = opts.initial_step.max(width / 1000.0);
        if let Some(v) = o.max_points { opts.max_points = v; }
        if let Some(v) = o.initial_step { opts.initial_step = v; }
        if let Some(v) = o.min_step { opts.min_step = v; }
        if let Some(v) = o.max_step { opts.max_step = v; }
        if let Some(v) = o.detect { opts.detect_bifurcations = v; }
        if let Some(v) = o.normal_forms { opts.compute_normal_forms = v; }
        let run = EquilibriumRun {
            problem: &prob, model_name: "model".into(), model_source: String::new(), lambda0, active, u0,
            direction: o.direction.signum(), options: opts.clone(),
        };
        let r: RunResult = (if o.switch { run.run_switching() } else { run.run() }).map_err(|e| format!("bifurcation analysis: {e}"))?;
        let json = run_to_json_string(&r.branches, &r.meta, &opts, &SerialiseOptions::default());

        let out_f: Vec<f64> = vec![1.0; nx]; // engine states are concentrations (or values of rate-rule variables)
        let full = |u: &[f64], lam: &[f64]| -> Vec<f64> { prob.full_state(u, lam).iter().zip(&out_f).map(|(v, f)| v * f).collect() };
        let mut branches = vec![];
        let mut bifurcations = vec![];
        for b in &r.branches {
            let mut br = BifBranch { id: b.id, parent: b.parent_id, origin: b.origin_bifurcation_id, parameter: vec![], states: vec![],
                                     unstable: vec![], eigenvalues: vec![], termination: b.termination.as_str().to_string(),
                                     termination_detail: b.termination_detail.clone() };
            for p in &b.points {
                br.parameter.push(p.lambda[active]);
                br.states.extend(full(&p.u, &p.lambda));
                br.unstable.push(p.unstable_dim);
                br.eigenvalues.extend(p.eigenvalues.iter().map(|e| (e.re, e.im)));
            }
            for x in &b.bifurcations {
                if x.kind == BifurcationKind::None { continue; }
                bifurcations.push(BifPoint {
                    id: x.id, branch: b.id, kind: x.kind.as_str().into(), abbreviation: x.kind.abbreviation().into(),
                    parameter: x.point.lambda[active], states: full(&x.point.u, &x.point.lambda),
                    coefficients: x.normal_form.iter().map(|(k, v)| (k.to_string(), v)).collect(),
                    classification: x.classification.as_str().into(),
                    detail: x.detail.clone(),
                });
            }
            branches.push(br);
        }
        // bifurcata numbers bifurcations per branch: the origin becomes an index into `bifurcations`
        for br in &mut branches {
            if let (Some(p), Some(o)) = (br.parent, br.origin) {
                br.origin = bifurcations.iter().position(|x| x.branch == p && x.id == o);
            }
        }
        // bifurcata's console wording names its own options
        let mut message = r.meta.message.replace(" - raise maxPoints or --max-points", "; raise the point limit (max_points in Python, \"maxPoints\" in C)");
        // a step is measured in the parameter and the states together: where the states are larger than all the
        // steps of a branch, the point limit is reached near the start and more points are not the remedy
        let big = branches.iter().filter(|b| b.termination == "maxPoints").flat_map(|b| &b.states).fold(0.0f64, |a, v| a.max(v.abs()));
        if big > opts.max_points as f64 * opts.max_step {
            message += &format!(", or rather the steps: the states reach {big:.0} and the largest step is {} (max_step and step in Python, \
                                 \"maxStep\" and \"initialStep\" in C; about a hundredth and a thousandth of the states' size)", opts.max_step);
        }
        Ok(BifDiagram {
            parameter: parameter.to_string(), state_ids: m.state_ids.clone(), independent_ids: names, branches, bifurcations,
            exit_code: r.meta.exit_code,
            message,
            declined: r.declined.iter().map(|d| format!("{} at {} = {}: {}", d.kind.abbreviation(), parameter, d.parameter, d.detail)).collect(),
            switch_failures: r.switch_failures.clone(), json,
        })
    }
}
