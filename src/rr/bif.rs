//! Bifurcation analysis of a loaded model with the bifurcata crate (crates/bifurcata), on the engine's reduced
//! system: steady states in one parameter (`bifurcation`), fold and Hopf curves in two (`bifurcation_curve`),
//! periodic orbits (`bifurcation_cycles`), bifurcations of periodic orbits in two parameters
//! (`bifurcation_cycle_curve`) and the automatic diagram (`bifurcation_diagram`).
//!
//! The state is the engine's independent states (concentrations); the dependent ones follow from the moiety
//! totals. The residual and its Jacobian are the engine's own, the Jacobian exact. The parameters that can be
//! varied are the global parameters (not those set by rules), the boundary species (concentrations) and the
//! conserved moiety totals `_CSUMk` (amounts, as libroadrunner defines them). Every analysis starts from the
//! model's current values (its steady state there, or for periodic orbits from a simulation, its current state)
//! and leaves the model as it was.

use std::cell::RefCell;

use bifurcata::continuation::ContinuationOptions;
use bifurcata::cycle_codim2::CycleCurveKind;
use bifurcata::diagram::DiagramOptions;
use bifurcata::matrix::Matrix as BMatrix;
use bifurcata::problem::BifurcationProblem;
use bifurcata::run::{CurveKind, CurveRun, CycleCurveRun, CycleRun, CycleSeed, DiagramRun, EquilibriumRun, RunResult};
use bifurcata::serialise::{run_to_json_string, SerialiseOptions};
use bifurcata::types::{BifurcationKind, SolveStatus};

use super::{Core, RoadRunner};
use crate::model::{Key, Model, Work};

/// Settings of a run; `None` keeps the default.
#[derive(Clone, Debug, Default)]
pub struct BifOptions {
    /// +1 (increasing parameter), -1, or 0 for both directions (default 0).
    pub direction: i32,
    /// Steady states: switch onto the other branch at each branch point and follow it both ways. Fold and Hopf
    /// curves: start the curve of the other kind at each zero-Hopf and Bogdanov-Takens point.
    pub switch: bool,
    /// Points per branch at most (default 1000; periodic orbits 200).
    pub max_points: Option<usize>,
    /// Arclength steps; by default the first is max(0.01, range / 1000) and the largest max(0.1, range / 100).
    pub initial_step: Option<f64>,
    pub min_step: Option<f64>,
    pub max_step: Option<f64>,
    /// Detect bifurcations (default true).
    pub detect: Option<bool>,
    /// Normal-form coefficients at the points found (default true).
    pub normal_forms: Option<bool>,
}

/// How periodic orbits are computed and started.
#[derive(Clone, Debug)]
pub struct CycleSettings {
    /// false: grow the orbits out of the first Hopf point on the steady-state branch through the current
    /// steady state. true: simulate from the model's current state onto an attracting orbit (for an orbit with no
    /// Hopf point to grow from, or a degenerate Hopf point).
    pub from_simulation: bool,
    /// The collocation mesh: intervals, and collocation points per interval (default 20 and 4).
    pub intervals: usize,
    pub coll_points: usize,
    /// From a simulation: the time simulated before the orbit is sought, the time searched for one period, and
    /// the fixed integration step (default 400, 60 and 0.001).
    pub settle: f64,
    pub search: f64,
    pub step: f64,
}

impl Default for CycleSettings {
    fn default() -> Self { CycleSettings { from_simulation: false, intervals: 20, coll_points: 4, settle: 400.0, search: 60.0, step: 1e-3 } }
}

/// Budgets of an automatic diagram (`bifurcation_diagram`).
#[derive(Clone, Debug)]
pub struct DiagramSettings {
    /// Levels of branches below the first ones (each switch at a branch point, or the orbits from a Hopf point,
    /// is one level). Default 3.
    pub max_depth: usize,
    /// Steady-state branches at most (default 32), and their points over the whole diagram (default 20000).
    pub max_branches: Option<usize>,
    pub max_total_points: Option<usize>,
    /// Also follow the periodic orbits from every Hopf point (default false), at most this many such branches
    /// (default 4), this many points over all of them (default 4000) and on each (default 200).
    pub cycles: bool,
    pub max_cycle_branches: Option<usize>,
    pub max_cycle_points: Option<usize>,
    pub cycle_points_per_branch: usize,
    /// The collocation mesh of the orbits.
    pub cycle: CycleSettings,
    /// Seconds; the diagram stops when it is reached, keeping what it has (default: none).
    pub time_limit: Option<f64>,
}

impl Default for DiagramSettings {
    fn default() -> Self {
        let d = DiagramOptions::default();
        DiagramSettings { max_depth: d.max_depth, max_branches: d.max_branches, max_total_points: d.max_total_points, cycles: false,
                          max_cycle_branches: d.max_cycle_branches, max_cycle_points: d.max_cycle_points,
                          cycle_points_per_branch: d.cycle_max_points_per_branch, cycle: CycleSettings::default(), time_limit: None }
    }
}

/// One branch: a curve of steady states, or of periodic orbits.
#[derive(Clone, Debug)]
pub struct BifBranch {
    pub id: usize,
    /// "equilibrium" or "cycle".
    pub kind: String,
    /// The branch it was switched from (its id), and the bifurcation it starts at (index into
    /// `BifDiagram::bifurcations`).
    pub parent: Option<usize>,
    pub origin: Option<usize>,
    /// The first parameter at each point, and the second for a two-parameter curve (empty otherwise).
    pub parameter: Vec<f64>,
    pub parameter2: Vec<f64>,
    /// Points x states, row-major (`BifDiagram::state_ids`). On a periodic orbit: the state at one phase.
    pub states: Vec<f64>,
    /// Number of eigenvalues with positive real part at each point (0: stable); -1 where not computed (orbits).
    pub unstable: Vec<i32>,
    /// Points x independent states, (re, im), row-major; empty when not computed at every point (orbits).
    pub eigenvalues: Vec<(f64, f64)>,
    /// Periodic orbits: the period at each point, and each independent state's minimum and maximum over the
    /// orbit (points x independent states, row-major). Empty for steady states.
    pub period: Vec<f64>,
    pub state_min: Vec<f64>,
    pub state_max: Vec<f64>,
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
    /// bifurcata's wire name: "Fold", "BranchPoint", "Hopf", "NeutralSaddle"; on fold and Hopf curves "Cusp",
    /// "BogdanovTakens", "ZeroHopf", "Bautin", "HopfHopf"; on periodic orbits "FoldCycle", "PeriodDoubling",
    /// "NeimarkSacker", "BranchPointCycle"; on their curves "CuspCycle", "GeneralisedFlip", "Resonance11" to
    /// "Resonance14", "FoldFlip", "FoldNeimarkSacker", "FlipNeimarkSacker", "DoubleNeimarkSacker", "Chenciner".
    pub kind: String,
    /// "LP", "BP", "H", "NS0", "CP", "BT", "ZH", "GH", "HH", "LPC", "PD", "NS", "BPC", ...
    pub abbreviation: String,
    /// The first parameter, and the second on a two-parameter curve.
    pub parameter: f64,
    pub parameter2: Option<f64>,
    /// On a periodic orbit: its period.
    pub period: Option<f64>,
    pub states: Vec<f64>,
    /// Normal-form coefficients, by name (a fold's a; a Hopf point's l1, l1MatCont, omega; c, a, b, ... at
    /// codimension-2 points; b, c, d on orbits).
    pub coefficients: Vec<(String, f64)>,
    /// "supercritical", "subcritical", "degenerate" or "unknown".
    pub classification: String,
    pub detail: String,
}

/// The result of a bifurcation analysis.
pub struct BifDiagram {
    /// The first parameter (`parameters[0]`).
    pub parameter: String,
    /// The parameters varied: one, or two for a curve in two parameters.
    pub parameters: Vec<String>,
    /// Every state of the model (floating species, then other variables with rate rules), in the engine's order.
    pub state_ids: Vec<String>,
    /// The states the analysis solves for; also the columns of `state_min` and `state_max`.
    pub independent_ids: Vec<String>,
    pub branches: Vec<BifBranch>,
    pub bifurcations: Vec<BifPoint>,
    /// 0 finished, 1 stopped at a bound of the range or a budget (normal), 2 continuation failed.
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

/// The inverse of a small dense square a (row-major); None when singular or nearly so.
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

/// Where an analysis starts.
#[derive(Clone, Copy, PartialEq)]
enum Start {
    /// The steady state at the current values.
    Steady,
    /// The model's current state (a simulation starts there).
    Current,
}

/// A model ready for analysis: the problem, every parameter's value and the starting state.
struct Ctx<'a> {
    prob: Problem<'a>,
    lambda0: Vec<f64>,
    u0: Vec<f64>,
    /// Whether conserved totals can be varied in this model.
    totals_ok: bool,
}

fn err(e: SolveStatus) -> String { format!("bifurcation analysis: {}", e.detail) }

impl Ctx<'_> {
    /// The index of a parameter by name, its current value checked against [lo, hi] when `range` is given.
    fn index(&self, name: &str, range: Option<(f64, f64)>) -> Result<usize, String> {
        let k = match self.prob.pars.iter().position(|p| p.0 == name) {
            Some(k) => k,
            None if name.starts_with("_CSUM") && !self.totals_ok =>
                return Err(format!("bifurcation analysis: conserved totals cannot be varied in this model ('{name}')")),
            None => return Err(format!("bifurcation analysis: '{name}' is not a parameter that can be varied; choose one of: {}",
                                       self.prob.pars.iter().map(|p| p.0.as_str()).collect::<Vec<_>>().join(", "))),
        };
        if let Some((lo, hi)) = range {
            let v = self.lambda0[k];
            if v < lo || v > hi {
                return Err(format!("bifurcation analysis: the current value of '{name}' ({v}) is outside the range [{lo}, {hi}]; \
                                    the analysis starts from it"));
            }
        }
        Ok(k)
    }

    /// The result of bifurcata's run as a `BifDiagram`.
    fn diagram(&self, r: RunResult, opts: &ContinuationOptions) -> BifDiagram {
        let json = run_to_json_string(&r.branches, &r.meta, opts, &SerialiseOptions::default());
        let act = r.meta.active_parameter_indices.clone();
        let (a, b2) = (act[0], act.get(1).copied());
        let ni = self.prob.m.ni();
        let full = |u: &[f64], lam: &[f64]| self.prob.full_state(u, lam);
        let mut branches = vec![];
        let mut bifurcations = vec![];
        for b in &r.branches {
            let cycle = b.points.iter().any(|p| !p.u_min.is_empty());
            let eig = !cycle && b.points.iter().all(|p| p.eigenvalues.len() == ni);
            let mut br = BifBranch {
                id: b.id, kind: if cycle { "cycle" } else { "equilibrium" }.into(), parent: b.parent_id, origin: b.origin_bifurcation_id,
                parameter: vec![], parameter2: vec![], states: vec![], unstable: vec![], eigenvalues: vec![], period: vec![],
                state_min: vec![], state_max: vec![], termination: b.termination.as_str().to_string(), termination_detail: b.termination_detail.clone(),
            };
            for p in &b.points {
                br.parameter.push(p.lambda[a]);
                if let Some(k) = b2 { br.parameter2.push(p.lambda[k]); }
                br.states.extend(full(&p.u, &p.lambda));
                // an orbit's stability is its Floquet multipliers, not the spectrum at one of its points
                br.unstable.push(if cycle { -1 } else { p.unstable_dim as i32 });
                if eig { br.eigenvalues.extend(p.eigenvalues.iter().map(|e| (e.re, e.im))); }
                if cycle {
                    br.period.push(p.period);
                    let ext = |v: &[f64]| if v.len() == ni { v.to_vec() } else { vec![f64::NAN; ni] };
                    br.state_min.extend(ext(&p.u_min));
                    br.state_max.extend(ext(&p.u_max));
                }
            }
            for x in &b.bifurcations {
                if x.kind == BifurcationKind::None { continue; }
                let p = &x.point;
                bifurcations.push(BifPoint {
                    id: x.id, branch: b.id, kind: x.kind.as_str().into(), abbreviation: x.kind.abbreviation().into(),
                    parameter: p.lambda[a], parameter2: b2.map(|k| p.lambda[k]), period: (p.period > 0.0).then_some(p.period),
                    states: full(&p.u, &p.lambda), coefficients: x.normal_form.iter().map(|(k, v)| (k.to_string(), v)).collect(),
                    classification: x.classification.as_str().into(), detail: x.detail.clone(),
                });
            }
            branches.push(br);
        }
        // bifurcata numbers bifurcations per branch (switched branches): the origin becomes an index
        for br in &mut branches {
            if let (Some(p), Some(o)) = (br.parent, br.origin) {
                br.origin = bifurcations.iter().position(|x| x.branch == p && x.id == o);
            }
        }
        let names: Vec<String> = act.iter().map(|&k| self.prob.pars[k].0.clone()).collect();
        // bifurcata's console wording names its own options
        let mut message = r.meta.message.replace(" - raise maxPoints or --max-points", "; raise the point limit (max_points in Python, \"maxPoints\" in C)");
        // a step is measured in the parameters and the states together: where the states are larger than all the
        // steps of a branch, the point limit is reached near the start and more points are not the remedy
        let big = branches.iter().filter(|b| b.termination == "maxPoints").flat_map(|b| &b.states).fold(0.0f64, |a, v| a.max(v.abs()));
        if big > opts.max_points as f64 * opts.max_step {
            message += &format!(", or rather the steps: the states reach {big:.0} and the largest step is {} (max_step and step in Python, \
                                 \"maxStep\" and \"initialStep\" in C; about a hundredth and a thousandth of the states' size)", opts.max_step);
        }
        BifDiagram {
            parameter: names[0].clone(), parameters: names, state_ids: self.prob.m.state_ids.clone(), independent_ids: self.prob.names.clone(),
            branches, bifurcations, exit_code: r.meta.exit_code,
            message,
            declined: r.declined.iter().map(|d| format!("{} at {} = {}: {}", d.kind.abbreviation(), self.prob.pars[a].0, d.parameter, d.detail)).collect(),
            switch_failures: r.switch_failures.clone(), json,
        }
    }
}

/// Continuation settings for the range [lo, hi] of the first parameter. Steps scale with the range unless given
/// (bifurcata's defaults, 0.01 and 0.1, suit a range of about 10).
fn options(lo: f64, hi: f64, o: &BifOptions) -> Result<ContinuationOptions, String> {
    if !(lo < hi) { return Err(format!("bifurcation analysis: the range needs lower < upper (got {lo}, {hi})")); }
    // the continuation does not return on an infinite range or a NaN step, and walks nowhere on a step <= 0
    if !(lo.is_finite() && hi.is_finite()) { return Err(format!("bifurcation analysis: the range needs finite bounds (got {lo}, {hi})")); }
    for (what, v) in [("first step", o.initial_step), ("smallest step", o.min_step), ("largest step", o.max_step)] {
        if v.is_some_and(|v| !(v > 0.0 && v.is_finite())) {
            return Err(format!("bifurcation analysis: the {what} needs a positive finite number (got {})", v.unwrap()));
        }
    }
    if o.max_points == Some(0) { return Err("bifurcation analysis: the point limit needs to be at least 1".into()); }
    let width = hi - lo;
    let mut c = ContinuationOptions { parameter_min: lo, parameter_max: hi, ..Default::default() };
    c.max_step = c.max_step.max(width / 100.0);
    c.initial_step = c.initial_step.max(width / 1000.0);
    if let Some(v) = o.max_points { c.max_points = v; }
    if let Some(v) = o.initial_step { c.initial_step = v; }
    if let Some(v) = o.min_step { c.min_step = v; }
    if let Some(v) = o.max_step { c.max_step = v; }
    if let Some(v) = o.detect { c.detect_bifurcations = v; }
    if let Some(v) = o.normal_forms { c.compute_normal_forms = v; }
    Ok(c)
}

fn cycle_seed(c: &CycleSettings) -> CycleSeed {
    if c.from_simulation { CycleSeed::Trajectory { at: None, start: None, settle: c.settle, search: c.search, step: c.step } } else { CycleSeed::Hopf }
}

fn check_mesh(c: &CycleSettings) -> Result<(), String> {
    if c.intervals < 2 || c.coll_points < 1 || c.coll_points > 7 {
        return Err(format!("bifurcation analysis: the mesh needs at least 2 intervals and 1 to 7 collocation points (got {} and {})",
                           c.intervals, c.coll_points));
    }
    if c.from_simulation && !(c.step > 0.0 && c.settle >= 0.0 && c.search > 0.0) {
        return Err("bifurcation analysis: a simulation start needs step > 0, settle >= 0 and search > 0".into());
    }
    Ok(())
}

const CYCLE_MAX_POINTS: usize = 200;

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

    /// The model as a bifurcation problem, started at `start`, handed to `f`. The model's values are unchanged.
    fn with_problem<T>(&mut self, start: Start, f: impl FnOnce(&Ctx) -> Result<T, String>) -> Result<T, String> {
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
        // per engine state: its amount per engine unit (species are concentrations)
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

        // the start: the steady state at the current values, or the current state
        let m = &c.m;
        let mut w = m.work();
        m.load(&mut w, &c.kres, &c.x);
        if start == Start::Steady && !m.steady_state(&mut w) {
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
        let mut totals_ok = nt > 0 && nt == nd;
        if totals_ok {
            let mmat: Vec<f64> = (0..nt * nd).map(|t| g[(t / nd) * nx + m.dep[t % nd]]).collect();
            match inverse(&mmat, nd) { Some(v) => minv = v, None => totals_ok = false }
        }
        if totals_ok { pars.extend(live.iter().enumerate().map(|(q, (k, _))| (format!("_CSUM{k}"), Par::Total(q)))); }
        let lambda0: Vec<f64> = pars.iter().map(|(_, p)| match *p { Par::Key(k, f) => c.x[k] / f, Par::Total(q) => t0[q] }).collect();
        let u0: Vec<f64> = m.indep.iter().map(|&i| s0[i]).collect();
        let names: Vec<String> = m.indep.iter().map(|&i| m.state_ids[i].clone()).collect();
        let prob = Problem {
            m, kres: &c.kres, base: c.x.clone(), pars, t0, tc0: tc0.clone(), minv, names,
            cache: RefCell::new(Cache { w: m.work(), lam: vec![f64::NAN], tc: tc0, row: c.x.clone() }),
        };
        f(&Ctx { prob, lambda0, u0, totals_ok })
    }

    /// Continue the steady states of the model in `parameter` over [lo, hi], from the steady state at the
    /// current values (the parameter's current value must lie in the range), locating and classifying folds,
    /// branch points and Hopf points. The model's values are left unchanged.
    pub fn bifurcation(&mut self, parameter: &str, lo: f64, hi: f64, o: &BifOptions) -> Result<BifDiagram, String> {
        let opts = options(lo, hi, o)?;
        self.with_problem(Start::Steady, |x| {
            let active = x.index(parameter, Some((lo, hi)))?;
            let run = EquilibriumRun {
                problem: &x.prob, model_name: "model".into(), model_source: String::new(), lambda0: x.lambda0.clone(), active,
                u0: x.u0.clone(), direction: o.direction.signum(), options: opts.clone(),
            };
            let r = (if o.switch { run.run_switching() } else { run.run() }).map_err(err)?;
            Ok(x.diagram(r, &opts))
        })
    }

    /// A curve of folds (`kind` "fold") or Hopf points ("hopf") in two parameters: the first fold or Hopf point
    /// on the steady-state branch in `parameter` over [lo, hi] (from the current steady state), followed with
    /// `second` free. The range bounds the first parameter only. Codimension-2 points on the curve are located and
    /// classified: cusp, Bogdanov-Takens, zero-Hopf, Bautin (generalised Hopf), double Hopf. With `o.switch` the
    /// curve of the other kind is followed from each zero-Hopf and Bogdanov-Takens point.
    pub fn bifurcation_curve(&mut self, parameter: &str, second: &str, lo: f64, hi: f64, kind: &str, o: &BifOptions)
                             -> Result<BifDiagram, String> {
        let kind = match kind.to_ascii_lowercase().as_str() {
            "fold" | "lp" => CurveKind::Fold,
            "hopf" | "h" => CurveKind::Hopf,
            _ => return Err(format!("bifurcation analysis: a curve of 'fold' or 'hopf' points (got '{kind}')")),
        };
        let opts = options(lo, hi, o)?;
        self.with_problem(Start::Steady, |x| {
            let active = x.index(parameter, Some((lo, hi)))?;
            let second = x.index(second, None)?;
            if active == second { return Err("bifurcation analysis: the two parameters must differ".into()); }
            let run = CurveRun {
                problem: &x.prob, model_name: "model".into(), model_source: String::new(), lambda0: x.lambda0.clone(), active, second,
                u0: x.u0.clone(), direction: o.direction.signum(), kind, switch: o.switch, options: opts.clone(),
            };
            Ok(x.diagram(run.run().map_err(err)?, &opts))
        })
    }

    fn cycle_run<'a>(x: &'a Ctx<'a>, active: usize, o: &BifOptions, c: &CycleSettings, opts: &ContinuationOptions) -> CycleRun<'a> {
        let mut search = opts.clone();
        search.max_points = ContinuationOptions::default().max_points; // the Hopf search; the point limit is the orbits'
        CycleRun {
            problem: &x.prob, model_name: "model".into(), model_source: String::new(), lambda0: x.lambda0.clone(), active,
            u0: x.u0.clone(), direction: o.direction.signum(), seed: cycle_seed(c), intervals: c.intervals, coll_points: c.coll_points,
            options: search, cycle_max_points: Some(o.max_points.unwrap_or(CYCLE_MAX_POINTS)),
        }
    }

    /// The branch of periodic orbits in `parameter` over [lo, hi]: grown out of the first Hopf point on the
    /// steady-state branch through the current steady state, or (`c.from_simulation`) found by simulating from the
    /// model's current state onto an attracting orbit at the parameter's current value. Each point has its period
    /// and each state's range over the orbit; folds of cycles, period doublings, Neimark-Sacker points and branch
    /// points of cycles are located (from the Floquet multipliers) and classified.
    pub fn bifurcation_cycles(&mut self, parameter: &str, lo: f64, hi: f64, o: &BifOptions, c: &CycleSettings) -> Result<BifDiagram, String> {
        check_mesh(c)?;
        let opts = options(lo, hi, o)?;
        let start = if c.from_simulation { Start::Current } else { Start::Steady };
        self.with_problem(start, |x| {
            let active = x.index(parameter, Some((lo, hi)))?;
            let run = Self::cycle_run(x, active, o, c, &opts);
            let mut used = opts.clone();
            used.max_points = run.cycle_max_points.unwrap_or(opts.max_points);
            Ok(x.diagram(run.run().map_err(err)?, &used))
        })
    }

    /// A curve of folds of cycles (`kind` "lpc"), period doublings ("pd") or Neimark-Sacker points ("ns") in two
    /// parameters: the branch of periodic orbits in `parameter` (as `bifurcation_cycles`), its first point of that
    /// kind, followed with `second` free. The range bounds the first parameter, for the orbits and the curve.
    /// Codimension-2 points of cycles on the curve are located.
    pub fn bifurcation_cycle_curve(&mut self, parameter: &str, second: &str, lo: f64, hi: f64, kind: &str, o: &BifOptions,
                                   c: &CycleSettings) -> Result<BifDiagram, String> {
        let kind = match kind.to_ascii_lowercase().as_str() {
            "lpc" | "foldcycle" | "fold" => CycleCurveKind::FoldCycle,
            "pd" | "perioddoubling" => CycleCurveKind::PeriodDoubling,
            "ns" | "neimarksacker" => CycleCurveKind::NeimarkSacker,
            _ => return Err(format!("bifurcation analysis: a curve of 'lpc', 'pd' or 'ns' points (got '{kind}')")),
        };
        check_mesh(c)?;
        let opts = options(lo, hi, o)?;
        let start = if c.from_simulation { Start::Current } else { Start::Steady };
        self.with_problem(start, |x| {
            let active = x.index(parameter, Some((lo, hi)))?;
            let second = x.index(second, None)?;
            if active == second { return Err("bifurcation analysis: the two parameters must differ".into()); }
            let mut cycles = Self::cycle_run(x, active, &BifOptions { max_points: None, ..o.clone() }, c, &opts);
            cycles.direction = 0;
            let run = CycleCurveRun { cycles, second, kind, direction: o.direction.signum(), options: opts.clone() };
            Ok(x.diagram(run.run().map_err(err)?, &opts))
        })
    }

    /// The automatic bifurcation diagram in `parameter` over [lo, hi]: the steady states through the current
    /// steady state both ways, every branch point switched at (to `d.max_depth` levels), and with `d.cycles` the
    /// periodic orbits from every Hopf point, within the budgets of `d`. Branches already traced are not traced
    /// again. Stopping at a budget or the time limit is a normal end (exit code 1), keeping what was found.
    pub fn bifurcation_diagram(&mut self, parameter: &str, lo: f64, hi: f64, o: &BifOptions, d: &DiagramSettings) -> Result<BifDiagram, String> {
        check_mesh(&d.cycle)?;
        let opts = options(lo, hi, o)?;
        self.with_problem(Start::Steady, |x| {
            let active = x.index(parameter, Some((lo, hi)))?;
            let diagram = DiagramOptions {
                max_depth: d.max_depth, max_branches: d.max_branches, max_total_points: d.max_total_points, follow_cycles: d.cycles,
                max_cycle_branches: d.max_cycle_branches, max_cycle_points: d.max_cycle_points,
                cycle_max_points_per_branch: d.cycle_points_per_branch, cycle_intervals: d.cycle.intervals,
                cycle_coll_points: d.cycle.coll_points, ..DiagramOptions::default()
            };
            let run = DiagramRun {
                problem: &x.prob, model_name: "model".into(), model_source: String::new(), lambda0: x.lambda0.clone(), active,
                u0: x.u0.clone(), options: opts.clone(), diagram,
            };
            let t0 = std::time::Instant::now();
            let limit = d.time_limit;
            let r = run.run_until(|_| limit.is_some_and(|s| t0.elapsed().as_secs_f64() > s)).map_err(err)?;
            Ok(x.diagram(r, &opts))
        })
    }
}
