//! Profile likelihood (spec: "Parameter uncertainty", stage 3).
//!
//! The profile of parameter k is the objective minimized over the other parameters with k held at each value:
//! PL(v) = min over theta with theta_k = v of nllh(theta). Starting from an optimum, each parameter is stepped
//! away in both directions; at each step the others are re-fitted by the local method (warm-started from a
//! linear extrapolation of the last two points), until the objective has risen by the threshold
//! delta = chi2_1(level) / 2 (1.92 for 95%), a bound is reached, or the step budget is used up. The interval is
//! where the profile crosses f_opt + delta (linear interpolation between the points around the crossing); a side
//! that never crosses is open, and a parameter open on a side is not identifiable from the data.
//!
//! Step control: the step on the parameter's scale adapts so that each step raises the objective by about
//! delta / 10 (halved and retried when a step rises by more than twice that, doubled when by less than half),
//! within [min_step, max_step] times the parameter's range. Walks (parameters x directions) are independent and
//! run in parallel; each is deterministic, so the result does not depend on the number of threads.
use super::lbfgsb::{lbfgsb, LbfgsbOptions, LbfgsbStatus, Objective};
use super::global::Cost;
use super::optimize::{normal_quantile, Local, Method, Progress};
use super::problem::Problem;
use super::trf::{Residuals, Status, TrfOptions};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

#[derive(Clone, Debug)]
pub struct ProfileOptions {
    /// confidence level of the intervals
    pub level: f64,
    /// free-parameter indices to profile (empty: all)
    pub params: Vec<usize>,
    /// points per direction at most
    pub max_points: usize,
    /// smallest and largest step, as fractions of the parameter's range on its scale
    pub min_step: f64,
    pub max_step: f64,
    /// the local method re-fitting the other parameters
    pub method: Method,
    pub trf: TrfOptions,
    pub lbfgsb: LbfgsbOptions,
    /// worker threads (0: all cores)
    pub threads: usize,
}

impl Default for ProfileOptions {
    fn default() -> Self {
        ProfileOptions { level: 0.95, params: vec![], max_points: 100, min_step: 1e-5, max_step: 0.1, method: Method::Auto,
                         trf: TrfOptions::default(), lbfgsb: LbfgsbOptions::default(), threads: 0 }
    }
}

/// Why a walk stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// the objective rose past the threshold: the interval is closed on this side
    Threshold,
    /// the parameter reached its bound below the threshold: open (not identifiable on this side)
    Bound,
    /// the point budget was used up below the threshold
    MaxPoints,
    /// the other parameters could not be re-fitted, even with the smallest step
    Failed,
    Cancelled,
}

impl End {
    pub fn message(self) -> &'static str {
        match self {
            End::Threshold => "threshold crossed",
            End::Bound => "bound reached below the threshold",
            End::MaxPoints => "point budget used up below the threshold",
            End::Failed => "re-fit failed",
            End::Cancelled => "cancelled",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ProfilePoint {
    /// the profiled parameter, on its scale
    pub value: f64,
    pub nllh: f64,
    /// every free parameter at this point (on their scales)
    pub x: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct ParamProfile {
    /// index among the free parameters
    pub index: usize,
    pub id: String,
    /// ascending in value; the starting optimum included
    pub points: Vec<ProfilePoint>,
    /// interval ends on the parameter's scale (None: open on that side)
    pub lower: Option<f64>,
    pub upper: Option<f64>,
    pub end_lower: End,
    pub end_upper: End,
}

impl ParamProfile {
    /// Both sides cross the threshold.
    pub fn identifiable(&self) -> bool { self.end_lower == End::Threshold && self.end_upper == End::Threshold }
}

#[derive(Clone, Debug)]
pub struct Profiles {
    pub ids: Vec<String>,
    pub level: f64,
    /// delta: the rise of the objective that ends an interval
    pub threshold: f64,
    /// the objective at the starting point
    pub f_opt: f64,
    pub x_opt: Vec<f64>,
    pub params: Vec<ParamProfile>,
    /// a point lower than the starting optimum met on a profile (the start was not the optimum), if any
    pub better: Option<(f64, Vec<f64>)>,
}

/// The problem with free parameter k held at v: the others are the variables.
struct Fixed<'a> { p: &'a Problem, k: usize, v: f64, stop: &'a AtomicBool }

impl Fixed<'_> {
    fn full(&self, y: &[f64]) -> Vec<f64> {
        let mut x = Vec::with_capacity(y.len() + 1);
        x.extend_from_slice(&y[..self.k]);
        x.push(self.v);
        x.extend_from_slice(&y[self.k..]);
        x
    }
}

impl Residuals for Fixed<'_> {
    fn res(&self, y: &[f64]) -> Option<Vec<f64>> { self.p.evaluate_residuals(&self.full(y), None).ok().map(|e| e.res) }
    fn res_jac(&self, y: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
        let e = self.p.evaluate(&self.full(y), false, true).ok()?;
        let n = y.len() + 1;
        let jac = e.jac.chunks(n).flat_map(|row| row.iter().enumerate().filter(|&(j, _)| j != self.k).map(|(_, &v)| v)).collect();
        Some((e.res, jac))
    }
    fn cancel(&self, _nit: usize, _cost: f64) -> bool { self.stop.load(Ordering::Relaxed) }
}

impl Objective for Fixed<'_> {
    fn eval(&self, y: &[f64]) -> Option<(f64, Vec<f64>)> {
        let e = self.p.evaluate(&self.full(y), true, false).ok()?;
        let g = e.grad.iter().enumerate().filter(|&(j, _)| j != self.k).map(|(_, &v)| v).collect();
        Some((e.nllh, g))
    }
    fn cancel(&self, _nit: usize, _f: f64) -> bool { self.stop.load(Ordering::Relaxed) }
}

impl Cost for Fixed<'_> {
    fn f(&self, y: &[f64]) -> Option<f64> { self.p.evaluate(&self.full(y), false, false).ok().map(|e| e.nllh) }
    fn cancel(&self, _nfev: usize, _best: f64) -> bool { self.stop.load(Ordering::Relaxed) }
}

fn drop_k(x: &[f64], k: usize) -> Vec<f64> { x.iter().enumerate().filter(|&(j, _)| j != k).map(|(_, &v)| v).collect() }

/// Re-fit the others with parameter k at v, from y0 (reduced): (full point, nllh), or None.
#[allow(clippy::too_many_arguments)]
fn refit(p: &Problem, k: usize, v: f64, y0: &[f64], lb: &[f64], ub: &[f64], local: Local, o: &ProfileOptions,
         stop: &AtomicBool) -> Option<(Vec<f64>, f64)> {
    let f = Fixed { p, k, v, stop };
    if y0.is_empty() {
        let x = f.full(y0);
        return p.evaluate(&x, false, false).ok().map(|e| (x, e.nllh));
    }
    let y = match local {
        Local::Trf | Local::Lm => {
            let r = super::lm::least_squares(&f, y0, lb, ub, &o.trf, local == Local::Lm);
            if r.status == Status::Failed { return None; }
            r.x
        }
        Local::Lbfgsb => {
            let r = lbfgsb(&f, y0, lb, ub, &o.lbfgsb);
            if r.status == LbfgsbStatus::Failed { return None; }
            r.x
        }
        Local::NelderMead => {
            let no = super::nm::NmOptions { ftol: o.trf.ftol, xtol: o.trf.xtol, max_nfev: o.trf.max_nfev };
            let r = super::nm::nelder_mead(&f, y0, lb, ub, &no);
            if r.status == Status::Failed { return None; }
            r.x
        }
    };
    let x = f.full(&y);
    let e = p.evaluate(&x, false, false).ok()?;
    e.nllh.is_finite().then_some((x, e.nllh))
}

/// One direction (dir = +1 or -1) from the optimum: the points in walking order, and why it stopped.
#[allow(clippy::too_many_arguments)]
fn walk(p: &Problem, k: usize, dir: f64, x_opt: &[f64], f_opt: f64, delta: f64, local: Local, o: &ProfileOptions,
        stop: &AtomicBool) -> (Vec<ProfilePoint>, End) {
    let (lb, ub) = p.bounds();
    let range = ub[k] - lb[k];
    let (hmin, hmax) = (o.min_step * range, o.max_step * range);
    let target = 0.1 * delta;
    let (rlb, rub) = (drop_k(&lb, k), drop_k(&ub, k));
    let mut h = (0.01 * range).clamp(hmin, hmax);
    let mut last = (x_opt.to_vec(), f_opt);
    let mut prev: Option<Vec<f64>> = None;
    let mut pts = vec![];
    let bound = if dir > 0.0 { ub[k] } else { lb[k] };
    while pts.len() < o.max_points {
        if stop.load(Ordering::Relaxed) { return (pts, End::Cancelled); }
        if (last.0[k] - bound).abs() <= 1e-12 * range.max(1e-300) { return (pts, End::Bound); }
        let v = if dir > 0.0 { (last.0[k] + h).min(bound) } else { (last.0[k] - h).max(bound) };
        // predictor: the other parameters extrapolated linearly from the last two points
        let mut y0 = drop_k(&last.0, k);
        if let Some(pv) = &prev {
            let dk = last.0[k] - pv[k];
            if dk.abs() > 0.0 {
                let s = (v - last.0[k]) / dk;
                for (i, y) in y0.iter_mut().enumerate() {
                    let j = if i < k { i } else { i + 1 };
                    *y = (*y + s * (last.0[j] - pv[j])).clamp(rlb[i], rub[i]);
                }
            }
        }
        let Some((x, f)) = refit(p, k, v, &y0, &rlb, &rub, local, o, stop) else {
            if h <= hmin { return (pts, End::Failed); }
            h = (h / 2.0).max(hmin);
            continue;
        };
        let df = f - last.1;
        if df > 2.0 * target && h > hmin {
            h = (h / 2.0).max(hmin);
            continue;
        }
        pts.push(ProfilePoint { value: v, nllh: f, x: x.clone() });
        if f - f_opt >= delta { return (pts, End::Threshold); }
        if df < 0.5 * target { h = (2.0 * h).min(hmax); }
        prev = Some(std::mem::replace(&mut last, (x, f)).0);
    }
    (pts, End::MaxPoints)
}

/// Where the walk (in walking order, from the optimum at (v0, f_opt)) crosses f_opt + delta.
fn crossing(v0: f64, f_opt: f64, pts: &[ProfilePoint], delta: f64) -> Option<f64> {
    let mut a = (v0, f_opt);
    for q in pts {
        let b = (q.value, q.nllh);
        if b.1 - f_opt >= delta {
            let t = if b.1 > a.1 { (f_opt + delta - a.1) / (b.1 - a.1) } else { 1.0 };
            return Some(a.0 + t.clamp(0.0, 1.0) * (b.0 - a.0));
        }
        a = b;
    }
    None
}

/// Profiles of the free parameters (or o.params) from theta, an optimum of p (free parameters on their scales).
/// progress(finished walks, total walks, lowest objective seen) is called after each walk; true cancels.
pub fn profile(p: &Problem, theta: &[f64], o: &ProfileOptions, progress: Option<Progress>) -> Result<Profiles, String> {
    let n = p.n_free();
    if theta.len() != n { return Err(format!("expected {n} parameter values, got {}", theta.len())); }
    if !(o.level > 0.0 && o.level < 1.0) { return Err("level must be in (0, 1)".into()); }
    let local = o.method.resolve(p)?;
    let (lb, ub) = p.bounds();
    if lb.iter().chain(&ub).any(|v| !v.is_finite()) { return Err("profiles need finite bounds for every estimated parameter".into()); }
    let ks: Vec<usize> = if o.params.is_empty() { (0..n).collect() } else { o.params.clone() };
    if let Some(&k) = ks.iter().find(|&&k| k >= n) { return Err(format!("parameter index {k} out of range ({n} free parameters)")); }
    let x_opt: Vec<f64> = theta.iter().enumerate().map(|(i, &v)| v.clamp(lb[i], ub[i])).collect();
    let f_opt = p.evaluate(&x_opt, false, false)?.nllh;
    let z = normal_quantile(0.5 + o.level / 2.0);
    let delta = 0.5 * z * z;
    let stop = AtomicBool::new(false);
    let done = Mutex::new((0usize, f_opt));
    let tasks: Vec<(usize, f64)> = ks.iter().flat_map(|&k| [(k, -1.0), (k, 1.0)]).collect();
    let total = tasks.len();
    let run = || -> Vec<(Vec<ProfilePoint>, End)> {
        tasks.par_iter().map(|&(k, dir)| {
            let r = walk(p, k, dir, &x_opt, f_opt, delta, local, o, &stop);
            if let Some(cb) = progress {
                let mut d = done.lock().unwrap();
                d.0 += 1;
                d.1 = r.0.iter().map(|q| q.nllh).fold(d.1, f64::min);
                if cb(d.0, total, d.1) { stop.store(true, Ordering::Relaxed); }
            }
            r
        }).collect()
    };
    let walks = if o.threads == 0 { run() } else {
        rayon::ThreadPoolBuilder::new().num_threads(o.threads).build().map_err(|e| e.to_string())?.install(run)
    };
    let ids = p.free_ids();
    let mut better: Option<(f64, Vec<f64>)> = None;
    let mut params = vec![];
    for (q, &k) in ks.iter().enumerate() {
        let (down, end_lower) = &walks[2 * q];
        let (up, end_upper) = &walks[2 * q + 1];
        for pt in down.iter().chain(up) {
            if pt.nllh < f_opt - 1e-6 * (1.0 + f_opt.abs()) && better.as_ref().is_none_or(|b| pt.nllh < b.0) {
                better = Some((pt.nllh, pt.x.clone()));
            }
        }
        let mut points: Vec<ProfilePoint> = down.iter().rev().cloned().collect();
        points.push(ProfilePoint { value: x_opt[k], nllh: f_opt, x: x_opt.clone() });
        points.extend(up.iter().cloned());
        params.push(ParamProfile {
            index: k, id: ids[k].clone(), points,
            lower: if *end_lower == End::Threshold { crossing(x_opt[k], f_opt, down, delta) } else { None },
            upper: if *end_upper == End::Threshold { crossing(x_opt[k], f_opt, up, delta) } else { None },
            end_lower: *end_lower, end_upper: *end_upper,
        });
    }
    Ok(Profiles { ids, level: o.level, threshold: delta, f_opt, x_opt, params, better })
}
