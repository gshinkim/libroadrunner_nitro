//! Multistart local fitting, global then local, and Fisher-information intervals (spec: "Optimizers").
use super::global::{minimize, Cost, Global, GlobalOptions};
use super::problem::Problem;
use super::lbfgsb::{lbfgsb, LbfgsbOptions, LbfgsbStatus, Objective};
use super::lm::least_squares as least_squares_fit;
use super::nm::nelder_mead;
use super::trf::{Residuals, Status, TrfOptions};
use crate::model::Rng;
use nalgebra::{DMatrix, SymmetricEigen};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[derive(Clone, Debug)]
pub struct FitOptions {
    pub n_starts: usize,
    pub seed: u64,
    pub method: Method,
    pub trf: TrfOptions,
    pub lbfgsb: LbfgsbOptions,
    /// a first start given on the parameter scale (the others are Latin hypercube samples)
    pub x0: Option<Vec<f64>>,
    /// worker threads (0: all cores)
    pub threads: usize,
    /// a global method run first; its best distinct members (n_starts of them) are the local starts
    pub global: Option<Global>,
    pub global_opts: GlobalOptions,
    /// with a global method: polish its best members with the local method (false: report them as they are)
    pub polish: bool,
}

impl Default for FitOptions {
    fn default() -> Self {
        FitOptions { n_starts: 10, seed: 0, method: Method::Auto, trf: TrfOptions::default(), lbfgsb: LbfgsbOptions::default(), x0: None, threads: 0,
                     global: None, global_opts: GlobalOptions::default(), polish: true }
    }
}

/// The local optimizer of each start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// trust-region least squares for least-squares problems, L-BFGS-B otherwise
    Auto,
    /// trust-region reflective least squares (least-squares problems only)
    LeastSquares,
    /// Levenberg-Marquardt with bounds (steps projected onto the box; least-squares problems only): `lm`
    Lm,
    /// L-BFGS-B on the negative log-likelihood and its gradient (any problem)
    Lbfgsb,
    /// Nelder-Mead simplex on the negative log-likelihood, no derivatives (any problem; vertices clipped to the box)
    NelderMead,
}

/// The local method a fit runs (Method resolved for a problem).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Local { Trf, Lm, Lbfgsb, NelderMead }

impl Method {
    pub fn parse(s: &str) -> Result<Method, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Method::Auto),
            "least_squares" | "trf" => Ok(Method::LeastSquares),
            "lm" | "levenberg-marquardt" | "levenberg_marquardt" => Ok(Method::Lm),
            "lbfgsb" | "l-bfgs-b" => Ok(Method::Lbfgsb),
            "nelder-mead" | "nelder_mead" | "nm" => Ok(Method::NelderMead),
            _ => Err(format!("unknown method '{s}' (auto, least_squares or trf, lm or levenberg-marquardt, lbfgsb, nelder-mead)")),
        }
    }

    /// The local method for problem p (auto: trf for least squares, else L-BFGS-B). The least-squares methods (trf
    /// and lm) refuse a problem that is not least squares, with the same message.
    pub fn resolve(self, p: &Problem) -> Result<Local, String> {
        match self {
            Method::Auto => Ok(if p.least_squares { Local::Trf } else { Local::Lbfgsb }),
            Method::LeastSquares | Method::Lm if !p.least_squares => Err("this problem is not a least-squares problem (Laplace \
                noise, or noise depending on a free parameter or the state): use method lbfgsb (or auto)".into()),
            Method::LeastSquares => Ok(Local::Trf),
            Method::Lm => Ok(Local::Lm),
            Method::Lbfgsb => Ok(Local::Lbfgsb),
            Method::NelderMead => Ok(Local::NelderMead),
        }
    }
}

impl FitOptions {
    /// ftol set by the caller: every local method's (unset, L-BFGS-B keeps its own 1e-12).
    pub fn set_ftol(&mut self, v: f64) { (self.trf.ftol, self.lbfgsb.ftol) = (v, v); }
    /// gtol set by the caller: every local method's.
    pub fn set_gtol(&mut self, v: f64) { (self.trf.gtol, self.lbfgsb.gtol) = (v, v); }
    /// The evaluations allowed per local start, whichever local method the problem uses.
    pub fn set_max_nfev(&mut self, v: usize) { (self.trf.max_nfev, self.lbfgsb.max_fev) = (v, v); }
    /// Nelder-Mead's settings: the shared ftol, xtol and max_nfev (0: 2000 evaluations per parameter).
    pub fn nm(&self) -> super::nm::NmOptions { nm_options(&self.trf) }
}

fn nm_options(t: &TrfOptions) -> super::nm::NmOptions { super::nm::NmOptions { ftol: t.ftol, xtol: t.xtol, max_nfev: t.max_nfev } }

/// One local run, whatever the method: the final point, the method's own final objective (NaN for least squares,
/// whose cost leaves out the objective's constant terms), evaluations, iterations and why it stopped.
pub(super) struct LocalRun { pub x: Vec<f64>, pub f: f64, pub nfev: usize, pub njev: usize, pub nit: usize, pub status: Status }

/// Run the local method `local` on `a` from x0 within [lb, ub], for fit, profile and bootstrap alike: trf and lm
/// take `trf`, L-BFGS-B takes `lbfgsb`, Nelder-Mead takes trf's ftol, xtol and max_nfev.
pub(super) fn run_local<A: Residuals + Objective + Cost>(a: &A, local: Local, x0: &[f64], lb: &[f64], ub: &[f64],
                                                        trf: &TrfOptions, lbfgsb_o: &LbfgsbOptions) -> LocalRun {
    match local {
        Local::Trf | Local::Lm => {
            let r = least_squares_fit(a, x0, lb, ub, trf, local == Local::Lm);
            LocalRun { x: r.x, f: f64::NAN, nfev: r.nfev, njev: r.njev, nit: r.nit, status: r.status }
        }
        Local::Lbfgsb => {
            let r = lbfgsb(a, x0, lb, ub, lbfgsb_o);
            let status = match r.status {
                LbfgsbStatus::Failed => Status::Failed, LbfgsbStatus::MaxIter | LbfgsbStatus::MaxEval => Status::MaxEval,
                LbfgsbStatus::Gtol => Status::Gtol, LbfgsbStatus::Ftol => Status::Ftol,
                LbfgsbStatus::LineSearch => Status::LineSearch, LbfgsbStatus::Cancelled => Status::Cancelled,
            };
            // every evaluation gives the gradient too
            LocalRun { x: r.x, f: r.f, nfev: r.nfev, njev: r.nfev, nit: r.nit, status }
        }
        Local::NelderMead => {
            let r = nelder_mead(a, x0, lb, ub, &nm_options(trf));
            LocalRun { x: r.x, f: r.f, nfev: r.nfev, njev: 0, nit: r.nit, status: r.status }
        }
    }
}

/// Per-evaluation progress of the local starts: (start index, evaluations of that start so far, objective of this
/// evaluation; infinity if it failed) -> true cancels. Called from the worker running the start, after every
/// evaluation (trial points included, so the best so far is the running minimum).
pub type EvalProgress<'a> = &'a (dyn Fn(usize, usize, f64) -> bool + Sync);

/// Counts one start's evaluations and reports each to the EvalProgress callback.
struct Watch<'a> { start: usize, n: AtomicUsize, on_eval: Option<EvalProgress<'a>>, stop: &'a AtomicBool }

impl Watch<'_> {
    fn note<T>(&self, r: Result<T, String>, f: impl Fn(&T) -> f64) -> Option<T> {
        let n = self.n.fetch_add(1, Ordering::Relaxed) + 1;
        if let Some(cb) = self.on_eval {
            let v = r.as_ref().map_or(f64::INFINITY, &f);
            if cb(self.start, n, v) { self.stop.store(true, Ordering::Relaxed); }
        }
        r.ok()
    }
}

/// The problem seen by one local start: every evaluation counted and reported (Watch).
struct Watched<'a> { p: &'a Problem, w: Watch<'a> }

impl Objective for Watched<'_> {
    fn eval(&self, x: &[f64]) -> Option<(f64, Vec<f64>)> {
        self.w.note(self.p.evaluate(x, true, false), |e| e.nllh).map(|e| (e.nllh, e.grad))
    }
    fn cancel(&self, _nit: usize, _f: f64) -> bool { self.w.stop.load(Ordering::Relaxed) }
}

#[derive(Clone, Debug)]
pub struct StartResult {
    /// index of the start (its place in the sample)
    pub start: usize,
    pub x0: Vec<f64>,
    /// final point, free parameters on their scales
    pub x: Vec<f64>,
    /// negative log-likelihood at x (infinity if the start failed)
    pub nllh: f64,
    pub nfev: usize,
    pub njev: usize,
    pub nit: usize,
    pub status: Status,
}

#[derive(Clone, Debug)]
pub struct FitResult {
    /// every start, best (lowest nllh) first; ties keep start order
    pub starts: Vec<StartResult>,
    pub ids: Vec<String>,
    /// the global stage, if one ran
    pub global: Option<GlobalSummary>,
    /// measurements in the objective and estimated parameters, for the information criteria
    pub n_data: usize,
    pub k: usize,
    /// log-likelihood of the data at the best start (the objective without the priors; NaN if it failed)
    pub log_likelihood: f64,
}

/// Akaike (AIC), corrected Akaike (AICc; NaN when n <= k + 1) and Bayesian (BIC) information criteria of a
/// log-likelihood with k estimated parameters and n data points: AIC = 2k - 2 ln L, AICc = AIC +
/// 2k(k + 1) / (n - k - 1), BIC = k ln n - 2 ln L. Lower is better; only differences between models fitted to
/// the same data mean anything.
pub fn information_criteria(log_likelihood: f64, k: usize, n: usize) -> (f64, f64, f64) {
    let (kf, nf) = (k as f64, n as f64);
    let aic = 2.0 * kf - 2.0 * log_likelihood;
    let aicc = if n > k + 1 { aic + 2.0 * kf * (kf + 1.0) / (nf - kf - 1.0) } else { f64::NAN };
    (aic, aicc, kf * nf.ln() - 2.0 * log_likelihood)
}

impl FitResult {
    /// (AIC, AICc, BIC) at the best start; NaN if it failed.
    pub fn information_criteria(&self) -> (f64, f64, f64) { information_criteria(self.log_likelihood, self.k, self.n_data) }
}

/// Log-likelihood at the best start: its objective without the priors' part (one evaluation if there are priors).
fn best_log_likelihood(p: &Problem, starts: &[StartResult]) -> f64 {
    let Some(b) = starts.first() else { return f64::NAN };
    if !b.nllh.is_finite() { return f64::NAN; }
    if !p.has_priors() { return -b.nllh; }
    p.evaluate(&b.x, false, false).map_or(f64::NAN, |e| -(e.nllh - e.prior))
}

/// The global stage of a fit: its best value, objective evaluations, generations and why it stopped.
#[derive(Clone, Debug)]
pub struct GlobalSummary { pub method: Global, pub best: f64, pub nfev: usize, pub ngen: usize, pub status: Status }

struct NllhOnly<'a> { p: &'a Problem, stop: &'a AtomicBool, progress: Option<Progress<'a>>, budget: usize }

impl Cost for NllhOnly<'_> {
    fn f(&self, x: &[f64]) -> Option<f64> { self.p.evaluate(x, false, false).ok().map(|e| e.nllh) }
    fn cancel(&self, nfev: usize, best: f64) -> bool {
        // the generation that reaches the budget completes: report at most the budget
        if let Some(cb) = self.progress { if cb(nfev.min(self.budget), self.budget, best) { self.stop.store(true, Ordering::Relaxed); } }
        self.stop.load(Ordering::Relaxed)
    }
}

/// Up to n members, best first, each at least `sep` (a fraction of the box, in one coordinate) from those taken.
fn distinct(members: &[(Vec<f64>, f64)], lb: &[f64], ub: &[f64], n: usize, sep: f64) -> Vec<(Vec<f64>, f64)> {
    let mut out: Vec<(Vec<f64>, f64)> = vec![];
    for (x, f) in members {
        if out.len() == n { break; }
        if !f.is_finite() { continue; }
        let far = out.iter().all(|(y, _)| (0..x.len()).any(|k| (x[k] - y[k]).abs() > sep * (ub[k] - lb[k])));
        if far { out.push((x.clone(), *f)); }
    }
    out
}

pub(super) fn in_pool<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> Result<T, String> {
    if threads == 0 { Ok(f()) } else { Ok(rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| e.to_string())?.install(f)) }
}

impl FitResult {
    pub fn best(&self) -> &StartResult { &self.starts[0] }
}

/// Progress callback: (finished starts, total starts, best nllh so far) -> true cancels. Starts already
/// running finish their current iteration and keep their best point.
pub type Progress<'a> = &'a (dyn Fn(usize, usize, f64) -> bool + Sync);

impl Cost for Watched<'_> {
    fn f(&self, x: &[f64]) -> Option<f64> { self.w.note(self.p.evaluate(x, false, false), |e| e.nllh).map(|e| e.nllh) }
    fn cancel(&self, _nfev: usize, _best: f64) -> bool { self.w.stop.load(Ordering::Relaxed) }
}

impl Residuals for Watched<'_> {
    fn res(&self, x: &[f64]) -> Option<Vec<f64>> { self.w.note(self.p.evaluate_residuals(x, None), |e| e.nllh).map(|e| e.res) }
    fn res_jac(&self, x: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
        self.w.note(self.p.evaluate(x, false, true), |e| e.nllh).map(|e| (e.res, e.jac))
    }
    fn cancel(&self, _nit: usize, _cost: f64) -> bool { self.w.stop.load(Ordering::Relaxed) }
}

/// Latin hypercube sample of n points in the box [lb, ub] (finite bounds), from one seeded stream.
pub fn latin_hypercube(n: usize, lb: &[f64], ub: &[f64], seed: u64) -> Vec<Vec<f64>> {
    let mut rng = Rng::new(seed);
    let d = lb.len();
    let mut pts = vec![vec![0.0; d]; n];
    for k in 0..d {
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() { let j = (rng.next_u64() % (i as u64 + 1)) as usize; perm.swap(i, j); }
        for (i, pt) in pts.iter_mut().enumerate() {
            let u = (perm[i] as f64 + rng.unif()) / n as f64;
            pt[k] = lb[k] + u * (ub[k] - lb[k]);
        }
    }
    pts
}

/// Multistart trust-region reflective least squares. Each start is independent and deterministic, so the
/// result for a given seed does not depend on the number of threads.
pub fn fit(p: &Problem, o: &FitOptions, progress: Option<Progress>) -> Result<FitResult, String> { fit_observed(p, o, progress, None) }

/// `fit`, with `on_eval` also called after every evaluation of the local starts (see EvalProgress): progress
/// inside a start, for long fits whose starts take hours.
pub fn fit_observed(p: &Problem, o: &FitOptions, progress: Option<Progress>, on_eval: Option<EvalProgress>) -> Result<FitResult, String> {
    let local = o.method.resolve(p)?;
    let n = p.n_free();
    if n == 0 { return Err("no parameter to estimate".into()); }
    let (lb, ub) = p.bounds();
    if lb.iter().chain(&ub).any(|v| !v.is_finite()) { return Err("multistart needs finite bounds for every estimated parameter".into()); }
    if let Some(x0) = &o.x0 {
        if x0.len() != n { return Err(format!("x0 has {} values, the problem {n} free parameters", x0.len())); }
    }
    let stop = AtomicBool::new(false);
    // global stage: its best distinct members are the local starts
    let mut global = None;
    let starts = match o.global {
        None => {
            let mut s = latin_hypercube(o.n_starts.max(1), &lb, &ub, o.seed);
            if let Some(x0) = &o.x0 { s[0] = x0.clone(); }
            s
        }
        Some(g) => {
            let budget = o.global_opts.budget(n);
            let cost = NllhOnly { p, stop: &stop, progress, budget };
            let init: Vec<Vec<f64>> = o.x0.iter().cloned().collect();
            let gr = in_pool(o.threads, || minimize(&cost, g, &lb, &ub, &init, o.seed, &o.global_opts))??;
            global = Some(GlobalSummary { method: g, best: gr.f, nfev: gr.nfev, ngen: gr.ngen, status: gr.status });
            let s = distinct(&gr.members, &lb, &ub, o.n_starts.max(1), 1e-3);
            if s.is_empty() { return Err(format!("{}: no point of the search could be evaluated", g.name())); }
            if !o.polish || stop.load(Ordering::Relaxed) {
                let starts: Vec<StartResult> = s.into_iter().enumerate().map(|(i, (x, nllh))|
                    StartResult { start: i, x0: x.clone(), x, nllh, nfev: 0, njev: 0, nit: 0, status: gr.status }).collect();
                let log_likelihood = best_log_likelihood(p, &starts);
                return Ok(FitResult { starts, ids: p.free_ids(), global, n_data: p.n_data(), k: p.n_free(), log_likelihood });
            }
            s.into_iter().map(|m| m.0).collect()
        }
    };
    let ns = starts.len();
    let done = std::sync::Mutex::new((0usize, f64::INFINITY));
    let run = || -> Vec<StartResult> {
        starts.par_iter().enumerate().map(|(i, x0)| {
            let s = if stop.load(Ordering::Relaxed) {
                StartResult { start: i, x0: x0.clone(), x: x0.clone(), nllh: f64::INFINITY, nfev: 0, njev: 0, nit: 0, status: Status::Cancelled }
            } else {
                let w = Watched { p, w: Watch { start: i, n: AtomicUsize::new(0), on_eval, stop: &stop } };
                let r = run_local(&w, local, x0, &lb, &ub, &o.trf, &o.lbfgsb);
                // least squares: nllh from the objective itself (cost + the constant terms)
                let nllh = if !matches!(local, Local::Trf | Local::Lm) { r.f } else if r.status == Status::Failed { f64::INFINITY } else {
                    p.evaluate(&r.x, false, false).map_or(f64::INFINITY, |e| e.nllh)
                };
                StartResult { start: i, x0: x0.clone(), x: r.x, nllh, nfev: r.nfev, njev: r.njev, nit: r.nit, status: r.status }
            };
            if let Some(cb) = progress {
                let mut d = done.lock().unwrap();
                d.0 += 1;
                d.1 = d.1.min(s.nllh);
                if cb(d.0, ns, d.1) { stop.store(true, Ordering::Relaxed); }
            }
            s
        }).collect()
    };
    let mut res = in_pool(o.threads, run)?;
    res.sort_by(|a, b| a.nllh.total_cmp(&b.nllh).then(a.start.cmp(&b.start)));
    let log_likelihood = best_log_likelihood(p, &res);
    Ok(FitResult { starts: res, ids: p.free_ids(), global, n_data: p.n_data(), k: p.n_free(), log_likelihood })
}

/// Fisher-information (Wald) intervals at theta: from the Gauss-Newton Hessian J^T J of the residuals.
#[derive(Clone, Debug)]
pub struct Fisher {
    pub ids: Vec<String>,
    /// theta, on the parameter scales
    pub x: Vec<f64>,
    /// covariance on the parameter scales (pseudo-inverse of J^T J), row-major
    pub cov: Vec<f64>,
    /// standard deviations (infinity: not identifiable from this information)
    pub sd: Vec<f64>,
    /// interval bounds on the parameter scales
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    /// correlation matrix, row-major (NaN where a standard deviation is infinite)
    pub corr: Vec<f64>,
    /// false where J^T J is (numerically) singular along that parameter
    pub identifiable: Vec<bool>,
}

/// Wald intervals at confidence `level` (e.g. 0.95). A parameter with a sizeable component along a direction
/// of near-zero curvature (eigenvalue below 1e-10 of the largest) is reported as not identifiable.
pub fn fisher(p: &Problem, theta: &[f64], level: f64) -> Result<Fisher, String> {
    if !p.least_squares {
        return Err("Fisher intervals need a least-squares problem (normal noise that depends on no estimated parameter and \
                    no state, and only normal or uniform priors): use the profile or the bootstrap instead".into());
    }
    if !(level > 0.0 && level < 1.0) { return Err("level must be in (0, 1)".into()); }
    let e = p.evaluate(theta, false, true)?;
    let n = theta.len();
    let m = e.res.len();
    let j = DMatrix::from_row_slice(m, n, &e.jac);
    let h = j.transpose() * &j;
    let eig = SymmetricEigen::new(h);
    let lmax = eig.eigenvalues.iter().copied().fold(0.0, f64::max);
    let tol = 1e-10 * lmax;
    let mut cov = DMatrix::<f64>::zeros(n, n);
    let mut identifiable = vec![true; n];
    for k in 0..n {
        let l = eig.eigenvalues[k];
        let v = eig.eigenvectors.column(k);
        if l > tol {
            cov += (v * v.transpose()) / l;
        } else {
            for i in 0..n { if v[i].abs() > 1e-3 { identifiable[i] = false; } }
        }
    }
    let z = normal_quantile(0.5 + level / 2.0);
    let sd: Vec<f64> = (0..n).map(|i| if identifiable[i] { cov[(i, i)].max(0.0).sqrt() } else { f64::INFINITY }).collect();
    let corr = (0..n * n).map(|q| {
        let (a, b) = (q / n, q % n);
        if sd[a].is_finite() && sd[b].is_finite() && sd[a] > 0.0 && sd[b] > 0.0 { cov[(a, b)] / (sd[a] * sd[b]) } else { f64::NAN }
    }).collect();
    Ok(Fisher {
        ids: p.free_ids(), x: theta.to_vec(), cov: (0..n * n).map(|q| cov[(q / n, q % n)]).collect(),
        lower: (0..n).map(|i| theta[i] - z * sd[i]).collect(), upper: (0..n).map(|i| theta[i] + z * sd[i]).collect(),
        sd, corr, identifiable,
    })
}

/// Standard normal quantile (Acklam's rational approximation refined by one Halley step; ~1e-15).
pub fn normal_quantile(p: f64) -> f64 {
    const A: [f64; 6] = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.383577518672690e2, -3.066479806614716e1, 2.506628277459239];
    const B: [f64; 5] = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
    const C: [f64; 6] = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
    const D: [f64; 4] = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
    if !(p > 0.0 && p < 1.0) { return f64::NAN; }
    let pl = 0.02425;
    let x = if p < pl {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5]) / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= 1.0 - pl {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5]) / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    // Halley step with erfc
    let e = 0.5 * erfc(-x / std::f64::consts::SQRT_2) - p;
    let u = e * (2.0 * std::f64::consts::PI).sqrt() * (x * x / 2.0).exp();
    x - u / (1.0 + x * u / 2.0)
}

/// Complementary error function: the erf series below 2, a continued fraction (Lentz) above; ~1e-15 relative.
pub(crate) fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let r = if z < 2.0 {
        // series for erf
        let mut sum = z;
        let mut term = z;
        let z2 = z * z;
        let mut k = 0.0;
        loop {
            k += 1.0;
            term *= -z2 / k;
            let t = term / (2.0 * k + 1.0);
            sum += t;
            if t.abs() <= 1e-17 * sum.abs() { break; }
        }
        1.0 - 2.0 / std::f64::consts::PI.sqrt() * sum
    } else {
        // continued fraction (Lentz)
        let tiny = 1e-300;
        let mut f = z;
        let mut c = z;
        let mut d = 0.0;
        for k in 1..200 {
            let a = k as f64 / 2.0;
            d = z + a * d; if d.abs() < tiny { d = tiny; }
            c = z + a / c; if c.abs() < tiny { c = tiny; }
            d = 1.0 / d;
            let delta = c * d;
            f *= delta;
            if (delta - 1.0).abs() < 1e-16 { break; }
        }
        (-z * z).exp() / (f * std::f64::consts::PI.sqrt())
    };
    if x < 0.0 { 2.0 - r } else { r }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles() {
        assert!((normal_quantile(0.975) - 1.959963984540054).abs() < 1e-12);
        assert!((normal_quantile(0.5)).abs() < 1e-15);
        assert!((normal_quantile(0.001) + 3.090232306167813).abs() < 1e-11);
    }

    #[test]
    fn lhs_strata() {
        let pts = latin_hypercube(8, &[0.0, -1.0], &[1.0, 1.0], 3);
        for k in 0..2 {
            let mut bins: Vec<usize> = pts.iter().map(|p| (((p[k] - [0.0, -1.0][k]) / [1.0, 2.0][k]) * 8.0) as usize).collect();
            bins.sort();
            assert_eq!(bins, (0..8).collect::<Vec<_>>());
        }
    }
}
