//! Nelder-Mead simplex minimization with bounds: derivative-free, for any objective (least squares or not).
//!
//! Coefficients: Gao and Han's adaptive ones (Comput. Optim. Appl. 51, 2012; scipy's adaptive=True): reflection 1,
//! expansion 1 + 2/n, contraction 0.75 - 1/(2n), shrink 1 - 1/n for n parameters, which keep the simplex from
//! collapsing in higher dimensions (for n = 2 they are the standard 1, 2, 0.5, 0.5). Restarts: a simplex that has
//! converged is started again, at full size, at its best point; the run ends when a restart improves the
//! objective by less than ftol * max(1, |f|) (at most MAX_RESTARTS restarts), since a collapsed simplex can stop away
//! from a minimum. Bounds: every new vertex is clipped to the box, as scipy's bounded Nelder-Mead. Each simplex
//! starts at its point and, per parameter, that point moved by 5% of the parameter's range (of |x|, or 0.00025,
//! where a bound is infinite) towards the inside of the box. A point that cannot be evaluated counts as worse
//! than any other.
//!
//! Stopping reasons (Status): FtolXtol (converged and no restart improved: the simplex's objective spread below
//! ftol * max(1, |f_best|) and its size, the largest distance of a vertex from the best in any coordinate, below
//! xtol * max(1, |x_best|)), MaxEval (the budget, shared by the restarts: default 2000 evaluations per parameter;
//! scipy's 200 per parameter is too few once restarts continue a converged simplex),
//! Failed (x0 cannot be evaluated), Cancelled.
use super::global::Cost;
use super::trf::Status;

/// Restarts after the first convergence, at most.
pub const MAX_RESTARTS: usize = 20;

#[derive(Clone, Debug)]
pub struct NmOptions {
    pub ftol: f64,
    pub xtol: f64,
    /// objective evaluations allowed, all restarts together (0: 2000 x number of parameters)
    pub max_nfev: usize,
}

impl Default for NmOptions {
    fn default() -> Self { NmOptions { ftol: 1e-8, xtol: 1e-8, max_nfev: 0 } }
}

#[derive(Clone, Debug)]
pub struct NmResult {
    pub x: Vec<f64>,
    pub f: f64,
    pub nfev: usize,
    pub nit: usize,
    /// restarts made after the first convergence
    pub restarts: usize,
    pub status: Status,
}

struct Run<'a> { f: &'a dyn Cost, lb: &'a [f64], ub: &'a [f64], o: &'a NmOptions, max_nfev: usize, nfev: usize, nit: usize }

impl Run<'_> {
    fn eval(&mut self, x: &[f64]) -> f64 { self.nfev += 1; self.f.f(x).filter(|v| v.is_finite()).unwrap_or(f64::INFINITY) }
    fn clip(&self, x: &mut [f64]) { for k in 0..x.len() { x[k] = x[k].max(self.lb[k]).min(self.ub[k]); } }

    /// One simplex from (x0, f0) until it converges (FtolXtol), the budget ends or a cancel: its best vertex.
    fn simplex(&mut self, x0: &[f64], f0: f64) -> (Vec<f64>, f64, Status) {
        let n = x0.len();
        let nf = n.max(2) as f64;
        let (alpha, gamma, rho, sigma) = (1.0, 1.0 + 2.0 / nf, 0.75 - 1.0 / (2.0 * nf), 1.0 - 1.0 / nf);
        let mut s: Vec<(Vec<f64>, f64)> = vec![(x0.to_vec(), f0)];
        for k in 0..n {
            let range = self.ub[k] - self.lb[k];
            let h = if range.is_finite() { 0.05 * range } else if x0[k] != 0.0 { 0.05 * x0[k].abs() } else { 0.00025 };
            let mut v = x0.to_vec();
            v[k] = if x0[k] + h <= self.ub[k] { x0[k] + h } else { x0[k] - h };
            self.clip(&mut v);
            let fv = self.eval(&v);
            s.push((v, fv));
        }
        let status = loop {
            s.sort_by(|a, b| a.1.total_cmp(&b.1));
            let (best, worst) = (s[0].1, s[n].1);
            let size = s[1..].iter().map(|(v, _)| (0..n).map(|k| (v[k] - s[0].0[k]).abs()).fold(0.0, f64::max)).fold(0.0, f64::max);
            let scale = s[0].0.iter().map(|v| v.abs()).fold(0.0, f64::max).max(1.0);
            if worst - best <= self.o.ftol * best.abs().max(1.0) && size <= self.o.xtol * scale { break Status::FtolXtol; }
            if self.nfev >= self.max_nfev { break Status::MaxEval; }
            if self.f.cancel(self.nfev, best) { break Status::Cancelled; }
            self.nit += 1;
            // centroid of all but the worst; points along the line from it through the worst
            let c: Vec<f64> = (0..n).map(|k| s[..n].iter().map(|(v, _)| v[k]).sum::<f64>() / n as f64).collect();
            let wv = s[n].0.clone();
            let along = |t: f64, run: &Self| -> Vec<f64> { let mut x: Vec<f64> = (0..n).map(|k| c[k] + t * (wv[k] - c[k])).collect(); run.clip(&mut x); x };
            let xr = along(-alpha, self);
            let fr = self.eval(&xr);
            if fr < s[0].1 {
                let xe = along(-alpha * gamma, self);
                let fe = self.eval(&xe);
                s[n] = if fe < fr { (xe, fe) } else { (xr, fr) };
            } else if fr < s[n - 1].1 {
                s[n] = (xr, fr);
            } else {
                // contraction: outside if the reflection improved on the worst, else inside
                let xc = if fr < s[n].1 { along(-alpha * rho, self) } else { along(rho, self) };
                let fc = self.eval(&xc);
                if fc < s[n].1.min(fr) {
                    s[n] = (xc, fc);
                } else {
                    // shrink towards the best
                    let b = s[0].0.clone();
                    for i in 1..=n {
                        let mut x: Vec<f64> = (0..n).map(|k| b[k] + sigma * (s[i].0[k] - b[k])).collect();
                        self.clip(&mut x);
                        let fx = self.eval(&x);
                        s[i] = (x, fx);
                    }
                }
            }
        };
        s.sort_by(|a, b| a.1.total_cmp(&b.1));
        let (x, fx) = s.swap_remove(0);
        (x, fx, status)
    }
}

/// Minimize f on [lb, ub] from x0 (clipped to the bounds first).
pub fn nelder_mead(f: &dyn Cost, x0: &[f64], lb: &[f64], ub: &[f64], o: &NmOptions) -> NmResult {
    let n = x0.len();
    let max_nfev = if o.max_nfev == 0 { 2000 * n.max(1) } else { o.max_nfev };
    let mut run = Run { f, lb, ub, o, max_nfev, nfev: 0, nit: 0 };
    let mut x = x0.to_vec();
    run.clip(&mut x);
    let mut fx = run.eval(&x);
    if !fx.is_finite() { return NmResult { x, f: f64::INFINITY, nfev: run.nfev, nit: 0, restarts: 0, status: Status::Failed }; }
    let mut restarts = 0;
    let status = loop {
        let (xn, fnew, st) = run.simplex(&x, fx);
        let gain = fx - fnew;
        if fnew <= fx { x = xn; fx = fnew; }
        if st != Status::FtolXtol { break st; }
        // converged: a restart that no longer improves (beyond the first simplex) ends the run
        if restarts > 0 && gain <= o.ftol * fx.abs().max(1.0) { break Status::FtolXtol; }
        if restarts == MAX_RESTARTS { break Status::FtolXtol; }
        restarts += 1;
    };
    NmResult { x, f: fx, nfev: run.nfev, nit: run.nit, restarts, status }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct F(fn(&[f64]) -> f64);
    impl Cost for F { fn f(&self, x: &[f64]) -> Option<f64> { Some((self.0)(x)) } }

    fn rosen(x: &[f64]) -> f64 { 100.0 * (x[1] - x[0] * x[0]).powi(2) + (1.0 - x[0]).powi(2) }

    #[test]
    fn rosenbrock_and_bounds() {
        let inf = f64::INFINITY;
        let o = NmOptions { ftol: 1e-14, xtol: 1e-10, max_nfev: 20_000 };
        let r = nelder_mead(&F(rosen), &[-1.2, 1.0], &[-inf, -inf], &[inf, inf], &o);
        assert_eq!(r.status, Status::FtolXtol);
        assert!((r.x[0] - 1.0).abs() < 1e-6 && (r.x[1] - 1.0).abs() < 1e-6, "{:?}", r.x);
        // the minimum (1, 1) outside x1 <= 0.5: x1 ends at the bound, x0 at the 1-D minimum of the rest
        let r = nelder_mead(&F(rosen), &[0.3, 0.0], &[-inf, -inf], &[inf, 0.5], &o);
        let mut u = 0.7f64;
        for _ in 0..50 { u -= (-400.0 * u * (0.5 - u * u) - 2.0 * (1.0 - u)) / (-200.0 + 1200.0 * u * u + 2.0); }
        assert!((r.x[1] - 0.5).abs() < 1e-8 && (r.x[0] - u).abs() < 1e-5, "{:?} vs ({u}, 0.5)", r.x);
        // a start outside the box is clipped; a budget stops it
        let r = nelder_mead(&F(rosen), &[5.0, 5.0], &[-2.0, -2.0], &[2.0, 2.0], &NmOptions { max_nfev: 30, ..o.clone() });
        assert!(r.status == Status::MaxEval && r.nfev <= 30 + 3, "{:?} {}", r.status, r.nfev);
        // a point that cannot be evaluated is avoided (f undefined for x0 < 0)
        struct Half;
        impl Cost for Half { fn f(&self, x: &[f64]) -> Option<f64> { if x[0] < 0.0 { None } else { Some((x[0] - 0.5).powi(2) + (x[1] - 2.0).powi(2)) } } }
        let r = nelder_mead(&Half, &[0.1, 0.0], &[-inf, -inf], &[inf, inf], &o);
        assert!((r.x[0] - 0.5).abs() < 1e-6 && (r.x[1] - 2.0).abs() < 1e-6, "{:?}", r.x);
    }

    #[test]
    fn adaptive_restarted_simplex_in_eight_dimensions() {
        // the extended Rosenbrock function, 8 parameters, from (-1.2, 1, -1.2, 1, ...): minimum 0 at (1, ..., 1)
        fn rosen8(x: &[f64]) -> f64 { (0..7).map(|i| 100.0 * (x[i + 1] - x[i] * x[i]).powi(2) + (1.0 - x[i]).powi(2)).sum() }
        let (lb, ub) = (vec![-5.0; 8], vec![5.0; 8]);
        let x0: Vec<f64> = (0..8).map(|i| if i % 2 == 0 { -1.2 } else { 1.0 }).collect();
        let o = NmOptions { ftol: 1e-14, xtol: 1e-10, max_nfev: 200_000 };
        let r = nelder_mead(&F(rosen8), &x0, &lb, &ub, &o);
        assert_eq!(r.status, Status::FtolXtol);
        assert!(r.f < 1e-10 && r.x.iter().all(|v| (v - 1.0).abs() < 1e-4), "f {} x {:?} after {} restarts, {} evaluations", r.f, r.x, r.restarts, r.nfev);
    }
}
