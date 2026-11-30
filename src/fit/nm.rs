//! Nelder-Mead simplex minimization with bounds: derivative-free, for any objective (least squares or not).
//!
//! The standard coefficients (reflection 1, expansion 2, contraction 0.5, shrink 0.5; scipy's default). Bounds:
//! every new vertex is clipped to the box, as scipy's bounded Nelder-Mead. The starting simplex is x0 and, per
//! parameter, x0 moved by 5% of that parameter's range (of |x0|, or 0.00025, where a bound is infinite) towards
//! the inside of the box. A point that cannot be evaluated counts as worse than any other.
//!
//! Stopping reasons (Status): Ftol and Xtol together (the simplex's objective spread below ftol * max(1, |f_best|)
//! and its size, the largest distance of a vertex from the best in any coordinate, below xtol * max(1, |x_best|)),
//! MaxEval (default 200 evaluations per parameter, scipy's default), Failed (x0 cannot be evaluated), Cancelled.
use super::global::Cost;
use super::trf::Status;

#[derive(Clone, Debug)]
pub struct NmOptions {
    pub ftol: f64,
    pub xtol: f64,
    /// objective evaluations allowed (0: 200 x number of parameters)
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
    pub status: Status,
}

/// Minimize f on [lb, ub] from x0 (clipped to the bounds first).
pub fn nelder_mead(f: &dyn Cost, x0: &[f64], lb: &[f64], ub: &[f64], o: &NmOptions) -> NmResult {
    let n = x0.len();
    let max_nfev = if o.max_nfev == 0 { 200 * n.max(1) } else { o.max_nfev };
    let clip = |x: &mut Vec<f64>| for k in 0..n { x[k] = x[k].max(lb[k]).min(ub[k]); };
    let mut nfev = 0;
    let eval = |x: &[f64], nfev: &mut usize| -> f64 { *nfev += 1; f.f(x).filter(|v| v.is_finite()).unwrap_or(f64::INFINITY) };
    let mut start = x0.to_vec();
    clip(&mut start);
    let f0 = eval(&start, &mut nfev);
    if !f0.is_finite() { return NmResult { x: start, f: f64::INFINITY, nfev, nit: 0, status: Status::Failed }; }
    // starting simplex: one vertex per parameter, moved towards the inside of the box
    let mut s: Vec<(Vec<f64>, f64)> = vec![(start.clone(), f0)];
    for k in 0..n {
        let range = ub[k] - lb[k];
        let h = if range.is_finite() { 0.05 * range } else if start[k] != 0.0 { 0.05 * start[k].abs() } else { 0.00025 };
        let mut v = start.clone();
        v[k] = if start[k] + h <= ub[k] { start[k] + h } else { start[k] - h };
        clip(&mut v);
        let fv = eval(&v, &mut nfev);
        s.push((v, fv));
    }
    let (alpha, gamma, rho, sigma) = (1.0, 2.0, 0.5, 0.5);
    let mut nit = 0;
    let status = loop {
        s.sort_by(|a, b| a.1.total_cmp(&b.1));
        let (best, worst) = (s[0].1, s[n].1);
        let size = s[1..].iter().map(|(v, _)| (0..n).map(|k| (v[k] - s[0].0[k]).abs()).fold(0.0, f64::max)).fold(0.0, f64::max);
        let scale = s[0].0.iter().map(|v| v.abs()).fold(0.0, f64::max).max(1.0);
        if worst - best <= o.ftol * best.abs().max(1.0) && size <= o.xtol * scale { break Status::FtolXtol; }
        if nfev >= max_nfev { break Status::MaxEval; }
        if f.cancel(nfev, best) { break Status::Cancelled; }
        nit += 1;
        // centroid of all but the worst
        let c: Vec<f64> = (0..n).map(|k| s[..n].iter().map(|(v, _)| v[k]).sum::<f64>() / n as f64).collect();
        let along = |t: f64| -> Vec<f64> { let mut x: Vec<f64> = (0..n).map(|k| c[k] + t * (s[n].0[k] - c[k])).collect(); clip(&mut x); x };
        let xr = along(-alpha);
        let fr = eval(&xr, &mut nfev);
        if fr < s[0].1 {
            let xe = along(-alpha * gamma);
            let fe = eval(&xe, &mut nfev);
            s[n] = if fe < fr { (xe, fe) } else { (xr, fr) };
        } else if fr < s[n - 1].1 {
            s[n] = (xr, fr);
        } else {
            // contraction: outside if the reflection improved on the worst, else inside
            let (xc, fc) = if fr < s[n].1 { let x = along(-alpha * rho); let v = eval(&x, &mut nfev); (x, v) }
                           else { let x = along(rho); let v = eval(&x, &mut nfev); (x, v) };
            if fc < s[n].1.min(fr) {
                s[n] = (xc, fc);
            } else {
                // shrink towards the best
                let b = s[0].0.clone();
                for v in s.iter_mut().skip(1) {
                    let mut x: Vec<f64> = (0..n).map(|k| b[k] + sigma * (v.0[k] - b[k])).collect();
                    clip(&mut x);
                    let fx = eval(&x, &mut nfev);
                    *v = (x, fx);
                }
            }
        }
    };
    s.sort_by(|a, b| a.1.total_cmp(&b.1));
    let (x, fx) = s.swap_remove(0);
    NmResult { x, f: fx, nfev, nit, status }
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
}
