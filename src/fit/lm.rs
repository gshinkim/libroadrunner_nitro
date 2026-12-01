//! Levenberg-Marquardt least squares with bounds: minimizes 0.5 * |r(x)|^2 subject to lb <= x <= ub.
//!
//! Each iteration solves (J^T J + lambda D) dx = -J^T r over the free parameters, with Marquardt's scaling D (the
//! diagonal of J^T J, never decreasing, as MINPACK) and Nielsen's update of the damping lambda. Bounds (classic
//! MINPACK and scipy's method='lm' have none): the step is projected back onto the box, and a parameter at a
//! bound whose gradient points out of the box is held there for the iteration (an active set), so the step of
//! the others is not distorted by the projection. A trial point is accepted when the actual reduction of the cost
//! is a fair share of the reduction the linear model predicts for the projected step. Trial points take the
//! residuals only (`Residuals::res`), accepted ones the Jacobian too, as in `trf`.
//!
//! Stopping reasons (Status): Gtol (largest projected gradient entry below gtol), Ftol (actual and predicted
//! reduction below ftol * cost), Xtol (step below xtol * (xtol + |x|)), FtolXtol, MaxEval, Failed (the start cannot
//! be evaluated), Cancelled. Options and result are those of `trf`.
use super::trf::{Residuals, Status, TrfOptions, TrfResult};
use nalgebra::{DMatrix, DVector};

fn dot(a: &[f64], b: &[f64]) -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() }
fn norm(a: &[f64]) -> f64 { dot(a, a).sqrt() }

/// Minimize 0.5 |r(x)|^2 on [lb, ub] from x0 (projected onto the bounds first).
pub fn lm(f: &dyn Residuals, x0: &[f64], lb: &[f64], ub: &[f64], o: &TrfOptions) -> TrfResult {
    let n = x0.len();
    let max_nfev = if o.max_nfev == 0 { 100 * n.max(1) } else { o.max_nfev };
    let mut x: Vec<f64> = (0..n).map(|k| x0[k].max(lb[k]).min(ub[k])).collect();
    let failed = |x: Vec<f64>| TrfResult { x, cost: f64::INFINITY, res: vec![], jac: vec![], nfev: 1, njev: 1, nit: 0, status: Status::Failed };
    let Some((mut r, mut j)) = f.res_jac(&x) else { return failed(x) };
    if r.iter().chain(&j).any(|v| !v.is_finite()) { return failed(x); }
    let m = r.len();
    let (mut nfev, mut njev, mut nit) = (1, 1, 0);
    let mut cost = 0.5 * dot(&r, &r);
    let (mut lambda, mut nu) = (f64::NAN, 2.0);
    let mut d = vec![0.0f64; n];
    let status = loop {
        let jm = DMatrix::from_row_slice(m, n, &j);
        let a = jm.transpose() * &jm;
        let g: Vec<f64> = (0..n).map(|k| (0..m).map(|i| j[i * n + k] * r[i]).sum()).collect();
        for k in 0..n { d[k] = d[k].max(a[(k, k)]); }
        // held at a bound: the gradient points out of the box there
        let free: Vec<usize> = (0..n).filter(|&k| !((x[k] <= lb[k] && g[k] > 0.0) || (x[k] >= ub[k] && g[k] < 0.0))).collect();
        let pg = free.iter().map(|&k| g[k].abs()).fold(0.0, f64::max);
        if pg < o.gtol { break Status::Gtol; }
        if nfev >= max_nfev { break Status::MaxEval; }
        if lambda.is_nan() {
            let amax = free.iter().map(|&k| a[(k, k)]).fold(0.0, f64::max);
            lambda = if amax > 0.0 { 1e-3 * amax } else { 1e-3 };
        }
        let nf = free.len();
        let mut term = None;
        let mut accepted = false;
        while nfev < max_nfev {
            // damped normal equations over the free parameters (D floored where a column is zero)
            let mut am = DMatrix::<f64>::zeros(nf, nf);
            let mut b = DVector::<f64>::zeros(nf);
            for (p, &kp) in free.iter().enumerate() {
                for (q, &kq) in free.iter().enumerate() { am[(p, q)] = a[(kp, kq)]; }
                am[(p, p)] += lambda * if d[kp] > 0.0 { d[kp] } else { 1.0 };
                b[p] = -g[kp];
            }
            let finite = am.iter().all(|v| v.is_finite());
            let Some(ch) = am.cholesky() else {
                // J^T J (or the damping) overflowed: more damping cannot help, and this retry counts no evaluation
                if !finite { term = Some(Status::Failed); break; }
                lambda *= nu; nu *= 2.0; continue
            };
            let dx = ch.solve(&b);
            let mut xn = x.clone();
            for (p, &k) in free.iter().enumerate() { xn[k] = (x[k] + dx[p]).max(lb[k]).min(ub[k]); }
            let s: Vec<f64> = (0..n).map(|k| xn[k] - x[k]).collect();
            let xtol_ok = norm(&s) <= o.xtol * (o.xtol + norm(&x));
            if xtol_ok && s.iter().all(|&v| v == 0.0) { term = Some(Status::Xtol); break; }
            // the reduction the linear model predicts for the projected step: cost - 0.5 |r + J s|^2
            let rjs: Vec<f64> = (0..m).map(|i| r[i] + (0..n).map(|k| j[i * n + k] * s[k]).sum::<f64>()).collect();
            let pred = cost - 0.5 * dot(&rjs, &rjs);
            nfev += 1;
            let rn = f.res(&xn).filter(|v| v.len() == m && v.iter().all(|x| x.is_finite()));
            let Some(rn) = rn else { lambda *= nu; nu *= 2.0; continue };
            let actual = cost - 0.5 * dot(&rn, &rn);
            let rho = if pred > 0.0 { actual / pred } else { -1.0 };
            if rho > 1e-4 {
                match f.res_jac(&xn) {
                    Some((r2, j2)) if r2.iter().chain(&j2).all(|v| v.is_finite()) => {
                        let ftol_ok = actual <= o.ftol * cost && pred <= o.ftol * cost;
                        x = xn;
                        r = r2;
                        j = j2;
                        njev += 1;
                        cost = 0.5 * dot(&r, &r);
                        lambda *= (1.0f64 / 3.0).max(1.0 - (2.0 * rho - 1.0).powi(3));
                        nu = 2.0;
                        accepted = true;
                        term = match (ftol_ok, xtol_ok) {
                            (true, true) => Some(Status::FtolXtol), (true, false) => Some(Status::Ftol),
                            (false, true) => Some(Status::Xtol), _ => None,
                        };
                        break;
                    }
                    _ => { lambda *= nu; nu *= 2.0; }
                }
            } else {
                if xtol_ok { term = Some(Status::Xtol); break; }
                lambda *= nu;
                nu *= 2.0;
            }
        }
        if accepted { nit += 1; }
        if let Some(t) = term { break t; }
        if !accepted { break Status::MaxEval; }
        if f.cancel(nit, cost) { break Status::Cancelled; }
    };
    TrfResult { x, cost, res: r, jac: j, nfev, njev, nit, status }
}

/// Bounded least squares with the chosen method: Levenberg-Marquardt (`lm`) or trust-region reflective.
pub fn least_squares(f: &dyn Residuals, x0: &[f64], lb: &[f64], ub: &[f64], o: &TrfOptions, use_lm: bool) -> TrfResult {
    if use_lm { lm(f, x0, lb, ub, o) } else { super::trf::trf(f, x0, lb, ub, o) }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rosen;
    impl Residuals for Rosen {
        fn res(&self, x: &[f64]) -> Option<Vec<f64>> { Some(vec![10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]]) }
        fn res_jac(&self, x: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> { Some((self.res(x)?, vec![-20.0 * x[0], 10.0, -1.0, 0.0])) }
    }

    #[test]
    fn rosenbrock_unbounded_and_bounded() {
        let inf = f64::INFINITY;
        let o = TrfOptions { ftol: 1e-15, xtol: 1e-15, gtol: 1e-12, max_nfev: 1000 };
        let r = lm(&Rosen, &[-1.2, 1.0], &[-inf, -inf], &[inf, inf], &o);
        assert!(r.status.converged(), "{:?}", r.status);
        assert!((r.x[0] - 1.0).abs() < 1e-8 && (r.x[1] - 1.0).abs() < 1e-8, "{:?}", r.x);
        // the minimum (1, 1) outside the box x1 <= 0.5: x1 ends at the bound and x0 minimizes
        // 100 (0.5 - x0^2)^2 + (1 - x0)^2 (from x0 = 0.3: the positive minimum; another lies near -0.70)
        let r = lm(&Rosen, &[0.3, 0.0], &[-inf, -inf], &[inf, 0.5], &o);
        assert!(r.status.converged(), "{:?}", r.status);
        assert_eq!(r.x[1], 0.5);
        // the reference: 1-D minimum of 100 (0.5 - u^2)^2 + (1 - u)^2 by Newton's method
        let mut u = 0.7f64;
        for _ in 0..50 {
            let (d1, d2) = (-400.0 * u * (0.5 - u * u) - 2.0 * (1.0 - u), -200.0 + 1200.0 * u * u + 2.0);
            u -= d1 / d2;
        }
        assert!((r.x[0] - u).abs() < 1e-7, "{} vs {u}", r.x[0]);
        // agrees with trf on the same bounded problem
        let t = super::super::trf::trf(&Rosen, &[0.3, 0.0], &[-inf, -inf], &[inf, 0.5], &o);
        assert!((t.x[0] - r.x[0]).abs() < 1e-7 && (t.x[1] - r.x[1]).abs() < 1e-7, "trf {:?} lm {:?}", t.x, r.x);
    }

    /// Finite residuals and Jacobian whose J^T J overflows.
    struct Huge;
    impl Residuals for Huge {
        fn res(&self, x: &[f64]) -> Option<Vec<f64>> { Some(vec![x[0] - 1.0, x[1] - 1.0]) }
        fn res_jac(&self, x: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> { Some((self.res(x)?, vec![1e200, 1e200, 1e200, -1e200])) }
    }

    #[test]
    fn overflowing_normal_equations_end() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let o = TrfOptions { max_nfev: 50, ..Default::default() };
            let _ = tx.send(lm(&Huge, &[0.0, 0.0], &[-5.0, -5.0], &[5.0, 5.0], &o).status);
        });
        let s = rx.recv_timeout(std::time::Duration::from_secs(20)).expect("lm did not return: J^T J overflowed");
        assert!(!s.converged(), "{s:?}");
    }

    #[test]
    fn start_outside_the_box_is_projected() {
        let o = TrfOptions { ftol: 1e-15, xtol: 1e-15, gtol: 1e-12, max_nfev: 1000 };
        let r = lm(&Rosen, &[5.0, 5.0], &[-2.0, -2.0], &[2.0, 2.0], &o);
        assert!(r.status.converged() && (r.x[0] - 1.0).abs() < 1e-8 && (r.x[1] - 1.0).abs() < 1e-8, "{:?} {:?}", r.status, r.x);
    }
}
