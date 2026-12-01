//! Steady state: damped Newton on the conservation-reduced system, with integration towards the
//! steady state when Newton fails from the initial state.
use super::*;

/// Newton settings (crate::rr maps the steady-state solver registry onto these).
#[derive(Debug, Clone)]
pub struct NewtonOpts {
    pub max_iter: usize,
    /// converged when the full step is <= rtol * |x| (and the residual small)
    pub rtol: f64,
    /// smallest line-search damping factor
    pub min_damping: f64,
    /// backtracking line search (false: full Newton steps)
    pub linesearch: bool,
    /// singular Jacobian: least-squares step instead of failing
    pub rank_deficient: bool,
    pub allow_negative: bool,
    /// > 0: also converged when |f|_inf <= fnorm_tol / when the step <= step_tol
    pub fnorm_tol: f64,
    pub step_tol: f64,
}
impl Default for NewtonOpts {
    fn default() -> Self {
        NewtonOpts { max_iter: 100, rtol: 1e-12, min_damping: 1e-10, linesearch: true, rank_deficient: false, allow_negative: false, fnorm_tol: 0.0, step_tol: 0.0 }
    }
}

impl Model {
    /// Reduced residual dS_indep/dt into f, returns (inf norm, term scale).
    #[inline]
    fn resid(&self, v: &[f64], f: &mut [f64]) -> (f64, f64) {
        f.fill(0.0);
        let mut sc = 0.0f64;
        for &(a, j, c) in &self.nzr {
            let t = c * v[j as usize];
            f[a as usize] += t;
            sc = sc.max(t.abs());
        }
        (inf_norm(f), sc)
    }

    #[inline]
    fn expand(&self, x: &[f64], tc: &[f64], s: &mut [f64]) {
        for (b, &i) in self.indep.iter().enumerate() { s[i] = x[b]; }
        for (d, &i) in self.dep.iter().enumerate() {
            s[i] = tc[d] + self.lc[d].iter().map(|&(b, l)| l * x[b as usize]).sum::<f64>();
        }
    }

    // ------------------------------------------------------------ steady state

    /// Newton on the reduced system from w.x (independent states) as `o` configures it.
    fn newton(&self, w: &mut Work, o: &NewtonOpts) -> bool {
        let ni = self.ni();
        let Work { rr, rf, v, ev, s, tc, x, xt, dx, f, jr, piv, hist, .. } = w;
        self.expand(x, tc, s);
        self.rates_at(hist, rr, v, s, 0.0);
        let (mut fn0, mut sc) = self.resid(v, f);
        let done = |fnv: f64, sc: f64| fnv <= 1e-14 * sc || (o.fnorm_tol > 0.0 && fnv <= o.fnorm_tol);
        for _ in 0..o.max_iter {
            if !fn0.is_finite() { return false; }
            if done(fn0, sc) { return true; }
            self.full_at_solver(hist, rf, v, ev, s, 0.0);
            jr.fill(0.0);
            for &(d, e, c) in &self.jred { jr[d as usize] += c * ev[e as usize]; }
            for (d, &y) in dx.iter_mut().zip(f.iter()) { *d = -y; }
            if lu(jr, ni, piv, 1e-15) {
                lu_solve(jr, ni, piv, dx, 1);
            } else if o.rank_deficient {
                // NLEQ2's rank strategy: the minimum-norm least-squares step
                jr.fill(0.0);
                for &(d, e, c) in &self.jred { jr[d as usize] += c * ev[e as usize]; }
                if !jr.iter().all(|x| x.is_finite()) { return false; }
                let j = nalgebra::DMatrix::from_row_slice(ni, ni, jr);
                let eps = 1e-12 * inf_norm(jr).max(f64::MIN_POSITIVE);
                // a bounded SVD: nalgebra's svd() iterates until it converges, which on some Jacobians is never
                let Some(svd) = j.try_svd(true, true, f64::EPSILON, 1000) else { return false };
                let Ok(st) = svd.solve(&nalgebra::DVector::from_column_slice(dx), eps) else { return false };
                dx.copy_from_slice(st.as_slice());
            } else {
                return false;
            }
            let mut lam = 1.0;
            loop {
                for b in 0..ni { xt[b] = x[b] + lam * dx[b]; }
                self.expand(xt, tc, s);
                self.rates_at(hist, rr, v, s, 0.0);
                let (fnt, sct) = self.resid(v, f);
                let decrease = fnt <= (1.0 - 1e-4 * lam) * fn0 || fnt <= 1e-14 * sct;
                if fnt.is_finite() && (decrease || !o.linesearch) {
                    x.copy_from_slice(xt);
                    let small = lam == 1.0 && inf_norm(dx) <= o.rtol * inf_norm(x) && fnt <= 1e-8 * sct;
                    let step = o.step_tol > 0.0 && lam * inf_norm(dx) <= o.step_tol;
                    fn0 = fnt; sc = sct;
                    if small || step || done(fnt, sct) { return true; }
                    break;
                }
                if !o.linesearch { return false; }
                lam *= 0.5;
                if lam < o.min_damping { return false; }
            }
        }
        false
    }

    fn valid(&self, w: &Work, allow_negative: bool) -> bool {
        w.s.iter().enumerate().all(|(i, &c)| c.is_finite() && (allow_negative || i >= self.ns || c >= -1e-10)) && w.v.iter().all(|r| r.is_finite())
    }

    /// Moiety totals of the dependent states from w.s (into w.tc).
    fn totals(&self, w: &mut Work) {
        for (d, &i) in self.dep.iter().enumerate() {
            w.tc[d] = w.s[i] - self.lc[d].iter().map(|&(b, l)| l * w.s[self.indep[b as usize]]).sum::<f64>();
        }
    }

    /// Newton from w.s (totals in w.tc). On success w.s, w.v, w.ev hold the solution; on failure
    /// w.s holds Newton's last iterate.
    fn newton_from_s(&self, w: &mut Work, o: &NewtonOpts) -> bool {
        for (b, &i) in self.indep.iter().enumerate() { w.x[b] = w.s[i]; }
        if self.newton(w, o) && self.valid(w, o.allow_negative) {
            let Work { rf, v, ev, s, hist, .. } = w;
            self.full_at(hist, rf, v, ev, s, 0.0);
            return self.valid(w, o.allow_negative);
        }
        self.expand(&w.x.clone(), &w.tc.clone(), &mut w.s); // ponytail: alloc only on the failure path
        false
    }

    /// The reduced system as bifurcation analysis sees it (crate::rr::bif), at time 0 with the parameters loaded
    /// in w: the full state from the independent states x and the moiety totals tc (concentrations; `totals_of`).
    pub fn expand_state(&self, x: &[f64], tc: &[f64], s: &mut [f64]) { self.expand(x, tc, s) }

    /// Moiety totals (one per dependent state, concentrations) of the full state s.
    pub fn totals_of(&self, s: &[f64], tc: &mut [f64]) {
        for (d, &i) in self.dep.iter().enumerate() {
            tc[d] = s[i] - self.lc[d].iter().map(|&(b, l)| l * s[self.indep[b as usize]]).sum::<f64>();
        }
    }

    /// d x / dt of the independent states at (x, tc), time 0 (parameters loaded).
    pub fn reduced_residual(&self, w: &mut Work, x: &[f64], tc: &[f64], f: &mut [f64]) {
        let Work { rr, v, s, hist, .. } = w;
        self.expand(x, tc, s);
        self.rates_at(hist, rr, v, s, 0.0);
        self.resid(v, f);
    }

    /// The exact Jacobian of `reduced_residual` with respect to x (ni x ni, row-major).
    pub fn reduced_jacobian(&self, w: &mut Work, x: &[f64], tc: &[f64], j: &mut [f64]) {
        let Work { rf, v, ev, s, hist, .. } = w;
        self.expand(x, tc, s);
        self.full_at(hist, rf, v, ev, s, 0.0);
        j.fill(0.0);
        for &(d, e, c) in &self.jred { j[d as usize] += c * ev[e as usize]; }
    }

    /// Newton alone from w.s (params loaded), as `o` configures it.
    pub fn newton_solve(&self, w: &mut Work, o: &NewtonOpts) -> bool {
        self.totals(w);
        self.newton_from_s(w, o)
    }

    /// Steady state from w.s (initial state, params loaded): Newton, else integrate towards it over
    /// growing horizons, with Newton from the integrated state after each. On success w.s, w.v, w.ev hold the
    /// solution. Integration always continues from the integrated state, never from a failed Newton iterate
    /// (which may be far off, or a negative steady state that was rejected).
    pub fn steady_state(&self, w: &mut Work) -> bool {
        self.totals(w);
        let o = NewtonOpts::default();
        let (mut t, mut h) = (0.0, 0.0);
        for horizon in [0.0, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6] {
            if horizon > 0.0 && !self.integrate(w, t, horizon, &mut h, 1e-6, 1e-12) { break; }
            t = horizon;
            w.sbak.copy_from_slice(&w.s);
            if self.newton_from_s(w, &o) { return true; }
            let Work { s, sbak, .. } = w;
            s.copy_from_slice(sbak);
        }
        false
    }

    /// Whether x is a steady state at time t to the given tolerances (parameters loaded in w): every rate of the
    /// full system |dx_i/dt| <= atol * scale_i + rtol * |x_i|. Accepts an integrated state where Newton cannot
    /// confirm one (a singular Jacobian), as AMICI's steady-state check does.
    pub fn rates_converged(&self, w: &mut Work, x: &[f64], t: f64, rtol: f64, atol: f64) -> bool {
        let Work { rr, v, dy, atol_scale: asc, hist, .. } = w;
        self.rates_at(hist, rr, v, x, t);
        self.rhs(v, dy);
        dy.iter().zip(x).zip(asc.iter()).all(|((&f, &xi), &a)| f.is_finite() && f.abs() <= atol * a + rtol * xi.abs())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tests::*;

    #[test]
    fn steady_state_after_rejected_newton() {
        // S' = 1 + S - S^2: Newton from S = 0 goes to the negative root (1 - sqrt 5) / 2, which is rejected; the
        // integration must continue from the integrated state, not from that iterate, to reach (1 + sqrt 5) / 2
        let m = Model::new(s(&["S"]), vec![0.], vec![1.], s(&["R1", "R2"]), s(&["a + b*S", "S*S"]), vec![1., -1.],
                           s(&["a", "b"]), vec![1., 1.], Rules::default()).unwrap();
        let mut w = m.work();
        m.load(&mut w, &[], &[]);
        assert!(m.steady_state(&mut w));
        assert!((w.s[0] - (1.0 + 5f64.sqrt()) / 2.0).abs() < 1e-10, "{}", w.s[0]);
    }

    #[test]
    fn steady_state_and_simulation() {
        let m = moiety();
        let mut w = m.work();
        m.load(&mut w, &[], &[]);
        assert!(m.steady_state(&mut w));
        let mut f = vec![0.0; m.ns];
        m.rhs(&w.v, &mut f);
        assert!(inf_norm(&f) < 1e-12, "{f:?}");
        assert!((w.s[2] + w.s[3] - 1.5).abs() < 1e-12); // moiety preserved
        // long simulation reaches the same steady state
        let ss = w.s.clone();
        m.load(&mut w, &[], &[]);
        let mut h = 0.0;
        assert!(m.integrate(&mut w, 0.0, 200.0, &mut h, 1e-10, 1e-12));
        for i in 0..m.ns { assert!((w.s[i] - ss[i]).abs() < 1e-7, "{i} {} {}", w.s[i], ss[i]); }
    }
}
