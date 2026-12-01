//! Time courses of DAE models (algebraic states) through diffsol's BDF.
use super::*;
use std::cell::RefCell;

impl Model {
    /// Time course of a DAE model (algebraic states: M = diag(1 | 0)) with diffsol's BDF. Each
    /// segment starts from a consistent state (diffsol solves the algebraic part first) and is
    /// stepped until a trigger (or a comparison inside one) changes, located by bisection on
    /// diffsol's interpolant, a pending delayed event comes due, or the end time. Events then fire
    /// as in `simulate_cont` and diffsol restarts from the post-event state. delay() is not
    /// supported here (returns false).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn simulate_dae(&self, w: &mut Work, times: &[f64], rtol: f64, atol: f64, outs: &[u32], out: &mut [f64],
                    mut reached: Option<&mut f64>) -> bool {
        use diffsol::{NalgebraLU, NalgebraMat, NalgebraVec, OdeBuilder, OdeSolverMethod, OdeSolverStopReason, Vector};
        if !self.dly.is_empty() { return false; }
        let (nx, no, nt) = (self.nx, outs.len(), times.len());
        let has_ev = self.has_events();
        let tend = times[nt - 1];
        let (v, ev) = (RefCell::new(vec![0.0; self.nv]), RefCell::new(vec![0.0; self.jac.len() + self.dt.len()]));
        let hs = Hist::default(); // no delay() on this path
        let atols: Vec<f64> = (0..nx).map(|i| atol * w.atol_scale[i]).collect();
        let get = |y: &NalgebraVec<f64>, o: &mut [f64]| for (i, x) in o.iter_mut().enumerate() { *x = y.get_index(i) };
        let ctl = w.ctl;
        let (mut t, mut q, mut steps, mut n, mut row) = (times[0], 0, 0, 0, true); // row: a variable-step row due after the events
        'seg: loop {
            // a fresh problem per segment: events may have changed parameters and states
            let (rr, rf) = (RefCell::new(w.rr.clone()), RefCell::new(w.rf.clone()));
            let y0 = w.s.clone();
            let rhs = |x: &[f64], _p: &[f64], t: f64, y: &mut [f64]| {
                let mut v = v.borrow_mut();
                self.rates_at(&hs, &mut rr.borrow_mut(), &mut v, x, t);
                self.rhs(&v, y);
            };
            let jac = |x: &[f64], _p: &[f64], t: f64, u: &[f64], y: &mut [f64]| {
                let (mut v, mut ev) = (v.borrow_mut(), ev.borrow_mut());
                self.full_at_solver(&hs, &mut rf.borrow_mut(), &mut v, &mut ev, x, t);
                y.fill(0.0);
                for &(d, e, c) in &self.jfull {
                    let (i, k) = (d as usize / nx, d as usize % nx);
                    y[i] += c * ev[e as usize] * u[k];
                }
            };
            let mass = |u: &[f64], _p: &[f64], _t: f64, beta: f64, y: &mut [f64]| {
                for i in 0..nx { y[i] = if self.alg[i] { 0.0 } else { u[i] } + beta * y[i]; }
            };
            let init = |_p: &[f64], _t: f64, y: &mut [f64]| y.copy_from_slice(&y0);
            let Ok(mut problem) = OdeBuilder::<NalgebraMat<f64>>::new().t0(t).rtol(rtol).atol(atols.clone())
                .rhs_implicit(rhs, jac).mass(mass).init(init, nx).build() else { return false };
            // Algebraic equations always use BDF, even with stiff=false.
            problem.ode_options.min_timestep = ctl.hmin.max(f64::EPSILON);
            if ctl.max_steps > 0 { problem.ode_options.max_number_timesteps = MAX_STEPS * 10; }
            let Ok(mut solver) = problem.bdf::<NalgebraLU<f64>>() else { return false };
            let h0 = ctl.lim(if ctl.h0 > 0.0 { ctl.h0 } else { solver.state().h });
            if h0 != solver.state().h { *solver.state_mut().h = h0; }
            get(solver.state().y, &mut w.s); // consistent algebraic states
            steps += 1;
            if steps > MAX_STEPS * 10 { return false; }
            if has_ev { // events see the consistent state; a firing restarts (algebraic states follow)
                match self.events_at(w, t) { None => return false, Some(true) => { row = true; continue 'seg } Some(false) => {} }
            }
            if std::mem::replace(&mut row, false) && !self.push_row(w, t, outs) { return true; }
            while q < nt && times[q] <= t {
                self.record(w, times[q], outs, &mut out[q * no..(q + 1) * no]);
                q += 1;
                n = 0;
            }
            if q == nt { return true; }
            let segment_end = w.pend.iter().fold(tend, |m, p| m.min(p.0));
            let mut ta = t; // start of the current step
            loop {
                steps += 1;
                n += 1;
                if steps > MAX_STEPS * 10 || n > ctl.step_limit() { return false; }
                // diffsol exposes its proposed order, but has no adaptive order cap.
                // Marking the state modified makes its next step restart at order one.
                if ctl.max_order > 0 && solver.order() > ctl.max_order { let _ = solver.state_mut(); }
                let cap = if ctl.hmax > 0.0 { segment_end.min(ta + ctl.hmax) } else { segment_end };
                if solver.set_stop_time(cap).is_err() { return false; }
                let Ok(reason) = solver.step() else { return false };
                let tn = solver.state().t;
                get(solver.state().y, &mut w.yn);
                let mut te = tn;
                if has_ev {
                    let Work { ra, yn, prev, prevc, hist, .. } = w;
                    if self.changed(hist, ra, prev, prevc, yn, tn) {
                        let at = |x: f64, yn: &mut [f64], ra: &mut [f64]| match solver.interpolate(x) {
                            Ok(y) => { get(&y, yn); Some(self.changed(hist, ra, prev, prevc, yn, x)) }
                            Err(_) => None,
                        };
                        let (mut lo, mut hi) = (ta, tn);
                        while hi - lo > 1e-12 * tn.abs().max(tn - ta) {
                            let mid = 0.5 * (lo + hi);
                            let Some(c) = at(mid, yn, ra) else { return false };
                            if c { hi = mid } else { lo = mid }
                        }
                        // a trigger like time >= 1 holds exactly at 1: prefer the round time if it already flips
                        let r = round12(hi);
                        if r > lo && r < hi && at(r, yn, ra) == Some(true) { hi = r; }
                        te = hi;
                    }
                }
                while q < nt && times[q] < te { // output points inside the step from the interpolant
                    if !ctl.multi || te < tn {
                        let Ok(y) = solver.interpolate(if ctl.multi { te } else { times[q] }) else { return false };
                        get(&y, &mut w.yn);
                    }
                    let Work { ra, yn, hist, .. } = w;
                    self.record_y(hist, ra, yn, times[q], outs, &mut out[q * no..(q + 1) * no]);
                    q += 1;
                    n = 0;
                }
                if let Some(time) = reached.take() {
                    if te < tn {
                        let Ok(y) = solver.interpolate(te) else { return false };
                        get(&y, &mut w.s);
                    } else {
                        get(solver.state().y, &mut w.s);
                    }
                    if has_ev && self.events_at(w, te).is_none() { return false; }
                    *time = te;
                    return true;
                }
                if te < tn || (cap == segment_end && matches!(reason, OdeSolverStopReason::TstopReached)) {
                    if te < tn {
                        let Ok(y) = solver.interpolate(te) else { return false };
                        get(&y, &mut w.s);
                    } else {
                        get(solver.state().y, &mut w.s);
                    }
                    t = te;
                    n = 0;
                    if !self.push_row(w, t, outs) { return true; }
                    continue 'seg;
                }
                if ctl.var || (q < nt && times[q] <= tn) {
                    get(solver.state().y, &mut w.s);
                    if !self.push_row(w, tn, outs) { return true; }
                    while q < nt && times[q] <= tn {
                        self.record(w, times[q], outs, &mut out[q * no..(q + 1) * no]);
                        q += 1;
                        n = 0;
                    }
                }
                ta = tn;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tests::*;

    #[test]
    fn dae_nonlinear_algebraic_state() {
        // S' = -k S (S(0) = 10); algebraic p: p^3 + p - S = 0, started inconsistent at p = 0
        let m = decay(Rules { rate: vec![("p".into(), "p^3 + p - S".into())], algebraic: vec!["p".into()], ..Default::default() });
        let mut w = m.work();
        m.load(&mut w, &[], &[]);
        let times = [0.0, 0.5, 1.0, 2.0];
        let outs = m.output_regs(&["S".into(), "p".into()]).unwrap();
        let mut out = vec![0.0; times.len() * 2];
        assert!(m.simulate(&mut w, &times, 1e-8, 1e-10, &outs, &mut out));
        for (q, &t) in times.iter().enumerate() {
            let (sv, p) = (out[2 * q], out[2 * q + 1]);
            assert!((sv - 10.0 * (-t as f64).exp()).abs() < 1e-5, "S({t}) = {sv}");
            assert!((p * p * p + p - sv).abs() < 1e-5, "p({t}) = {p} not on p^3 + p = {sv}");
        }
    }

    #[test]
    fn dae_with_event() {
        // S' = -k S, algebraic p^3 + p - S = 0; at time >= 1, S = 10 (p must follow on the constraint)
        let ev = EventDef { trigger: "time >= 1".into(), delay: None, priority: None, assign: vec![("S".into(), "10".into())],
            initial_value: true, persistent: true, use_trigger_values: true, div: vec![], rescale: vec![] };
        let m = decay(Rules { rate: vec![("p".into(), "p^3 + p - S".into())], algebraic: vec!["p".into()], events: vec![ev], ..Default::default() });
        let mut w = m.work();
        m.load(&mut w, &[], &[]);
        let times = [0.0, 0.5, 0.999, 1.0, 1.5, 2.0];
        let outs = m.output_regs(&["S".into(), "p".into()]).unwrap();
        let mut out = vec![0.0; times.len() * 2];
        assert!(m.simulate(&mut w, &times, 1e-8, 1e-10, &outs, &mut out));
        for (q, &t) in times.iter().enumerate() {
            let ex = if t < 1.0 { 10.0 * (-t as f64).exp() } else { 10.0 * (-(t - 1.0) as f64).exp() };
            let (sv, p) = (out[2 * q], out[2 * q + 1]);
            assert!((sv - ex).abs() < 1e-5, "S({t}) = {sv} vs {ex}");
            assert!((p * p * p + p - ex).abs() < 1e-5, "p({t}) = {p} not on p^3 + p = {ex}");
        }
    }
}
