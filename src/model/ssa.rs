//! Stochastic simulation: Gillespie's direct method and hybrid SSA with rate rules.
use super::*;

impl Model {
    /// Gillespie direct method from the loaded state (concentrations; amounts = conc * volume,
    /// propensity = rate law at concentrations). Events are checked after every reaction and at
    /// their delayed execution times. Outputs as in `simulate`.
    /// The firing limit applies to each reporting interval (or maximum-time-step subdivision).
    pub fn gillespie(&self, w: &mut Work, times: &[f64], seed: u64, outs: &[u32], out: &mut [f64]) -> bool {
        if times.is_empty() || out.len() < times.len() * outs.len() { return false; }
        let ctl = w.ctl;
        let hmax = if ctl.hmax > ctl.hmin { ctl.hmax } else { 0.0 };
        let (no, mut q, mut n, mut over) = (outs.len(), 0, 0, false);
        let mut window = times[0];
        self.ssa(w, times[0], seed, times, |w, _, stop, firing| {
            while q < times.len() && times[q] < stop {
                self.record(w, times[q], outs, &mut out[q * no..(q + 1) * no]);
                window = times[q];
                q += 1;
                n = 0;
            }
            if q == times.len() { return true; }
            if hmax > 0.0 && stop > window + hmax {
                // Constant-rate waiting times are memoryless. Keep the sampled firing, but
                // reset the budget at any reporting subdivisions that it passes.
                window += (((stop - window) / hmax).ceil() - 1.0) * hmax;
                n = 0;
            }
            n += usize::from(firing);
            let target = if hmax > 0.0 { times[q].min(window + hmax) } else { times[q] };
            over = firing && ctl.max_steps > 0 && n >= ctl.max_steps && stop < target;
            over
        }) && !over
    }

    /// Variable-step Gillespie from t0 to t1: an output row (time, then `outs`) at t0, after every
    /// reaction firing or event, and at t1; at most max_rows rows. None on failure.
    pub fn gillespie_steps(&self, w: &mut Work, t0: f64, t1: f64, seed: u64, outs: &[u32], max_rows: usize) -> Option<Vec<f64>> {
        let no = outs.len() + 1;
        let max_rows = if max_rows == 0 { usize::MAX } else { max_rows };
        let mut rows: Vec<f64> = vec![];
        let mut row = vec![0.0; outs.len()];
        let mut push = |w: &mut Work, t: f64, rows: &mut Vec<f64>| {
            self.record(w, t, outs, &mut row);
            rows.push(t);
            rows.extend_from_slice(&row);
        };
        let hmax = w.ctl.hmax;
        let ok = self.ssa(w, t0, seed, &[t1], |w, t, stop, _| {
            push(w, t.min(t1), &mut rows);
            if rows.len() / no == max_rows || t >= t1 { return true; }
            if stop > t1 {
                // A finite waiting time may exceed the cap in single-step mode. With
                // no more reactions, libroadrunner advances by the capped request.
                let mut k = 1.0;
                while stop.is_infinite() && hmax > 0.0 && t + k * hmax < t1 && rows.len() / no < max_rows {
                    push(w, t + k * hmax, &mut rows);
                    k += 1.0;
                }
                if rows.len() / no < max_rows { push(w, t1, &mut rows); }
                return true;
            }
            false
        });
        ok.then_some(rows)
    }

    pub(crate) fn gillespie_one(&self, w: &mut Work, t0: f64, end: f64,
                                uniform: impl FnMut() -> f64) -> Option<(f64, f64)> {
        let mut fired = f64::NAN;
        let mut last = t0;
        let ok = self.ssa_run(w, t0, &[end], uniform, Some(&mut fired), |_, t, stop, _| {
            last = t;
            stop.is_infinite() || (t >= end && (self.nv != self.nr || !self.dt.is_empty()))
        });
        ok.then(|| if fired.is_nan() { (last, end) } else { (fired, fired) })
    }

    /// SSA core: the callback sees the state valid on [t, stop) and whether the segment ends
    /// in a reaction attempt. It returns true to finish. With rate rules (`ssa_hybrid`) the state at t
    /// holds at t only, and stop never passes the next `grid` time.
    fn ssa(&self, w: &mut Work, t0: f64, seed: u64, grid: &[f64], at: impl FnMut(&mut Work, f64, f64, bool) -> bool) -> bool {
        let mut rng = Rng::new(seed);
        crate::rand::seed(seed ^ 0xD157_D157_D157_D157);
        self.events_reset(w);
        self.ssa_run(w, t0, grid, || rng.unif(), None, at)
    }

    fn ssa_run(&self, w: &mut Work, t0: f64, grid: &[f64], mut uniform: impl FnMut() -> f64,
               mut one: Option<&mut f64>, mut at: impl FnMut(&mut Work, f64, f64, bool) -> bool) -> bool {
        let (ns, nr) = (self.ns, self.nr);
        let mut t = t0;
        let resync = |w: &mut Work| for i in 0..ns { w.amt[i] = w.s[i] * self.vol[i]; };
        resync(w);
        if self.has_events() && self.events_at(w, t).is_none() { return false; }
        resync(w);
        if self.nv != nr || !self.dt.is_empty() { return self.ssa_hybrid(w, t, &mut uniform, grid, one, at); }
        loop {
            let Work { rr, v, s, hist, .. } = w;
            self.rates_at(hist, rr, v, s, t);
            let a0: f64 = v[..nr].iter().map(|&a| a.max(0.0)).sum();
            if !a0.is_finite() { return false; }
            let tn = if a0 > 0.0 { t - uniform().ln() / a0 } else { f64::INFINITY };
            let mut te = w.pend.iter().fold(f64::INFINITY, |m, p| m.min(p.0));
            if self.has_events() { // a trigger that turns with time alone while the state waits (t >= 25)
                let tb = tn.min(te).min(t + 1e6 * (1.0 + t.abs()));
                let Work { ra, s, prev, prevc, hist, .. } = w;
                if tb > t && self.changed(hist, ra, prev, prevc, s, tb) {
                    let (mut lo, mut hi) = (t, tb);
                    while hi - lo > 1e-12 * hi.abs().max(1.0) {
                        let mid = 0.5 * (lo + hi);
                        if self.changed(hist, ra, prev, prevc, s, mid) { hi = mid } else { lo = mid }
                    }
                    // a trigger like t >= 25 holds exactly at 25: prefer the round time if it already flips
                    let r = round12(hi);
                    if r > t && r < hi && self.changed(hist, ra, prev, prevc, s, r) { hi = r; }
                    te = te.min(hi);
                }
            }
            if at(w, t, tn.min(te), tn < te) { return true; }
            let firing = tn < te;
            if te <= tn { // an event time: no reaction fires; the next waiting time is drawn afresh (memoryless)
                t = te;
            } else {
                t = tn;
                let (mut r, mut j) = (uniform() * a0, nr);
                for jj in 0..nr { // ponytail: linear search + full propensity recompute; dependency graph if nr is large
                    let a = w.v[jj].max(0.0);
                    if a > 0.0 { j = jj; if r <= a { break; } r -= a; }
                }
                self.fire(w, j);
            }
            if self.has_events() {
                match self.events_at(w, t) { None => return false, Some(true) => resync(w), _ => {} }
            }
            if firing {
                if let Some(time) = one.as_deref_mut() {
                    *time = t;
                    return true;
                }
            }
        }
    }

    /// Reaction j fires (w.ctl.nonneg: not if an amount would go negative, as libroadrunner's
    /// nonnegative).
    fn fire(&self, w: &mut Work, j: usize) {
        if w.ctl.nonneg && self.col[j].iter().any(|&(i, n)| w.amt[i as usize] + n < 0.0) { return; }
        for &(i, n) in &self.col[j] {
            let i = i as usize;
            w.amt[i] += n;
            w.s[i] = w.amt[i] / self.vol[i];
        }
    }

    /// SSA with rate rules (hybrid SSA, integrated-propensity method): the rate-rule states (columns
    /// nr..nv) and A(t) = int a0 dt are integrated deterministically (RK4 with step-doubling error
    /// control) from each segment start; a reaction fires when A reaches r = -ln U. A segment ends
    /// at a firing, a trigger change (bisection), a pending event or the next `grid` time; `at`
    /// then sees the state at the segment start. Algebraic states are not supported (false).
    fn ssa_hybrid(&self, w: &mut Work, mut t: f64, uniform: &mut impl FnMut() -> f64, grid: &[f64],
                  mut one: Option<&mut f64>, mut at: impl FnMut(&mut Work, f64, f64, bool) -> bool) -> bool {
        if self.alg.contains(&true) { return false; }
        let (ns, nr, ev) = (self.ns, self.nr, self.has_events());
        let (rtol, atol) = (1e-8, 1e-10);
        let rrc: Vec<(usize, usize)> = self.nz.iter().filter(|e| e.1 as usize >= nr).map(|e| (e.0 as usize, e.1 as usize)).collect();
        let nz = rrc.len() + 1; // rate-rule states, then A
        let load = |w: &mut Work, z: &[f64]| for (&(i, _), &x) in rrc.iter().zip(z) { w.s[i] = x };
        let f = |w: &mut Work, t: f64, z: &[f64], dz: &mut [f64]| {
            load(w, z);
            let Work { rr, v, s, hist, .. } = w;
            self.rates_at(hist, rr, v, s, t);
            for (d, &(_, j)) in dz.iter_mut().zip(&rrc) { *d = v[j]; }
            dz[nz - 1] = v[..nr].iter().map(|&a| a.max(0.0)).sum();
        };
        let rk4 = |w: &mut Work, t: f64, h: f64, z: &[f64], o: &mut [f64], b: &mut [f64]| {
            let (k, zt) = b.split_at_mut(4 * nz);
            let (k1, k) = k.split_at_mut(nz);
            let (k2, k) = k.split_at_mut(nz);
            let (k3, k4) = k.split_at_mut(nz);
            f(w, t, z, k1);
            for i in 0..nz { zt[i] = z[i] + 0.5 * h * k1[i]; }
            f(w, t + 0.5 * h, zt, k2);
            for i in 0..nz { zt[i] = z[i] + 0.5 * h * k2[i]; }
            f(w, t + 0.5 * h, zt, k3);
            for i in 0..nz { zt[i] = z[i] + h * k3[i]; }
            f(w, t + h, zt, k4);
            for i in 0..nz { o[i] = z[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]); }
        };
        // segment end condition at (t, z): A reached r or a trigger (or a comparison inside one) changed
        let hit = |w: &mut Work, t: f64, z: &[f64], r: f64| z[nz - 1] >= r || ev && {
            load(w, z);
            let Work { ra, s, prev, prevc, hist, .. } = w;
            self.changed(hist, ra, prev, prevc, s, t)
        };
        let (mut z, mut z1, mut z2, mut zh) = (vec![0.0; nz], vec![0.0; nz], vec![0.0; nz], vec![0.0; nz]);
        let mut b = vec![0.0; 5 * nz];
        let (mut h, mut steps) = (0.0f64, 0usize);
        loop {
            let tg = grid.get(grid.partition_point(|&g| g <= t)).copied().unwrap_or(f64::INFINITY);
            let cap = w.pend.iter().fold(tg, |m, p| m.min(p.0));
            if cap == f64::INFINITY { return at(w, t, cap, false); } // past the last grid time: `at` finishes
            let y0 = w.s.clone();
            let r = -uniform().ln();
            for (x, &(i, _)) in z.iter_mut().zip(&rrc) { *x = w.s[i]; }
            z[nz - 1] = 0.0;
            let mut tc = t;
            if h <= 0.0 { h = 1e-3 * (cap - t); }
            while tc < cap { // adaptive RK4 to the first hit or cap
                steps += 1;
                if steps > MAX_STEPS * 100 { return false; }
                if w.ctl.hmax > w.ctl.hmin { h = h.min(w.ctl.hmax); }
                let last = h >= cap - tc;
                if last { h = cap - tc; }
                rk4(w, tc, h, &z, &mut z1, &mut b);
                rk4(w, tc, 0.5 * h, &z, &mut zh, &mut b);
                rk4(w, tc + 0.5 * h, 0.5 * h, &zh, &mut z2, &mut b);
                let err = (0..nz).map(|i| (z2[i] - z1[i]).abs() / 15.0 / (atol + rtol * z[i].abs().max(z2[i].abs()))).fold(0.0, f64::max);
                if !err.is_finite() { return false; }
                if err > 1.0 {
                    h *= (0.9 * err.powf(-0.2)).max(0.2);
                    if h < 1e-14 * tc.abs().max(1.0) { return false; }
                    continue;
                }
                let tn = if last { cap } else { tc + h };
                if hit(w, tn, &z2, r) { // bisect on the step length from (tc, z)
                    let (mut lo, mut hi) = (0.0, tn - tc);
                    while hi - lo > 1e-12 * tn.abs().max(tn - tc) {
                        let mid = 0.5 * (lo + hi);
                        rk4(w, tc, mid, &z, &mut z1, &mut b);
                        if hit(w, tc + mid, &z1, r) { hi = mid } else { lo = mid }
                    }
                    // a trigger like k > 0.5 or time >= 25 holds at a round time: prefer it if it already flips
                    let rt = round12(tc + hi) - tc;
                    if rt > lo && rt < hi { rk4(w, tc, rt, &z, &mut z1, &mut b); if hit(w, tc + rt, &z1, r) { hi = rt } }
                    if hi < tn - tc { rk4(w, tc, hi, &z, &mut z2, &mut b); }
                    tc += hi;
                    z.copy_from_slice(&z2);
                    break;
                }
                tc = tn;
                z.copy_from_slice(&z2);
                h *= (0.9 * err.max(1e-10).powf(-0.2)).min(4.0);
            }
            // report the segment start, then move to its end
            let mut y1 = std::mem::replace(&mut w.s, y0);
            if at(w, t, tc, z[nz - 1] >= r) { return true; }
            std::mem::swap(&mut w.s, &mut y1);
            load(w, &z);
            t = tc;
            let firing = z[nz - 1] >= r;
            if firing { // a reaction fires at t, chosen by the propensities at t
                let Work { rr, v, s, hist, .. } = w;
                self.rates_at(hist, rr, v, s, t);
                let a0: f64 = v[..nr].iter().map(|&a| a.max(0.0)).sum();
                let (mut u, mut j) = (uniform() * a0, nr);
                for jj in 0..nr {
                    let a = w.v[jj].max(0.0);
                    if a > 0.0 { j = jj; if u <= a { break; } u -= a; }
                }
                if j < nr { self.fire(w, j); }
            }
            if ev {
                match self.events_at(w, t) { None => return false, Some(true) => for i in 0..ns { w.amt[i] = w.s[i] * self.vol[i] }, _ => {} }
            }
            if firing {
                if let Some(time) = one.as_deref_mut() {
                    *time = t;
                    return true;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tests::*;

    #[test]
    fn ssa_rate_rule() {
        // k' = 1 (k(0) = 0) drives S -> with propensity k S: E[S(t)] = S0 exp(-t^2/2)
        let check = |m: &Model, t: f64, s0: f64, pr: f64| {
            let mut w = m.work();
            let outs = m.output_regs(&s(&["S", "k"])).unwrap();
            let (n, mut acc) = (4000, 0.0);
            for i in 0..n {
                m.load(&mut w, &[], &[]);
                let mut out = [0.0; 4];
                assert!(m.gillespie(&mut w, &[0.0, t], i, &outs, &mut out));
                assert!((out[3] - t).abs() < 1e-9, "k({t}) = {}", out[3]);
                acc += out[2];
            }
            let mean = acc / n as f64;
            let se = (s0 * pr * (1.0 - pr) / n as f64).sqrt();
            assert!((mean - s0 * pr).abs() < 4.0 * se, "{mean} vs {}", s0 * pr);
        };
        let rk = || vec![("k".to_string(), "1".to_string())];
        let mut m = decay(Rules { rate: rk(), ..Default::default() });
        m.init[1] = 0.0; // k(0) = 0
        check(&m, 1.0, 10.0, (-0.5f64).exp());
        // variable-step rows: one per firing, ending at t1 with the integrated k(t1) = t1
        let mut w = m.work();
        m.load(&mut w, &[], &[]);
        let rows = m.gillespie_steps(&mut w, 0.0, 1.5, 7, &m.output_regs(&s(&["S", "k"])).unwrap(), 1000).unwrap();
        let last = &rows[rows.len() - 3..];
        assert!(last[0] == 1.5 && (last[2] - 1.5).abs() < 1e-9, "{last:?}");
        for r in rows.chunks(3) { assert!((r[2] - r[0]).abs() < 1e-9, "k(t) = t: {r:?}"); }
        // a trigger on the rate-rule state: k > 0.5 sets S = 20, then E[S(1)] = 20 exp(-(1 - 0.25)/2)
        let ev = EventDef { trigger: "k > 0.5".into(), delay: None, priority: None, assign: vec![("S".into(), "20".into())],
            initial_value: true, persistent: true, use_trigger_values: true, div: vec![], rescale: vec![] };
        let mut m = decay(Rules { rate: rk(), events: vec![ev], ..Default::default() });
        m.init[1] = 0.0;
        check(&m, 1.0, 20.0, (-0.375f64).exp());
    }

    #[test]
    fn ssa_mean() {
        // pure decay: E[S(t)] = S0 exp(-k t)
        let m = decay(Rules::default());
        let mut w = m.work();
        let outs = m.output_regs(&s(&["S"])).unwrap();
        let (n, mut acc) = (4000, 0.0);
        for i in 0..n {
            m.load(&mut w, &[], &[]);
            let mut out = [0.0; 2];
            assert!(m.gillespie(&mut w, &[0.0, 1.0], i, &outs, &mut out));
            acc += out[1];
        }
        let (mean, ex) = (acc / n as f64, 10.0 * (-1.0f64).exp());
        let se = (10.0 * (-1.0f64).exp() * (1.0 - (-1.0f64).exp()) / n as f64).sqrt();
        assert!((mean - ex).abs() < 4.0 * se, "{mean} vs {ex}");
    }
}
