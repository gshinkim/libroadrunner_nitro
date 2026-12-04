//! Metabolic control analysis at a steady state.
use super::*;

/// LU factors of a moiety-reduced Jacobian (Model::reduced_lu).
pub struct ReducedLu { lu: Vec<f64>, piv: Vec<usize> }

impl Model {
    // ------------------------------------------------------------ MCA

    /// Unscaled + scaled control coefficients at the steady state held in w (after steady_state).
    /// Outputs: e (nr x ns), uc (ns x nr), uf (nr x nr), cc, fc, el. Returns false if singular.
    pub fn mca(&self, w: &mut Work, e: &mut [f64], uc: &mut [f64], uf: &mut [f64],
               cc: &mut [f64], fc: &mut [f64], el: &mut [f64]) -> bool {
        let (ns, nr) = (self.ns, self.nr);
        let (indep, dep, lc, nzr, jred) = match &self.mca_c {
            Some(c) => (&c.indep, &c.dep, &c.lc, &c.nzr, &c.jred),
            None => (&self.indep, &self.dep, &self.lc, &self.nzr, &self.jred),
        };
        let ni = indep.len();
        let Work { v, ev, s, jr, piv, xm, .. } = w;
        let (jr, xm) = (&mut jr[..ni * ni], &mut xm[..ni * nr]);
        jr.fill(0.0);
        for &(d, e_, c) in jred { jr[d as usize] += c * ev[e_ as usize]; }
        if !lu(jr, ni, piv, 1e-13) { return false; }
        xm.fill(0.0);
        for &(a, j, c) in nzr { xm[a as usize * nr + j as usize] += c; }
        lu_solve_par(jr, ni, piv, xm, nr);
        for (b, &i) in indep.iter().enumerate() {
            for j in 0..nr { uc[i * nr + j] = -xm[b * nr + j]; }
        }
        for (d, &i) in dep.iter().enumerate() {
            let row = &mut uc[i * nr..(i + 1) * nr];
            row.fill(0.0);
            for &(b, l) in &lc[d] {
                for (o, &x) in row.iter_mut().zip(&xm[b as usize * nr..(b as usize + 1) * nr]) { *o -= l * x; }
            }
        }
        let flux = !uf.is_empty(); // an empty uf: flux control coefficients not wanted
        if flux {
            uf.fill(0.0);
            for j in 0..nr { uf[j * nr + j] = 1.0; }
        }
        e.fill(0.0);
        for (q, &(j, kk)) in self.jac.iter().enumerate() {
            let (j, kk) = (j as usize, kk as usize);
            if j >= nr || kk >= ns { continue; }
            e[j * ns + kk] = ev[q];
            if flux { for c in 0..nr { uf[j * nr + c] += ev[q] * uc[kk * nr + c]; } }
        }
        // scaled matrices only when asked for (an empty slice: not wanted)
        if !cc.is_empty() { for i in 0..ns { for j in 0..nr { cc[i * nr + j] = uc[i * nr + j] * v[j] / s[i]; } } }
        if !fc.is_empty() { for i in 0..nr { for j in 0..nr { fc[i * nr + j] = uf[i * nr + j] * v[j] / v[i]; } } }
        if !el.is_empty() { for i in 0..nr { for j in 0..ns { el[i * ns + j] = e[i * ns + j] * s[j] / v[i]; } } }
        true
    }

    /// LU factors of the moiety-reduced Jacobian built from exact rate derivatives `d` (d v / d [x | params],
    /// nv x (nx + np), as crate::sens::RateDerivs gives them) at a steady state. None if singular.
    pub fn reduced_lu(&self, d: &[f64]) -> Option<ReducedLu> {
        let (nx, ni) = (self.nx, self.ni());
        let nz = nx + self.pnames.len();
        let pos = self.cons_pos();
        let mut jr = vec![0.0; ni * ni];
        for &(i, j, c) in &self.nz {
            let Some((true, a)) = pos[i as usize] else { continue };
            for (k, &e) in d[j as usize * nz..j as usize * nz + nx].iter().enumerate() {
                if e == 0.0 { continue; }
                match pos[k] {
                    Some((true, b)) => jr[a * ni + b] += c * e,
                    Some((false, q)) => for &(b, l) in &self.lc[q] { jr[a * ni + b as usize] += c * e * l },
                    None => {}
                }
            }
        }
        let mut piv = vec![0; ni];
        lu(&mut jr, ni, &mut piv, 1e-15).then_some(ReducedLu { lu: jr, piv })
    }

    /// d state / d params[k] (nx) at the steady state `f` and `d` belong to, exact (implicit function theorem,
    /// conserved totals fixed): J_red s_ind = -(df/dp_k)_ind, s_dep = Lc s_ind.
    pub fn steady_response(&self, f: &ReducedLu, d: &[f64], k: usize) -> Vec<f64> {
        let (nx, ni) = (self.nx, self.ni());
        let nz = nx + self.pnames.len();
        let pos = self.cons_pos();
        let mut b = vec![0.0; ni];
        for &(i, j, c) in &self.nz {
            if let Some((true, a)) = pos[i as usize] { b[a] -= c * d[j as usize * nz + nx + k]; }
        }
        lu_solve(&f.lu, ni, &f.piv, &mut b, 1);
        let mut s = vec![0.0; nx];
        for (a, &i) in self.indep.iter().enumerate() { s[i] = b[a]; }
        for (q, &i) in self.dep.iter().enumerate() { s[i] = self.lc[q].iter().map(|&(c, l)| l * b[c as usize]).sum(); }
        s
    }

    /// Per state: (true, index among the independent states) or (false, index among the dependent ones).
    fn cons_pos(&self) -> Vec<Option<(bool, usize)>> {
        let mut pos = vec![None; self.nx];
        for (b, &i) in self.indep.iter().enumerate() { pos[i] = Some((true, b)); }
        for (q, &i) in self.dep.iter().enumerate() { pos[i] = Some((false, q)); }
        pos
    }

    /// d v_reactions / d state (nr x nx).
    pub fn elasticity_into(&self, w: &Work, e: &mut [f64]) {
        e.fill(0.0);
        for (q, &(j, kk)) in self.jac.iter().enumerate() {
            if (j as usize) < self.nr { e[j as usize * self.nx + kk as usize] = w.ev[q]; }
        }
    }
}
