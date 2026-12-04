//! rrc_bif.h: bifurcation analysis (roadrunner_nitro::rr::RoadRunner::bifurcation) through the C API. Handles are
//! boxed Rust values; errors go to getLastError and no panic crosses the FFI boundary (api::run).
use crate::api::{inst, run, st};
use crate::types::*;
use libc::{c_char, c_int, c_void};
use roadrunner_nitro::rr::{BifDiagram, BifOptions, CycleSettings, DiagramSettings, RoadRunner};
use std::ptr::null_mut;

type R<T> = Result<T, String>;

pub type BifOptionsHandle = *mut c_void;
pub type BifResultHandle = *mut c_void;

/// Every run's settings in one handle: continuation, periodic orbits, automatic diagram.
#[derive(Clone, Default)]
struct Opts { o: BifOptions, c: CycleSettings, d: DiagramSettings }

unsafe fn opts<'a>(h: BifOptionsHandle) -> R<&'a mut Opts> { (h as *mut Opts).as_mut().ok_or_else(|| "NULL options handle".to_string()) }
unsafe fn res<'a>(h: BifResultHandle) -> R<&'a BifDiagram> { (h as *const BifDiagram).as_ref().ok_or_else(|| "NULL bifurcation result handle".to_string()) }

fn index(i: c_int, n: usize, what: &str) -> R<usize> {
    if i < 0 || i as usize >= n { return Err(format!("{what} index {i} out of range (0 to {})", n as i64 - 1)); }
    Ok(i as usize)
}

unsafe fn out<T>(p: *mut T, v: T) { if !p.is_null() { p.write(v); } }

#[no_mangle]
pub unsafe extern "C" fn bifGetParameterIds(rr: RRHandle) -> *mut RRStringArray {
    run(null_mut(), || Ok(string_array(&inst(rr)?.rr.bifurcation_parameter_ids()?)))
}

#[no_mangle]
pub extern "C" fn bifCreateOptions() -> BifOptionsHandle {
    run(null_mut(), || Ok(Box::into_raw(Box::new(Opts::default())) as BifOptionsHandle))
}

#[no_mangle]
pub unsafe extern "C" fn bifFreeOptions(o: BifOptionsHandle) -> bool {
    run(false, || { if !o.is_null() { drop(Box::from_raw(o as *mut Opts)); } Ok(true) })
}

const OPTION_NAMES: &str = "direction, switch, maxPoints, initialStep, minStep, maxStep, normalForms, detect, fromSimulation, intervals, \
                            collPoints, settle, search, simulationStep, maxDepth, maxBranches, maxTotalPoints, cycles, maxCycleBranches, \
                            maxCyclePoints, cyclePointsPerBranch, timeLimit";

#[no_mangle]
pub unsafe extern "C" fn bifSetOption(o: BifOptionsHandle, name: *const c_char, value: f64) -> bool {
    run(false, || {
        let Opts { o, c, d } = opts(o)?;
        let name = st(name)?;
        let count = |v: f64| -> R<usize> { if v >= 1.0 && v.fract() == 0.0 { Ok(v as usize) } else { Err(format!("{name}: a whole number >= 1")) } };
        let whole = |v: f64| -> R<usize> { if v >= 0.0 && v.fract() == 0.0 { Ok(v as usize) } else { Err(format!("{name}: a whole number >= 0")) } };
        let step = |v: f64| -> R<f64> { if v > 0.0 && v.is_finite() { Ok(v) } else { Err(format!("{name}: a positive number")) } };
        match name.as_str() {
            "direction" => {
                if ![-1.0, 0.0, 1.0].contains(&value) { return Err("direction: 1 (up), -1 (down) or 0 (both)".into()); }
                o.direction = value as i32;
            }
            "switch" => o.switch = value != 0.0,
            "maxPoints" => o.max_points = Some(count(value)?),
            "initialStep" => o.initial_step = Some(step(value)?),
            "minStep" => o.min_step = Some(step(value)?),
            "maxStep" => o.max_step = Some(step(value)?),
            "normalForms" => o.normal_forms = Some(value != 0.0),
            "detect" => o.detect = Some(value != 0.0),
            // periodic orbits (bifRunCycles, bifRunCycleCurve; the mesh also in bifRunDiagram)
            "fromSimulation" => c.from_simulation = value != 0.0,
            "intervals" => { c.intervals = count(value)?; d.cycle.intervals = c.intervals; }
            "collPoints" => { c.coll_points = count(value)?; d.cycle.coll_points = c.coll_points; }
            "settle" => c.settle = if value >= 0.0 && value.is_finite() { value } else { return Err("settle: a number >= 0".into()) },
            "search" => c.search = step(value)?,
            "simulationStep" => c.step = step(value)?,
            // the automatic diagram (bifRunDiagram)
            "maxDepth" => d.max_depth = whole(value)?,
            "maxBranches" => d.max_branches = Some(count(value)?),
            "maxTotalPoints" => d.max_total_points = Some(count(value)?),
            "cycles" => d.cycles = value != 0.0,
            "maxCycleBranches" => d.max_cycle_branches = Some(whole(value)?),
            "maxCyclePoints" => d.max_cycle_points = Some(count(value)?),
            "cyclePointsPerBranch" => d.cycle_points_per_branch = count(value)?,
            "timeLimit" => d.time_limit = Some(step(value)?),
            _ => return Err(format!("unknown option '{name}' ({OPTION_NAMES})")),
        }
        Ok(true)
    })
}

/// A run on the model loaded in `rr` with the settings in `o` (NULL: the defaults), as a result handle.
unsafe fn run_on(rr: RRHandle, o: BifOptionsHandle, f: impl FnOnce(&mut RoadRunner, &Opts) -> R<BifDiagram>) -> BifResultHandle {
    run(null_mut(), || {
        let o = if o.is_null() { Opts::default() } else { opts(o)?.clone() };
        let r = inst(rr)?;
        if !r.rr.is_model_loaded() { return Err("A model needs to be loaded before one can use this method".into()); }
        Ok(Box::into_raw(Box::new(f(&mut r.rr, &o)?)) as BifResultHandle)
    })
}

#[no_mangle]
pub unsafe extern "C" fn bifRun(rr: RRHandle, parameter: *const c_char, lower: f64, upper: f64, o: BifOptionsHandle) -> BifResultHandle {
    run_on(rr, o, |r, x| r.bifurcation(&st(parameter)?, lower, upper, &x.o))
}

#[no_mangle]
pub unsafe extern "C" fn bifRunCurve(rr: RRHandle, parameter: *const c_char, second: *const c_char, lower: f64, upper: f64,
                                     kind: *const c_char, o: BifOptionsHandle) -> BifResultHandle {
    run_on(rr, o, |r, x| r.bifurcation_curve(&st(parameter)?, &st(second)?, lower, upper, &st(kind)?, &x.o))
}

#[no_mangle]
pub unsafe extern "C" fn bifRunCycles(rr: RRHandle, parameter: *const c_char, lower: f64, upper: f64, o: BifOptionsHandle) -> BifResultHandle {
    run_on(rr, o, |r, x| r.bifurcation_cycles(&st(parameter)?, lower, upper, &x.o, &x.c))
}

#[no_mangle]
pub unsafe extern "C" fn bifRunCycleCurve(rr: RRHandle, parameter: *const c_char, second: *const c_char, lower: f64, upper: f64,
                                          kind: *const c_char, o: BifOptionsHandle) -> BifResultHandle {
    run_on(rr, o, |r, x| r.bifurcation_cycle_curve(&st(parameter)?, &st(second)?, lower, upper, &st(kind)?, &x.o, &x.c))
}

#[no_mangle]
pub unsafe extern "C" fn bifRunDiagram(rr: RRHandle, parameter: *const c_char, lower: f64, upper: f64, o: BifOptionsHandle) -> BifResultHandle {
    run_on(rr, o, |r, x| r.bifurcation_diagram(&st(parameter)?, lower, upper, &x.o, &x.d))
}

#[no_mangle]
pub unsafe extern "C" fn bifFreeResult(r: BifResultHandle) -> bool {
    run(false, || { if !r.is_null() { drop(Box::from_raw(r as *mut BifDiagram)); } Ok(true) })
}

#[no_mangle]
pub unsafe extern "C" fn bifGetExitCode(r: BifResultHandle) -> c_int { run(-1, || Ok(res(r)?.exit_code)) }

#[no_mangle]
pub unsafe extern "C" fn bifGetMessage(r: BifResultHandle) -> *mut c_char { run(null_mut(), || Ok(text(&res(r)?.message))) }

#[no_mangle]
pub unsafe extern "C" fn bifGetJSON(r: BifResultHandle) -> *mut c_char { run(null_mut(), || Ok(text(res(r)?.json()))) }

#[no_mangle]
pub unsafe extern "C" fn bifGetStateIds(r: BifResultHandle) -> *mut RRStringArray { run(null_mut(), || Ok(string_array(&res(r)?.state_ids))) }

#[no_mangle]
pub unsafe extern "C" fn bifGetSwitchFailures(r: BifResultHandle) -> *mut RRStringArray {
    run(null_mut(), || Ok(string_array(&res(r)?.switch_failures)))
}

#[no_mangle]
pub unsafe extern "C" fn bifGetNumBranches(r: BifResultHandle) -> c_int { run(-1, || Ok(res(r)?.branches.len() as c_int)) }

/// The column ids of a branch's matrix (bifGetBranch).
fn columns(d: &BifDiagram, b: usize) -> Vec<String> {
    let mut c = d.parameters.clone();
    if d.branches[b].kind == "cycle" {
        c.push("period".into());
        c.extend(d.independent_ids.iter().map(|s| format!("min({s})")));
        c.extend(d.independent_ids.iter().map(|s| format!("max({s})")));
    } else {
        c.extend(d.state_ids.iter().cloned());
        c.push("unstable".into());
    }
    c
}

#[no_mangle]
pub unsafe extern "C" fn bifGetBranchColumnIds(r: BifResultHandle, branch: c_int) -> *mut RRStringArray {
    run(null_mut(), || { let d = res(r)?; Ok(string_array(&columns(d, index(branch, d.branches.len(), "branch")?))) })
}

#[no_mangle]
pub unsafe extern "C" fn bifGetBranchType(r: BifResultHandle, branch: c_int) -> *mut c_char {
    run(null_mut(), || { let d = res(r)?; Ok(text(&d.branches[index(branch, d.branches.len(), "branch")?].kind)) })
}

#[no_mangle]
pub unsafe extern "C" fn bifGetBranch(r: BifResultHandle, branch: c_int) -> *mut RRDoubleMatrix {
    run(null_mut(), || {
        let d = res(r)?;
        let k = index(branch, d.branches.len(), "branch")?;
        let b = &d.branches[k];
        let (np, n, ni) = (b.parameter.len(), d.state_ids.len(), d.independent_ids.len());
        let nc = columns(d, k).len();
        let mut data = Vec::with_capacity(np * nc);
        for p in 0..np {
            data.push(b.parameter[p]);
            if !b.parameter2.is_empty() { data.push(b.parameter2[p]); }
            if b.kind == "cycle" {
                data.push(b.period[p]);
                data.extend_from_slice(&b.state_min[p * ni..(p + 1) * ni]);
                data.extend_from_slice(&b.state_max[p * ni..(p + 1) * ni]);
            } else {
                data.extend_from_slice(&b.states[p * n..(p + 1) * n]);
                data.push(b.unstable[p] as f64);
            }
        }
        Ok(matrix(np, nc, &data))
    })
}

#[no_mangle]
pub unsafe extern "C" fn bifGetActiveParameterIds(r: BifResultHandle) -> *mut RRStringArray {
    run(null_mut(), || Ok(string_array(&res(r)?.parameters)))
}

#[no_mangle]
pub unsafe extern "C" fn bifGetBifurcationParameterValues(r: BifResultHandle, k: c_int) -> *mut RRVector {
    run(null_mut(), || {
        let d = res(r)?;
        let b = &d.bifurcations[index(k, d.bifurcations.len(), "bifurcation")?];
        Ok(vector(&std::iter::once(b.parameter).chain(b.parameter2).collect::<Vec<_>>()))
    })
}

#[no_mangle]
pub unsafe extern "C" fn bifGetBifurcationPeriod(r: BifResultHandle, k: c_int, period: *mut f64) -> bool {
    run(false, || {
        let d = res(r)?;
        let b = &d.bifurcations[index(k, d.bifurcations.len(), "bifurcation")?];
        match b.period {
            Some(t) => { out(period, t); Ok(true) }
            None => Err(format!("this {} is not on a periodic orbit: it has no period", b.kind)),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn bifGetBranchInfo(r: BifResultHandle, branch: c_int, parent: *mut c_int, origin: *mut c_int) -> *mut c_char {
    run(null_mut(), || {
        let d = res(r)?;
        let b = &d.branches[index(branch, d.branches.len(), "branch")?];
        out(parent, b.parent.map_or(-1, |p| p as c_int));
        out(origin, b.origin.map_or(-1, |p| p as c_int));
        Ok(text(&b.termination))
    })
}

#[no_mangle]
pub unsafe extern "C" fn bifGetNumBifurcations(r: BifResultHandle) -> c_int { run(-1, || Ok(res(r)?.bifurcations.len() as c_int)) }

#[no_mangle]
pub unsafe extern "C" fn bifGetBifurcation(r: BifResultHandle, k: c_int, value: *mut f64, branch: *mut c_int) -> *mut c_char {
    run(null_mut(), || {
        let d = res(r)?;
        let b = &d.bifurcations[index(k, d.bifurcations.len(), "bifurcation")?];
        out(value, b.parameter);
        out(branch, b.branch as c_int);
        Ok(text(&b.kind))
    })
}

#[no_mangle]
pub unsafe extern "C" fn bifGetBifurcationState(r: BifResultHandle, k: c_int) -> *mut RRVector {
    run(null_mut(), || {
        let d = res(r)?;
        Ok(vector(&d.bifurcations[index(k, d.bifurcations.len(), "bifurcation")?].states))
    })
}

#[no_mangle]
pub unsafe extern "C" fn bifGetBifurcationClassification(r: BifResultHandle, k: c_int) -> *mut c_char {
    run(null_mut(), || {
        let d = res(r)?;
        Ok(text(&d.bifurcations[index(k, d.bifurcations.len(), "bifurcation")?].classification))
    })
}

#[no_mangle]
pub unsafe extern "C" fn bifGetBifurcationCoefficient(r: BifResultHandle, k: c_int, name: *const c_char, value: *mut f64) -> bool {
    run(false, || {
        let d = res(r)?;
        let b = &d.bifurcations[index(k, d.bifurcations.len(), "bifurcation")?];
        let name = st(name)?;
        match b.coefficients.iter().find(|c| c.0 == name) {
            Some(c) => { out(value, c.1); Ok(true) }
            None => Err(format!("no coefficient '{name}' at this {} (it has: {})", b.kind,
                                b.coefficients.iter().map(|c| c.0.as_str()).collect::<Vec<_>>().join(", "))),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{createRRInstance, freeRRInstance, getLastError, loadSBML, getValue};
    use crate::utilities::{freeMatrix, freeStringArray, freeText, freeVector};
    use std::ffi::{CStr, CString};

    fn c(s: &str) -> CString { CString::new(s).unwrap() }
    unsafe fn s_of(p: *mut c_char) -> String { let s = CStr::from_ptr(p).to_str().unwrap().to_string(); freeText(p); s }
    unsafe fn err() -> String { CStr::from_ptr(getLastError()).to_string_lossy().into_owned() }
    unsafe fn strings(a: *mut RRStringArray) -> Vec<String> {
        let v = (0..(*a).Count as usize).map(|i| CStr::from_ptr(*(*a).String.add(i)).to_str().unwrap().to_string()).collect();
        freeStringArray(a);
        v
    }

    const BRUSSELATOR: &str = "J0: -> X; A\n J1: X -> Y; B*X\n J2: 2X + Y -> 3X; X^2*Y\n J3: X -> ; X\n A = 1; B = 1.2; X = 1; Y = 1.2";
    const PP2: &str = "J0: -> fish; p2*fish*(1 - fish) - fish*sharks - p1*(1 - exp(-p3*fish))
        J1: -> sharks; -sharks + p4*fish*sharks
        p1 = 0; p2 = 3; p3 = 5; p4 = 3; fish = 0; sharks = 0";

    unsafe fn load(ant: &str) -> RRHandle {
        let rr = createRRInstance();
        let sbml = antimony::sbml::write_sbml(&antimony::parse(ant).document);
        assert!(loadSBML(rr, c(&sbml).as_ptr()), "{}", err());
        rr
    }

    #[test]
    fn brusselator_through_c() {
        unsafe {
            let rr = load(BRUSSELATOR);
            assert_eq!(strings(bifGetParameterIds(rr)), ["A", "B"]);
            let r = bifRun(rr, c("B").as_ptr(), 1.0, 4.0, null_mut());
            assert!(!r.is_null(), "{}", err());
            assert_eq!(bifGetExitCode(r), 1);
            assert_eq!(strings(bifGetStateIds(r)), ["X", "Y"]);
            assert_eq!(bifGetNumBifurcations(r), 1);
            let (mut v, mut br) = (0.0, -1);
            assert_eq!(s_of(bifGetBifurcation(r, 0, &mut v, &mut br)), "Hopf");
            assert!((v - 2.0).abs() < 1e-8 && br >= 0);
            let mut l1 = 0.0;
            assert!(bifGetBifurcationCoefficient(r, 0, c("l1").as_ptr(), &mut l1));
            assert!((l1 + 0.5).abs() < 1e-4);
            assert!(!bifGetBifurcationCoefficient(r, 0, c("a").as_ptr(), &mut l1));
            assert!(err().contains("omega"), "{}", err());
            assert_eq!(s_of(bifGetBifurcationClassification(r, 0)), "supercritical");
            let st = bifGetBifurcationState(r, 0);
            assert!(((*(*st).Data.add(1)) - 2.0).abs() < 1e-7);
            freeVector(st);
            assert_eq!(bifGetNumBranches(r), 2);
            for b in 0..2 {
                let m = bifGetBranch(r, b);
                let (nr, nc) = ((*m).RSize as usize, (*m).CSize as usize);
                assert_eq!(nc, 4);
                let d = std::slice::from_raw_parts((*m).Data, nr * nc);
                for p in 0..nr {
                    let (bb, y, unst) = (d[p * 4], d[p * 4 + 2], d[p * 4 + 3]);
                    assert!((y - bb).abs() < 1e-9, "Y = B");
                    if bb < 1.99 { assert_eq!(unst, 0.0); }
                    if bb > 2.01 { assert_eq!(unst, 2.0); }
                }
                freeMatrix(m);
                let (mut parent, mut origin) = (0, 0);
                assert_eq!(s_of(bifGetBranchInfo(r, b, &mut parent, &mut origin)), "parameterBound");
                assert_eq!((parent, origin), (-1, -1));
            }
            assert!(bifGetBranch(r, 2).is_null() && err().contains("out of range"));
            assert!(s_of(bifGetJSON(r)).contains("bifurcata/"));
            assert!(bifFreeResult(r));
            // the model is unchanged
            let mut b = 0.0;
            assert!(getValue(rr, c("B").as_ptr(), &mut b));
            assert_eq!(b, 1.2);
            assert!(bifRun(rr, c("B").as_ptr(), 2.0, 4.0, null_mut()).is_null());
            assert!(err().contains("outside the range"), "{}", err());
            freeRRInstance(rr);
        }
    }

    #[test]
    fn options_and_switching() {
        unsafe {
            let rr = load(PP2);
            let o = bifCreateOptions();
            for (k, v) in [("switch", 1.0), ("initialStep", 0.01), ("maxStep", 0.02), ("maxPoints", 600.0)] {
                assert!(bifSetOption(o, c(k).as_ptr(), v), "{}", err());
            }
            assert!(!bifSetOption(o, c("maxPoints").as_ptr(), 0.5));
            assert!(!bifSetOption(o, c("nope").as_ptr(), 1.0) && err().contains("unknown option"));
            let r = bifRun(rr, c("p1").as_ptr(), 0.0, 1.0, o);
            assert!(!r.is_null(), "{}", err());
            assert_eq!(strings(bifGetSwitchFailures(r)).len(), 0);
            let mut children = 0;
            for b in 0..bifGetNumBranches(r) {
                let (mut parent, mut origin) = (0, 0);
                freeText(bifGetBranchInfo(r, b, &mut parent, &mut origin));
                if parent >= 0 {
                    children += 1;
                    let (mut v, mut br) = (0.0, 0);
                    assert_eq!(s_of(bifGetBifurcation(r, origin, &mut v, &mut br)), "BranchPoint");
                    assert_eq!(br, parent);
                }
            }
            assert!(children >= 2);
            let exact = (2.0 / 3.0) / (1.0 - (-5.0f64 / 3.0).exp());
            let found = (0..bifGetNumBifurcations(r)).any(|k| {
                let (mut v, mut br) = (0.0, 0);
                s_of(bifGetBifurcation(r, k, &mut v, &mut br)) == "BranchPoint" && (v - exact).abs() < 1e-8
            });
            assert!(found, "the fish-only branch point");
            bifFreeResult(r);
            bifFreeOptions(o);
            freeRRInstance(rr);
        }
    }

    unsafe fn mat(m: *mut RRDoubleMatrix) -> (usize, usize, Vec<f64>) {
        let (nr, nc) = ((*m).RSize as usize, (*m).CSize as usize);
        let v = std::slice::from_raw_parts((*m).Data, nr * nc).to_vec();
        freeMatrix(m);
        (nr, nc, v)
    }

    #[test]
    fn hopf_curve_through_c() {
        unsafe {
            // the Brusselator's Hopf points lie on B = 1 + A^2
            let rr = load(BRUSSELATOR);
            let o = bifCreateOptions();
            assert!(bifSetOption(o, c("maxPoints").as_ptr(), 60.0), "{}", err());
            let r = bifRunCurve(rr, c("B").as_ptr(), c("A").as_ptr(), 1.0, 4.0, c("hopf").as_ptr(), o);
            assert!(!r.is_null(), "{}", err());
            assert_eq!(strings(bifGetActiveParameterIds(r)), ["B", "A"]);
            assert_eq!(strings(bifGetBranchColumnIds(r, 0)), ["B", "A", "X", "Y", "unstable"]);
            assert_eq!(s_of(bifGetBranchType(r, 0)), "equilibrium");
            let mut pts = 0;
            for b in 0..bifGetNumBranches(r) {
                let (nr, nc, d) = mat(bifGetBranch(r, b));
                for p in 0..nr {
                    let (bb, a) = (d[p * nc], d[p * nc + 1]);
                    assert!((bb - 1.0 - a * a).abs() < 1e-7, "B = 1 + A^2 at A = {a}: B = {bb}");
                    pts += 1;
                }
            }
            assert!(pts > 20, "{pts} points");
            assert!(bifRunCurve(rr, c("B").as_ptr(), c("A").as_ptr(), 1.0, 4.0, c("cusp").as_ptr(), o).is_null());
            assert!(err().contains("'fold' or 'hopf'"), "{}", err());
            bifFreeResult(r);
            bifFreeOptions(o);
            freeRRInstance(rr);
        }
    }

    #[test]
    fn cycles_through_c() {
        unsafe {
            // MatCont's adaptive control: period doublings at alpha = +-0.6303020, period 6.364071
            let rr = load("J0: -> x; y\n J1: -> y; z\n J2: -> z; -alpha*z - beta*y - x + x^2\n alpha = -10; beta = 1; x = 0; y = 0; z = 0");
            let r = bifRunCycles(rr, c("alpha").as_ptr(), -12.0, 1.5, null_mut());
            assert!(!r.is_null(), "{}", err());
            assert_eq!(s_of(bifGetBranchType(r, 0)), "cycle");
            assert_eq!(strings(bifGetBranchColumnIds(r, 0)), ["alpha", "period", "min(x)", "min(y)", "min(z)", "max(x)", "max(y)", "max(z)"]);
            let (nr, nc, d) = mat(bifGetBranch(r, 0));
            assert!(nr > 20 && nc == 8);
            assert!((d[0] - 1.0).abs() < 1e-6 && (d[1] - 2.0 * std::f64::consts::PI).abs() < 1e-3, "starts at the Hopf point, period 2 pi");
            assert_eq!(bifGetNumBifurcations(r), 2);
            for k in 0..2 {
                let (mut v, mut br, mut t) = (0.0, 0, 0.0);
                assert_eq!(s_of(bifGetBifurcation(r, k, &mut v, &mut br)), "PeriodDoubling");
                assert!((v.abs() - 0.6303020).abs() < 1e-7, "alpha = {v}");
                assert!(bifGetBifurcationPeriod(r, k, &mut t));
                assert!(((t - 6.364071) / 6.364071).abs() < 1e-6, "period {t}");
                let pv = bifGetBifurcationParameterValues(r, k);
                assert_eq!((*pv).Count, 1);
                freeVector(pv);
            }
            bifFreeResult(r);
            // a steady-state point has no period
            let r = bifRun(rr, c("alpha").as_ptr(), -12.0, 1.5, null_mut());
            let mut t = 0.0;
            assert!(!bifGetBifurcationPeriod(r, 0, &mut t) && err().contains("no period"), "{}", err());
            bifFreeResult(r);
            freeRRInstance(rr);
        }
    }

    #[test]
    fn diagram_through_c() {
        unsafe {
            let rr = load(PP2);
            let o = bifCreateOptions();
            for (k, v) in [("initialStep", 0.01), ("maxStep", 0.02), ("maxPoints", 600.0), ("maxDepth", 3.0), ("cycles", 1.0)] {
                assert!(bifSetOption(o, c(k).as_ptr(), v), "{k}: {}", err());
            }
            assert!(!bifSetOption(o, c("maxDepth").as_ptr(), -1.0));
            let r = bifRunDiagram(rr, c("p1").as_ptr(), 0.0, 1.0, o);
            assert!(!r.is_null(), "{}", err());
            let kinds: Vec<(String, f64)> = (0..bifGetNumBifurcations(r)).map(|k| {
                let (mut v, mut b) = (0.0, 0);
                (s_of(bifGetBifurcation(r, k, &mut v, &mut b)), v)
            }).collect();
            assert!(kinds.iter().any(|(k, v)| k == "Hopf" && (v - 0.671593847479).abs() < 1e-8), "{kinds:?}");
            assert!(kinds.iter().any(|(k, v)| k == "BranchPoint" && (v - 0.821904345374).abs() < 1e-8), "{kinds:?}");
            assert!((0..bifGetNumBranches(r)).any(|b| s_of(bifGetBranchType(r, b)) == "cycle"), "the orbits from the Hopf point");
            bifFreeResult(r);
            bifFreeOptions(o);
            freeRRInstance(rr);
        }
    }
}
