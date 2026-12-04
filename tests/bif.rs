//! Bifurcation analysis through roadrunner_nitro's engine (src/rr/bif.rs): models from Antimony reach the closed
//! forms and published values bifurcata itself is checked against (crates/bifurcata; its PP2 and Lab 2 tests, which
//! need websim's model crate, are carried out here on our models instead).

use roadrunner_nitro::rr::{BifDiagram, BifOptions, RoadRunner};

fn load(ant: &str) -> RoadRunner {
    let sbml = antimony::sbml::write_sbml(&antimony::parse(ant).document);
    let mut r = RoadRunner::new();
    r.load_sbml(&sbml, None).unwrap();
    r
}

fn found<'a>(d: &'a BifDiagram, kind: &str) -> Vec<&'a roadrunner_nitro::rr::BifPoint> {
    d.bifurcations.iter().filter(|b| b.kind == kind).collect()
}

fn close(actual: f64, expected: f64, tol: f64, what: &str) {
    assert!((actual - expected).abs() <= tol, "{what}: got {actual:.12}, expected {expected:.12} (tolerance {tol:e})");
}

fn coef(b: &roadrunner_nitro::rr::BifPoint, k: &str) -> f64 {
    b.coefficients.iter().find(|c| c.0 == k).unwrap_or_else(|| panic!("no {k} in {:?}", b.coefficients)).1
}

const BRUSSELATOR: &str = "
    J0: -> X; A
    J1: X -> Y; B*X
    J2: 2X + Y -> 3X; X^2*Y
    J3: X -> ; X
    A = 1; B = 1.2; X = 1; Y = 1.2";

/// The Brusselator's Hopf at B = 1 + A^2 = 2 with omega = A = 1 and l1 = -1/2 (supercritical).
#[test]
fn brusselator_hopf() {
    let mut r = load(BRUSSELATOR);
    let d = r.bifurcation("B", 1.0, 4.0, &BifOptions::default()).unwrap();
    let h = found(&d, "Hopf");
    assert_eq!(h.len(), 1, "one Hopf: {:?}", d.bifurcations);
    close(h[0].parameter, 2.0, 1e-8, "Hopf at B = 2");
    close(coef(h[0], "omega"), 1.0, 1e-7, "omega = A");
    close(coef(h[0], "l1"), -0.5, 1e-4, "l1 = -1/2");
    assert_eq!(h[0].classification, "supercritical");
    // stable below the Hopf, one unstable pair above it
    let b = d.branches.iter().find(|b| b.parameter.iter().any(|&p| p > 3.0)).unwrap();
    for (p, &u) in b.parameter.iter().zip(&b.unstable) {
        if *p < 1.99 { assert_eq!(u, 0, "stable at B = {p}"); }
        if *p > 2.01 { assert_eq!(u, 2, "two unstable directions at B = {p}"); }
    }
    // the model's values are left as they were
    assert_eq!(r.get_value("B").unwrap(), 1.2);
    assert_eq!(r.get_value("X").unwrap(), 1.0);
}

/// Selkov: Hopf at v0 = k^(3/2), omega = k; l1 = -0.2777777 (the Delphi baseline, libRoadRunner elasticities).
#[test]
fn selkov_hopf() {
    let mut r = load("
        J0: -> S; v0
        J1: S -> P; S*P^2
        J2: P -> ; k*P
        v0 = 0.05; k = 0.6; S = 1; P = 0.1");
    let d = r.bifurcation("v0", 0.02, 1.2, &BifOptions::default()).unwrap();
    let h = found(&d, "Hopf");
    assert_eq!(h.len(), 1, "one Hopf: {:?}", d.bifurcations);
    close(h[0].parameter, 0.6f64.powf(1.5), 1e-8, "Hopf at v0 = k^1.5");
    close(coef(h[0], "omega"), 0.6, 1e-6, "omega = k");
    close(coef(h[0], "l1"), -0.2777777, 1e-5, "l1");
}

/// du/dt = lam + (u - 2) - (u - 2)^3: an S-shaped curve with folds at lam = -+2/(3 sqrt 3), followed round both.
#[test]
fn cubic_folds() {
    let mut r = load("
        J0: -> u; lam + (u - 2) - (u - 2)^3
        lam = -1; u = 0.7");
    let d = r.bifurcation("lam", -1.5, 1.5, &BifOptions::default()).unwrap();
    let mut lp: Vec<f64> = found(&d, "Fold").iter().map(|b| b.parameter).collect();
    lp.sort_by(f64::total_cmp);
    assert_eq!(lp.len(), 2, "two folds: {:?}", d.bifurcations);
    let x = 2.0 / (3.0 * 3f64.sqrt());
    close(lp[0], -x, 1e-8, "lower fold");
    close(lp[1], x, 1e-8, "upper fold");
    for b in found(&d, "Fold") { assert!(coef(b, "a").abs() > 0.1, "a genuine fold (a = {})", coef(b, "a")); }
}

const PP2: &str = "
    J0: -> fish;   p2*fish*(1 - fish) - fish*sharks - p1*(1 - exp(-p3*fish))
    J1: -> sharks; -sharks + p4*fish*sharks
    p1 = 0; p2 = 3; p3 = 5; p4 = 3";

/// AUTO's PP2 demo by switching, as AUTO does: from the trivial branch (BP at p1 = 0.6, a neutral saddle at 0.4, not
/// a Hopf) onto the fish-only branch, whose branch point and fold have closed forms.
#[test]
fn pp2_by_switching() {
    let mut r = load(&format!("{PP2}\n fish = 0; sharks = 0"));
    let o = BifOptions { switch: true, initial_step: Some(0.01), max_step: Some(0.02), max_points: Some(600), ..Default::default() };
    let d = r.bifurcation("p1", 0.0, 1.0, &o).unwrap();
    assert!(d.switch_failures.is_empty(), "{:?}", d.switch_failures);
    let ns = found(&d, "NeutralSaddle");
    assert!(ns.iter().any(|b| (b.parameter - 0.4).abs() < 1e-8), "neutral saddle at 0.4: {:?}", d.bifurcations);
    assert!(found(&d, "Hopf").is_empty(), "no Hopf on the trivial and fish-only branches");
    let bp: Vec<f64> = found(&d, "BranchPoint").iter().map(|b| b.parameter).collect();
    assert!(bp.iter().any(|&p| (p - 0.6).abs() < 1e-8), "BP at p2/p3: {bp:?}");
    let exact = (2.0 / 3.0) / (1.0 - (-5.0f64 / 3.0).exp());
    assert!(bp.iter().any(|&p| (p - exact).abs() < 1e-8), "BP at (2/3)/(1 - e^(-5/3)) = {exact}: {bp:?}");
    let lp: Vec<f64> = found(&d, "Fold").iter().map(|b| b.parameter).collect();
    assert!(lp.iter().any(|&p| (p - 0.832929322234).abs() < 1e-8), "the fold: {lp:?}");
    assert!(d.branches.iter().any(|b| b.parent.is_some()), "switched branches are children");
}

/// PP2's coexistence branch: the Hopf at p1 = 0.671593847479, omega = 0.604782221942, fish pinned at 1/p4.
#[test]
fn pp2_coexistence_hopf() {
    let mut r = load(&format!("{PP2}\n fish = 0.3333333333333333; sharks = 2"));
    let o = BifOptions { initial_step: Some(0.01), max_step: Some(0.02), max_points: Some(600), ..Default::default() };
    let d = r.bifurcation("p1", 0.0, 1.0, &o).unwrap();
    let h = found(&d, "Hopf");
    assert_eq!(h.len(), 1, "{:?}", d.bifurcations);
    close(h[0].parameter, 0.671593847479, 1e-8, "the Hopf");
    close(coef(h[0], "omega"), 0.604782221942, 1e-7, "omega");
    let fish = d.state_ids.iter().position(|s| s == "fish").unwrap();
    close(h[0].states[fish], 1.0 / 3.0, 1e-9, "fish at 1/p4");
}

/// MatCont's Lab 2: the branch point at d = -c (r^2 a^2 + b^2)/(r a) on the prey-free branch, to eight figures at
/// the default maximum step. Newton from the model's initial values finds the predator-free saddle (1, 0); a
/// simulation first puts the start on the attracting coexistence branch, as websim's solver does.
#[test]
fn lab2_branch_point() {
    let mut r = load("
        J0: -> x; r*x*(1-x)-x*y /(x+a)
        J1: -> y; -c*y+x*y /(x+a)-d*y^2/(y^2+b^2)
        r = 2; a = 0.6; b = 0.25; c = 0.25; d = 0.1; x = 1.2; y = 1");
    r.end = 500.0;
    r.simulate().unwrap();
    let dg = r.bifurcation("d", -1.0, 1.0, &BifOptions::default()).unwrap();
    let bp = found(&dg, "BranchPoint");
    assert_eq!(bp.len(), 1, "{:?}", dg.bifurcations);
    let (rr, a, b, c) = (2.0, 0.6, 0.25, 0.25);
    close(bp[0].parameter, -c * (rr * rr * a * a + b * b) / (rr * a), 1e-8, "BP");
}

const CYCLE: &str = "
    J0: S1 -> S2; k1*S1
    J1: S2 -> S1; k2*S2
    k1 = 1; k2 = 3; S1 = 3; S2 = 1";

/// A conserved total as the parameter: the moiety S1 + S2 = T, with S1 = k2 T/(k1 + k2) along the branch, and the
/// start value of _CSUM0 equal to libroadrunner's.
#[test]
fn conserved_total() {
    let mut r = load(CYCLE);
    assert!(r.bifurcation_parameter_ids().unwrap().contains(&"_CSUM0".to_string()));
    let d = r.bifurcation("_CSUM0", 1.0, 10.0, &BifOptions::default()).unwrap();
    let (i1, i2) = (d.state_ids.iter().position(|s| s == "S1").unwrap(), d.state_ids.iter().position(|s| s == "S2").unwrap());
    let n = d.state_ids.len();
    let mut seen = (f64::INFINITY, f64::NEG_INFINITY);
    for b in &d.branches {
        for (p, t) in b.parameter.iter().enumerate() {
            let (s1, s2) = (b.states[p * n + i1], b.states[p * n + i2]);
            close(s1 + s2, *t, 1e-9, "S1 + S2 = T");
            close(s1, 3.0 * t / 4.0, 1e-9, "S1 = k2 T / (k1 + k2)");
            seen = (seen.0.min(*t), seen.1.max(*t));
        }
    }
    // the last point of each direction is the first past the bound
    assert!(seen.0 <= 1.0 && seen.0 > 0.8, "down to the lower bound ({})", seen.0);
    assert!(seen.1 >= 10.0 && seen.1 < 10.5, "up to the upper bound ({})", seen.1);
    r.set_conservation_laws(true).unwrap();
    close(r.get_value("_CSUM0").unwrap(), 4.0, 1e-12, "libroadrunner's total");
}

/// A total in a compartment of volume 2: libroadrunner's totals are amounts.
#[test]
fn conserved_total_amounts() {
    let mut r = load("compartment c = 2; S1 in c; S2 in c\n J0: S1 -> S2; c*k1*S1\n J1: S2 -> S1; c*k2*S2\n k1 = 1; k2 = 3; S1 = 3; S2 = 1");
    let d = r.bifurcation("_CSUM0", 2.0, 20.0, &BifOptions::default()).unwrap();
    let n = d.state_ids.len();
    let i1 = d.state_ids.iter().position(|s| s == "S1").unwrap();
    for b in &d.branches {
        for (p, t) in b.parameter.iter().enumerate() { close(b.states[p * n + i1], 3.0 * t / 4.0 / 2.0, 1e-9, "[S1] = 3/4 T / V"); }
    }
}

/// A constant species that is not a boundary species (as in BioModels' BIOMD0000000033) is a conserved total of
/// its own in libroadrunner, and no state of the engine: that total is not offered, and the others can still be
/// varied (before, all were offered and none could be: "conserved totals cannot be varied in this model").
#[test]
fn conserved_total_beside_a_constant_species() {
    let ant = "const species E; J0: S1 -> S2; k1*S1*E\n J1: S2 -> S1; k2*S2\n k1 = 1; k2 = 3; S1 = 3; S2 = 1; E = 1";
    let sbml = antimony::sbml::write_sbml(&antimony::parse(ant).document);
    let (was, now) = ("boundaryCondition=\"true\" constant=\"false\"", "boundaryCondition=\"false\" constant=\"true\"");
    assert!(sbml.contains(was));
    let mut r = RoadRunner::new();
    r.load_sbml(&sbml.replace(was, now), None).unwrap();
    let ids = r.bifurcation_parameter_ids().unwrap();
    let totals: Vec<&String> = ids.iter().filter(|k| k.starts_with("_CSUM")).collect();
    assert_eq!(totals.len(), 1, "one total can be varied: {ids:?}");
    let d = r.bifurcation(totals[0], 1.0, 10.0, &BifOptions::default()).unwrap();
    let n = d.state_ids.len();
    let (i1, i2) = (d.state_ids.iter().position(|s| s == "S1").unwrap(), d.state_ids.iter().position(|s| s == "S2").unwrap());
    for b in &d.branches {
        for (p, t) in b.parameter.iter().enumerate() { close(b.states[p * n + i1] + b.states[p * n + i2], *t, 1e-9, "S1 + S2 = T"); }
    }
    r.set_conservation_laws(true).unwrap();
    close(r.get_value(totals[0]).unwrap(), 4.0, 1e-12, "libroadrunner's total of the same name");
}

#[test]
fn refusals() {
    let mut r = load(BRUSSELATOR);
    let e = r.bifurcation("nope", 0.0, 1.0, &BifOptions::default()).err().unwrap();
    assert!(e.contains("choose one of") && e.contains('B'), "{e}");
    let e = r.bifurcation("B", 2.0, 4.0, &BifOptions::default()).err().unwrap();
    assert!(e.contains("outside the range"), "{e}");
    let mut r = load("J0: -> S; k*S - S^2\n k = 1; S = 1\n E1: at time > 5: k = 2");
    let e = r.bifurcation("k", 0.0, 2.0, &BifOptions::default()).err().unwrap();
    assert!(e.contains("events"), "{e}");
}

/// Values the continuation cannot run with are refused: before, a NaN or infinite step and an infinite range
/// never returned, and a zero or negative step gave a curve of repeated or backward points.
#[test]
fn absurd_values_are_refused() {
    let mut r = load(BRUSSELATOR);
    let o = |f: fn(&mut BifOptions)| { let mut o = BifOptions::default(); f(&mut o); o };
    for (o, what) in [
        (o(|o| o.initial_step = Some(0.0)), "first step"),
        (o(|o| o.initial_step = Some(-0.1)), "first step"),
        (o(|o| o.max_step = Some(0.0)), "largest step"),
        (o(|o| o.min_step = Some(f64::NAN)), "smallest step"),
        (o(|o| o.max_points = Some(0)), "point limit"),
        (o(|o| o.initial_step = Some(f64::NAN)), "first step"),
        (o(|o| o.initial_step = Some(f64::INFINITY)), "first step"),
    ] {
        let e = r.bifurcation("B", 1.0, 4.0, &o).err().unwrap_or_else(|| panic!("{what}: accepted {o:?}"));
        assert!(e.contains(what), "{e}");
    }
    for (lo, hi) in [(1.0, f64::INFINITY), (f64::NEG_INFINITY, 4.0)] {
        let e = r.bifurcation("B", lo, hi, &BifOptions::default()).err().expect("an infinite range is refused");
        assert!(e.contains("finite"), "{e}");
    }
}

/// The Brusselator with its species counted in thousandths (X = 1000, Y = 1200): a step is measured in the
/// parameter and the states together, so the default steps cover B = 1.1 to 1.3 in 1000 points and no Hopf point.
/// The message names the remedy (before, only "raise the point limit", which would take 30 times the points), and
/// the remedy finds the Hopf point at B = 2.
#[test]
fn large_states_message_names_the_step() {
    let mut r = load("J0: -> X; 1000*A\n J1: X -> Y; B*X\n J2: 2X + Y -> 3X; X^2*Y/1e6\n J3: X -> ; X\n A = 1; B = 1.2; X = 1000; Y = 1200");
    let d = r.bifurcation("B", 1.0, 4.0, &BifOptions::default()).unwrap();
    assert!(found(&d, "Hopf").is_empty() && d.branches.iter().all(|b| b.termination == "maxPoints"));
    assert!(d.message.contains("max_step") && d.message.contains("the states reach 1"), "{}", d.message);
    let o = BifOptions { initial_step: Some(10.0), max_step: Some(100.0), ..Default::default() };
    let d = r.bifurcation("B", 1.0, 4.0, &o).unwrap();
    close(found(&d, "Hopf")[0].parameter, 2.0, 1e-7, "Hopf at B = 2");
}

/// A conversion factor is compiled into the model (setValue refuses it), so varying it changed nothing: it is
/// not offered and not accepted.
#[test]
fn conversion_factor_is_not_a_parameter() {
    let sbml = antimony::sbml::write_sbml(&antimony::parse("J0: -> x; k; J1: x -> ; x; k = 1; cf = 2; x = 0").document);
    assert!(sbml.contains("<model>"));
    let mut r = RoadRunner::new();
    r.load_sbml(&sbml.replace("<model>", "<model conversionFactor=\"cf\">"), None).unwrap();
    assert!(r.set_value("cf", 3.0).is_err(), "the engine holds cf as a conversion factor");
    assert_eq!(r.bifurcation_parameter_ids().unwrap(), ["k"]);
    let e = r.bifurcation("cf", 1.0, 4.0, &BifOptions::default()).err().expect("refused");
    assert!(e.contains("choose one of: k"), "{e}");
}

/// A rate that switches at a time (a piecewise in time has no derivative in time, so the engine's
/// `time_dependent` misses it) is refused like any other time dependence, as the steady-state solver refuses it.
#[test]
fn piecewise_in_time_is_refused() {
    let mut r = load("J0: -> x; k*piecewise(1, time < 10, 3); J1: x -> ; x; k = 1; x = 0");
    let e = r.bifurcation("k", 0.0, 4.0, &BifOptions::default()).err().expect("refused");
    assert!(e.contains("depend on time"), "{e}");
}

#[test]
fn json_round_trip() {
    let mut r = load(BRUSSELATOR);
    let d = r.bifurcation("B", 1.0, 4.0, &BifOptions::default()).unwrap();
    let run = bifurcata::serialise::load_run(d.json()).unwrap();
    assert_eq!(run.total_bifurcations(), d.bifurcations.len());
}


// ---------------------------------------------------------------- curves, periodic orbits, automatic diagrams
// MatCont's printed results (manual, August 2019, for MatCont 7.1) and closed forms, through roadrunner_nitro's
// models: the same targets as bifurcata's own tests (crates/bifurcata/tests/matcont*.rs, cycle_codim2.rs), here on
// the engine's exact Jacobian and its reduced system.

use roadrunner_nitro::rr::{BifPoint, CycleSettings, DiagramSettings};

/// MatCont manual 8.1.5: the catalytic oscillator, z = 1 - x - y - s, written as one net-rate reaction per state (its
/// steady state is found from MatCont's start, which is not one, by integration and Newton).
const CATALYTIC: &str = "
    J0: -> x; 2*q1*z^2 - 2*q5*x^2 - q3*x*y
    J1: -> y; q2*z - q6*y - q3*x*y
    J2: -> s; q4*z - k*q4*s
    z := 1 - x - y - s
    q1 = 2.5; q2 = 2.204678; q3 = 10; q4 = 0.0675; q5 = 1; q6 = 0.1; k = 0.4
    x = 0.001137; y = 0.891483; s = 0.062345";

/// The point of `kind` nearest MatCont's printed (q2, k), checked in every printed component (x, y, s, q2, k).
fn printed<'a>(d: &'a BifDiagram, kind: &str, want: [f64; 5], state_tol: f64) -> &'a BifPoint {
    let p = found(d, kind).into_iter()
        .min_by(|a, b| {
            let dist = |p: &BifPoint| (p.parameter - want[3]).abs() + (p.parameter2.unwrap() - want[4]).abs();
            dist(a).total_cmp(&dist(b))
        })
        .unwrap_or_else(|| panic!("no {kind}: {:?}", d.bifurcations.iter().map(|b| &b.abbreviation).collect::<Vec<_>>()));
    let ix = |s: &str| d.state_ids.iter().position(|x| x == s).unwrap();
    let got = [p.states[ix("x")], p.states[ix("y")], p.states[ix("s")], p.parameter, p.parameter2.unwrap()];
    for c in 0..5 {
        let tol = if c < 3 { state_tol } else { 2e-6 };
        assert!((got[c] - want[c]).abs() <= tol, "{kind}: component {c} is {:.7}, MatCont prints {:.6}; ours {got:?}", got[c], want[c]);
    }
    p
}

fn relative(got: f64, want: f64, tol: f64, what: &str) {
    assert!(((got - want) / want).abs() <= tol, "{what}: {got:.8e} against {want:.6e} (relative tolerance {tol:e})");
}

#[test]
fn catalytic_fold_curve_matches_matcont() {
    // page 72: the fold curve through the first LP in (q2, k): a cusp and two Bogdanov-Takens points
    let mut r = load(CATALYTIC);
    let o = BifOptions { max_step: Some(0.025), max_points: Some(300), ..Default::default() };
    let d = r.bifurcation_curve("q2", "k", 0.8, 2.3, "fold", &o).unwrap();
    assert_eq!(d.parameters, ["q2", "k"]);
    assert_eq!(d.bifurcations.len(), 3, "CP and two BT: {:?}", d.bifurcations.iter().map(|b| &b.abbreviation).collect::<Vec<_>>());
    let cp = printed(&d, "Cusp", [0.035941, 0.352004, 0.451371, 1.006408, 0.355991], 2e-6);
    relative(coef(cp, "c"), 3.627908e-01, 1e-4, "CP: c");
    let bt1 = printed(&d, "BogdanovTakens", [0.115909, 0.315467, 0.288437, 1.417627, 0.971397], 2e-6);
    relative(coef(bt1, "a"), 8.378438e-02, 1e-4, "first BT: a");
    relative(coef(bt1, "b"), 2.136279e+00, 1e-4, "first BT: b");
    let bt2 = printed(&d, "BogdanovTakens", [0.016337, 0.638410, 0.200456, 1.161199, 0.722340], 2e-6);
    relative(coef(bt2, "a"), -4.822577e-02, 1e-4, "second BT: a");
    relative(coef(bt2, "b"), -1.937637e+00, 1e-4, "second BT: b");
    for b in &d.branches { assert_eq!((b.kind.as_str(), b.parameter2.len()), ("equilibrium", b.parameter.len())); }
}

#[test]
fn catalytic_hopf_curve_matches_matcont() {
    // pages 76-77: the Hopf curve through the first H: two Bautin (GH) points and the same two BT points
    let mut r = load(CATALYTIC);
    let o = BifOptions { max_step: Some(0.1), max_points: Some(400), ..Default::default() };
    let d = r.bifurcation_curve("q2", "k", 0.8, 2.3, "hopf", &o).unwrap();
    assert_eq!(d.bifurcations.len(), 4, "two GH and two BT: {:?}", d.bifurcations.iter().map(|b| &b.abbreviation).collect::<Vec<_>>());
    for (x, omega2) in [([0.018022, 0.368238, 0.497968, 0.891319, 0.232487], 0.003324), ([0.064311, 0.211095, 0.554870, 0.924255, 0.305879], 0.003512)] {
        let gh = printed(&d, "Bautin", x, 2e-6);
        assert!((coef(gh, "omega").powi(2) - omega2).abs() <= 5e-7, "GH omega^2 {}", coef(gh, "omega").powi(2));
    }
    let bt1 = printed(&d, "BogdanovTakens", [0.115909, 0.315467, 0.288437, 1.417627, 0.971396], 2e-6);
    relative(coef(bt1, "b"), 2.136280e+00, 1e-4, "first BT, Hopf side: b");
}

#[test]
fn adaptive_control_cycles_match_matcont() {
    // MatCont manual 7.7 / 8.3.5: the cycles from the Hopf point at alpha = 1 carry two period doublings at
    // alpha = +-0.6303020 with period 6.364071, and nothing else
    let mut r = load("
        J0: -> x; y
        J1: -> y; z
        J2: -> z; -alpha*z - beta*y - x + x^2
        alpha = -10; beta = 1; x = 0; y = 0; z = 0");
    let d = r.bifurcation_cycles("alpha", -12.0, 1.5, &BifOptions::default(), &CycleSettings::default()).unwrap();
    assert_eq!(d.bifurcations.len(), 2, "{:?}", d.bifurcations.iter().map(|b| (&b.abbreviation, b.parameter)).collect::<Vec<_>>());
    for at in [0.6303020, -0.6303020] {
        let pd = found(&d, "PeriodDoubling").into_iter().min_by(|a, b| (a.parameter - at).abs().total_cmp(&(b.parameter - at).abs())).unwrap();
        close(pd.parameter, at, 1e-7, "a period doubling's alpha");
        relative(pd.period.unwrap(), 6.364071, 1e-6, "its period");
    }
    let b = &d.branches[0];
    assert_eq!(b.kind, "cycle");
    assert!(b.unstable.iter().all(|&u| u == -1) && b.eigenvalues.is_empty(), "an orbit's stability is not a spectrum");
    let n = d.independent_ids.len();
    assert_eq!((b.period.len(), b.state_min.len(), b.state_max.len()), (b.parameter.len(), b.parameter.len() * n, b.parameter.len() * n));
    close(b.parameter[0], 1.0, 1e-6, "the branch starts at the Hopf point");
    relative(b.period[0], 2.0 * std::f64::consts::PI, 1e-4, "with period 2 pi / omega, omega = 1");
}

#[test]
fn morris_lecar_fold_of_cycles_matches_matcont() {
    // MatCont manual 8.4.4, pages 86-87: the cycles from the first Hopf point (N = 30, m = 4) turn at a fold of
    // cycles at y = 8.456948e-2 with period 4.222012
    let mut r = load("
        minf := (1 + tanh((v + 0.01)/0.15))/2
        winf := (1 + tanh((v - z)/0.145))/2
        tauw := cosh((v - 0.1)/0.29)
        J0: -> v; y - 0.5*(v + 0.5) - 2*w*(v + 0.7) - minf*(v - 1)
        J1: -> w; 1.15*(winf - w)*tauw
        y = 0.11047; z = 0.1; v = 0.047222; w = 0.32564");
    let c = CycleSettings { intervals: 30, ..Default::default() };
    let d = r.bifurcation_cycles("y", -0.1, 0.15, &BifOptions::default(), &c).unwrap();
    let lpc = found(&d, "FoldCycle");
    assert_eq!(d.bifurcations.len(), 1, "{:?}", d.bifurcations.iter().map(|b| (&b.abbreviation, b.parameter)).collect::<Vec<_>>());
    close(lpc[0].parameter, 0.08456948, 5e-9, "the fold of cycles' y");
    relative(lpc[0].period.unwrap(), 4.222012, 1e-6, "its period");
}

/// The Bautin normal form with a radius-dependent rotation: its cycles merge on m1 = -m2^2/4, radius
/// sqrt(m2 / 2), period 2 pi / (1.3 + 0.4 r^2).
const BAUTIN: &str = "
    r2 := x^2 + y^2
    g := m1 + m2*r2 - r2^2
    om := 1.3 + 0.4*r2
    J0: -> x; g*x - om*y
    J1: -> y; om*x + g*y
    m1 = 0.3; m2 = 1; x = 0; y = 0";

#[test]
fn bautin_fold_of_cycles_curve_is_the_closed_form() {
    let mut r = load(BAUTIN);
    let o = BifOptions { initial_step: Some(0.05), max_step: Some(0.2), max_points: Some(25), ..Default::default() };
    let d = r.bifurcation_cycle_curve("m1", "m2", -2.25, 0.5, "lpc", &o, &CycleSettings::default()).unwrap();
    assert_eq!(d.parameters, ["m1", "m2"]);
    let n = d.independent_ids.len();
    let ix = d.independent_ids.iter().position(|s| s == "x").unwrap();
    let mut pts = 0;
    for b in &d.branches {
        assert_eq!(b.kind, "cycle");
        for p in 0..b.parameter.len() {
            let (m1, m2) = (b.parameter[p], b.parameter2[p]);
            if m2 < 0.05 { continue; } // the Bautin point itself, m2 = 0, ends the family
            let rad = (m2 / 2.0).sqrt();
            assert!((m1 + m2 * m2 / 4.0).abs() < 1e-8, "m1 = -m2^2/4 at m2 = {m2}: m1 = {m1}");
            assert!((0.5 * (b.state_max[p * n + ix] - b.state_min[p * n + ix]) - rad).abs() < 1e-7, "radius at m2 = {m2}");
            assert!((b.period[p] - 2.0 * std::f64::consts::PI / (1.3 + 0.4 * rad * rad)).abs() < 1e-6, "period at m2 = {m2}");
            pts += 1;
        }
    }
    assert!(pts > 10, "{pts} points checked");
}

#[test]
fn cycles_from_a_simulation_match_a_simulation() {
    // the Brusselator past its Hopf point (B = 3): the orbit found from a simulation, and its range in X, against
    // a direct simulation of the model
    let mut r = load(BRUSSELATOR);
    r.set_value("B", 3.0).unwrap();
    // the orbit's range is taken over the collocation mesh: 80 intervals resolve the Brusselator's sharp peak to
    // 4e-4 (20 intervals: 3e-3 low)
    let c = CycleSettings { from_simulation: true, intervals: 80, ..Default::default() };
    let d = r.bifurcation_cycles("B", 2.5, 3.5, &BifOptions { max_points: Some(40), ..Default::default() }, &c).unwrap();
    let b = d.branches.iter().find(|b| b.parameter.iter().any(|&p| (p - 3.0).abs() < 1e-12)).expect("a branch through B = 3");
    let k = b.parameter.iter().position(|&p| (p - 3.0).abs() < 1e-12).unwrap();
    let ix = d.independent_ids.iter().position(|s| s == "X").unwrap();
    let n = d.independent_ids.len();
    // the simulation: past its transient, the range of X and the time between maxima
    r.start = 0.0;
    r.end = 400.0;
    r.points = 40001;
    r.set_selections(&["time".to_string(), "X".to_string()]).unwrap();
    let m = r.simulate().unwrap().clone();
    let (t, x): (Vec<f64>, Vec<f64>) = (0..m.nr).map(|i| (m.data[i * 2], m.data[i * 2 + 1])).filter(|p| p.0 > 200.0).unzip();
    let (lo, hi) = x.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
    let peaks: Vec<f64> = (1..x.len() - 1).filter(|&i| x[i] > x[i - 1] && x[i] >= x[i + 1]).map(|i| t[i]).collect();
    let period = (peaks[peaks.len() - 1] - peaks[0]) / (peaks.len() - 1) as f64;
    relative(b.state_max[k * n + ix], hi, 1e-3, "the orbit's largest X");
    relative(b.state_min[k * n + ix], lo, 1e-3, "the orbit's smallest X");
    relative(b.period[k], period, 1e-3, "the period");
    // and the same orbit grown from the Hopf point at B = 2
    let mut r = load(BRUSSELATOR);
    // (the period has converged on the default mesh: 5e-6 between 20 and 40 intervals)
    let h = r.bifurcation_cycles("B", 1.0, 3.5, &BifOptions { max_points: Some(1000), ..Default::default() }, &CycleSettings::default()).unwrap();
    let hb = &h.branches[0];
    let j = hb.parameter.windows(2).position(|w| (w[0] - 3.0) * (w[1] - 3.0) <= 0.0).expect("the Hopf branch reaches B = 3");
    let f = (3.0 - hb.parameter[j]) / (hb.parameter[j + 1] - hb.parameter[j]);
    relative(hb.period[j] + f * (hb.period[j + 1] - hb.period[j]), b.period[k], 1e-3, "the same period from the Hopf point");
}

#[test]
fn pp2_automatic_diagram() {
    // AUTO's PP2 from the trivial steady state: the diagram finds the fish-only branch at p1 = 0.6, the coexistence
    // branch at 0.821904345374, the fold 0.832929322234 and the Hopf point 0.671593847479, and with cycles on, the
    // periodic orbits from that Hopf point
    let mut r = load(&format!("{PP2}\n fish = 0; sharks = 0"));
    let o = BifOptions { initial_step: Some(0.01), max_step: Some(0.02), max_points: Some(600), ..Default::default() };
    let s = DiagramSettings { cycles: true, ..Default::default() };
    let d = r.bifurcation_diagram("p1", 0.0, 1.0, &o, &s).unwrap();
    let near = |kind: &str, v: f64, tol: f64| found(&d, kind).iter().any(|b| (b.parameter - v).abs() < tol);
    assert!(near("BranchPoint", 0.6, 1e-8), "{:?}", d.bifurcations.iter().map(|b| (&b.abbreviation, b.parameter)).collect::<Vec<_>>());
    assert!(near("BranchPoint", 0.821904345374, 1e-8));
    assert!(near("Fold", 0.832929322234, 1e-8));
    assert!(near("Hopf", 0.671593847479, 1e-8));
    assert!(d.branches.iter().any(|b| b.kind == "cycle"), "the orbits from the Hopf point");
    assert!(d.branches.iter().filter(|b| b.parent.is_some()).all(|b| b.origin.is_some()));
    assert!(d.exit_code == 0 || d.exit_code == 1, "{}", d.message);
    // a time limit stops it early, keeping what it has
    let mut r = load(&format!("{PP2}\n fish = 0; sharks = 0"));
    let quick = r.bifurcation_diagram("p1", 0.0, 1.0, &o, &DiagramSettings { time_limit: Some(0.0), ..Default::default() }).unwrap();
    assert_eq!(quick.exit_code, 1, "{}", quick.message);
}

#[test]
fn curve_and_cycle_refusals() {
    let mut r = load(BRUSSELATOR);
    let e = r.bifurcation_curve("B", "B", 1.0, 4.0, "hopf", &BifOptions::default()).err().unwrap();
    assert!(e.contains("must differ"), "{e}");
    let e = r.bifurcation_curve("B", "A", 1.0, 4.0, "cusp", &BifOptions::default()).err().unwrap();
    assert!(e.contains("'fold' or 'hopf'"), "{e}");
    let e = r.bifurcation_curve("B", "A", 1.0, 4.0, "fold", &BifOptions::default()).err().unwrap();
    assert!(e.contains("no Fold"), "{e}");
    let e = r.bifurcation_cycle_curve("B", "A", 1.0, 4.0, "xx", &BifOptions::default(), &CycleSettings::default()).err().unwrap();
    assert!(e.contains("'lpc', 'pd' or 'ns'"), "{e}");
    let e = r.bifurcation_cycles("B", 1.0, 4.0, &BifOptions::default(), &CycleSettings { intervals: 1, ..Default::default() }).err().unwrap();
    assert!(e.contains("mesh"), "{e}");
}


