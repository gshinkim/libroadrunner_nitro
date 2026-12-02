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

