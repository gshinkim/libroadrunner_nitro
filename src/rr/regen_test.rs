//! regenerate() as libroadrunner's regenerateModel (values checked against libroadrunner 2.11).
use super::RoadRunner;

fn load(src: &str) -> RoadRunner {
    let sbml = antimony::sbml::write_sbml(&antimony::parse(src).document);
    let mut r = RoadRunner::new();
    r.load_sbml(&sbml, None).unwrap();
    r
}

#[test]
fn regenerate_carries_current_values() {
    let mut r = load("J1: S1 -> S2; k*S1; S1 = 10; S2 = 0; k = 0.5");
    (r.end, r.points) = (1.0, 3);
    r.simulate().unwrap();
    r.set_value("k", 0.9).unwrap();
    let s1 = r.get_value("S1").unwrap();
    // an edit that changes k's initial value: current values and time still carry over
    r.edit(|s| { assert!(s.contains("value=\"0.5\"")); *s = s.replacen("value=\"0.5\"", "value=\"0.2\"", 1); Ok(()) }, true).unwrap();
    assert_eq!((r.get_value("k").unwrap(), r.get_value("S1").unwrap(), r.get_value("time").unwrap()), (0.9, s1, 1.0));
    assert_eq!(r.get_value("init(k)").unwrap(), 0.2);
    r.reset().unwrap();
    assert_eq!((r.get_value("S1").unwrap(), r.get_value("k").unwrap()), (10.0, 0.9));
}

const AB: &str = "compartment C = 1; S1 in C; S2 in C; J1: S1 -> S2; k*S1; S1 = 10; S2 = 0; k = 0.5";

/// (time, S1, k) of the loaded model
fn state(r: &mut RoadRunner) -> (f64, f64, f64) {
    (r.get_value("time").unwrap(), r.get_value("S1").unwrap(), r.get_value("k").unwrap())
}

#[test]
fn failed_regenerate_keeps_the_loaded_model() {
    // as libroadrunner: the model is replaced only after a successful build; the edited text stays
    for bad in ["<ci> nosuch </ci>", "<ci> k </ci></math>"] {
        let mut r = load(AB);
        (r.end, r.points) = (1.0, 3);
        r.simulate().unwrap();
        r.set_value("k", 0.9).unwrap();
        let before = state(&mut r);
        let edit = |s: &mut String| { assert!(s.contains("<ci> k </ci>")); *s = s.replacen("<ci> k </ci>", bad, 1); Ok(()) };
        assert!(r.edit(edit, true).is_err());
        assert!(r.is_model_loaded());
        assert_eq!(state(&mut r), before);
        assert!(r.get_sbml().unwrap().contains(bad));
        r.simulate().unwrap();
    }
    let mut r = load(AB);
    assert!(r.edit(|s| { *s = "not sbml".into(); Ok(()) }, true).is_err());
    assert!(r.is_model_loaded());
    assert_eq!(state(&mut r), (0.0, 10.0, 0.5));
}

#[test]
fn deferred_edit_is_not_compiled_by_a_volume_change() {
    // an edit without regeneration waits for regenerate(); a compartment volume set or resetAll compiles
    // the model that is loaded (libroadrunner sets the volume in its executable model)
    let mut r = load(AB);
    r.edit(|s| { *s = s.replacen("value=\"0.5\"", "value=\"0.2\"", 1); Ok(()) }, false).unwrap();
    r.set_value("C", 2.0).unwrap();
    assert_eq!(r.get_value("init(k)").unwrap(), 0.5);
    r.reset_all().unwrap();
    assert_eq!(r.get_value("init(k)").unwrap(), 0.5);
    r.regenerate().unwrap();
    assert_eq!(r.get_value("init(k)").unwrap(), 0.2);
    // a deferred edit that does not compile: the volume change still works on the loaded model
    let mut r = load(AB);
    r.edit(|s| { *s = s.replacen("<ci> k </ci>", "<ci> nosuch </ci>", 1); Ok(()) }, false).unwrap();
    r.set_value("C", 2.0).unwrap();
    assert!(r.is_model_loaded());
    assert_eq!(r.get_value("C").unwrap(), 2.0);
    assert!(r.regenerate().is_err());
    assert_eq!(r.get_value("C").unwrap(), 2.0);
}

#[test]
fn init_override_survives_recompiles() {
    // init(S1) set over S1's initial assignment stays after regenerate, a volume change and a
    // stoichiometry change (values from libroadrunner 2.11: [S1] 5, 2.5, 5)
    let src = "compartment C = 1; S1 in C; S2 in C; k = 1; S1 = 2*k; S2 = 0; J1: S1 -> S2; k*S1";
    for (how, conc) in [("regen", 5.0), ("vol", 2.5), ("stoich", 5.0)] {
        let mut r = load(src);
        r.set_value("init(S1)", 5.0).unwrap();
        match how {
            "regen" => r.regenerate().unwrap(),
            "vol" => r.set_value("C", 2.0).unwrap(),
            _ => { r.set_stoichiometry_cell(0, 0, -2.0).unwrap(); }
        }
        r.reset().unwrap();
        assert_eq!((r.get_value("S1").unwrap(), r.get_value("[S1]").unwrap(), r.get_value("init(S1)").unwrap()), (5.0, conc, 5.0), "{how}");
    }
}

#[test]
fn time_course_of_pre_run_values_only() {
    // every selection a value before the run: one row per time point (as libroadrunner)
    let mut r = load(AB);
    (r.end, r.points) = (1.0, 4);
    r.set_selections(&["init(S1)".to_string()]).unwrap();
    let m = r.simulate().unwrap();
    assert_eq!((m.nr, m.data.clone()), (4, vec![10.0; 4]));
}

#[test]
fn failed_load_state_keeps_the_instance() {
    let r = load(AB);
    let p = std::env::temp_dir().join(format!("rr_nitro_state_{}", std::process::id()));
    r.save_state(&p).unwrap();
    let s = std::fs::read_to_string(&p).unwrap();
    let x = s.lines().find(|l| l.starts_with("x ")).unwrap().to_string();
    std::fs::write(&p, s.replacen("cma 0", "cma 1", 1).replacen(&x, "x 1", 1)).unwrap();
    let mut r = load(AB);
    r.set_value("k", 0.9).unwrap();
    assert!(r.load_state(&p).is_err());
    let _ = std::fs::remove_file(&p);
    assert!(!r.conservation_laws());
    assert!(r.get_value("_CSUM0").is_err());
    assert_eq!(state(&mut r), (0.0, 10.0, 0.9));
}
