//! What the C face (capi) and the Python face (py.rs, roadrunner_nitro) both take from rr::RoadRunner.
use super::RoadRunner;

#[test]
fn roadrunner_is_send_and_sync() {
    // the faces share one RoadRunner across threads (Python's PyRR, a C handle)
    fn both<T: Send + Sync>() {}
    both::<RoadRunner>();
}

fn load(src: &str, edit: impl Fn(String) -> String) -> RoadRunner {
    let sbml = edit(antimony::sbml::write_sbml(&antimony::parse(src).document));
    let mut r = RoadRunner::new();
    r.load_sbml(&sbml, None).unwrap();
    r
}

#[test]
fn set_value_sets_a_named_stoichiometry() {
    // a speciesReference id, as libroadrunner's setValue (both faces had their own copy)
    let mut r = load("J1: 2 S1 -> S2; S1; S1 = 1; S2 = 0", |s| s.replacen("<speciesReference species=\"S1\"", "<speciesReference id=\"sr1\" species=\"S1\"", 1));
    r.set_value("sr1", 3.0).unwrap();
    assert_eq!(r.get_value("sr1").unwrap(), 3.0);
    assert_eq!(r.stoichiometry(0).unwrap(), 3.0);
}
