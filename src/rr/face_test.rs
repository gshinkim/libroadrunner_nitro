//! What the C face (capi) and the Python face (py.rs, roadrunner_nitro) both take from rr::RoadRunner.
use super::RoadRunner;

#[test]
fn roadrunner_is_send_and_sync() {
    // the faces share one RoadRunner across threads (Python's PyRR, a C handle)
    fn both<T: Send + Sync>() {}
    both::<RoadRunner>();
}
