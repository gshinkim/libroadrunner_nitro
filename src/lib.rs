pub mod expr;
pub mod fit;
pub mod fixed;
mod jit;
pub mod model;
pub mod sens;
#[cfg(feature = "python")]
mod py;
pub mod rand;
pub mod rr;
pub mod sbml;
#[cfg(test)]
mod tape_bench;

/// The engine's version in Cargo's form (1.0.0-rc.5): what `getVersionStr` reports in the C API, for programs
/// that link this crate directly.
pub fn version_str() -> &'static str { env!("CARGO_PKG_VERSION") }
