//! Host clock, SDK status and guest identity shared by both HVF backends.

pub mod deadline;
#[cfg(feature = "guest-x86_64")]
pub mod rosetta;
pub mod status;
