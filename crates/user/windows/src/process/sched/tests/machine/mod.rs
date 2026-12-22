//! Processor, topology, power and native build profile tests.

use super::services_tests::*;
use super::*;

#[cfg(windows)]
pub(super) mod native_host_profile;
pub(super) mod native_profile;
mod processor_feature_tests;
mod processor_power_tests;
mod system_flush_tests;
pub(super) mod system_processor_tests;
mod topology_tests;
