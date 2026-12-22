//! Timer, delay, performance counter and system time service tests.

use super::services_tests::*;
use super::*;

mod native_delay_tests;
mod performance_counter_tests;
mod system_time_tests;
mod system_time_zone_tests;
#[cfg(windows)]
mod timer2_arm_leaf_tests;
mod timer2_arm_replay_tests;
mod timer2_arm_tests;
mod timer2_create_tests;
