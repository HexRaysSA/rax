//! Event, mutant, semaphore, wait, completion port and worker factory tests.

use super::services_tests::*;
use super::*;

pub(super) mod event_tests;
mod io_completion_create_tests;
mod mutant_replay_tests;
mod mutant_tests;
mod native_wait_replay_tests;
pub(super) mod native_wait_tests;
mod scheduler_shared_tests;
mod scheduler_slot_tests;
mod semaphore_replay_tests;
pub(super) mod semaphore_tests;
mod wait_packet_associate_tests;
mod wait_packet_create_tests;
mod worker_factory_binding_tests;
mod worker_factory_create_tests;
mod worker_factory_flags_tests;
mod worker_factory_idle_tests;
mod worker_factory_set_tests;
mod worker_factory_soft_maximum_tests;
