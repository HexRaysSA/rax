//! File, directory, pipe and volume service tests.

use super::services_tests::*;
use super::*;

mod file_attributes_tests;
mod file_create_tests;
mod file_directory_tests;
mod file_information_tests;
pub(super) mod file_open_tests;
mod file_read_tests;
mod file_state_set_tests;
mod file_write_tests;
mod pipe_tests;
mod volume_query_tests;
