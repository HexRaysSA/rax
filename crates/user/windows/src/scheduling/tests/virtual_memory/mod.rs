//! Virtual memory, section, protection and instruction cache service tests.

use super::services_tests::*;
use super::*;

mod allocate_ex_tests;
mod cfg_target_tests;
mod data_section_tests;
mod dynamic_function_table_tests;
mod hotpatch_tests;
mod hypervisor_page_tests;
mod instruction_cache_tests;
mod memory_prefetch_tests;
mod memory_usage_tests;
mod numa_map_tests;
mod section_create_tests;
pub(super) mod section_map_tests;
mod section_open_tests;
pub(super) mod virtual_memory_tests;
