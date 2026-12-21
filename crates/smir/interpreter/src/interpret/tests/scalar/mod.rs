use super::*;

mod addr32;
mod addressing_and_arithmetic;
mod atomic_and_vector_updates;
mod exponent_and_range;
mod fp;
mod hex;
mod integer_execution;
mod memory;
mod shift_group6;
mod shifts_and_checksums;
mod tsx;
mod vector_predicates;
mod vector_products;
use rax_smir::ir::FunctionBuilder;
use rax_smir::ir::flags::MaterializedFlags;
use rax_smir::ir::memory::FlatMemory;
