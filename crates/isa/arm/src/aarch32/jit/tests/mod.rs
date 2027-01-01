//! Tests of native regions against the interpreter.

mod calls;
mod census;
mod changing_memory;
mod copies;
mod coprocessor;
mod crossings;
mod data_order;
mod deciding_loads;
mod devices;
mod differential;
mod env;
mod flag_neighbors;
mod flags;
mod float_control;
mod half;
mod it_blocks;
mod kernel;
mod mixed;
mod page_loops;
mod pairs;
mod placement;
mod runtime;
mod scattered;
mod selects;
mod sessions;
mod sync;
mod system;
mod system_registers;
mod user_access;
mod vector;
mod windows;

pub(crate) use mixed::Programs;
