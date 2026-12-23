//! Cross-checks against CPU execution and native lowering.

mod arm;
mod memory_alignment;
mod pauth;
mod vector_pairs;

use crate::smir::interpret::{BlockResult, SmirInterpreter};
use crate::smir::ir::context::{ArchRegState, ExitReason, SmirContext};
use crate::smir::ir::flags::MaterializedFlags;
use crate::smir::ir::memory::{FlatMemory, SmirMemory};
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::*;
use crate::smir::ir::{CallTarget, FunctionBuilder, SmirBlock, SmirFunction, Terminator, TrapKind};
