//! Native code for the host that runs the tests.
//!
//! The admission gate is the one that the software CPU uses there, and so are
//! the lowerer settings for registers and memory. A program here is one block
//! that returns, so the settings for region exits, instruction counts and
//! single-instruction fallbacks are left out. Only a test that runs the
//! software CPU itself shows that its whole configuration compiles a program.

use std::collections::{HashMap, HashSet};

use rax::smir::lower::SmirLowerer;
#[cfg(target_arch = "aarch64")]
use rax::smir::lower::aarch64::{Aarch64Lowerer, uses_aarch64_fp_trampoline};
#[cfg(target_arch = "x86_64")]
use rax::smir::lower::cross::aarch64_guest_to_x86_64_host::Aarch64X86_64Lowerer;
#[cfg(target_arch = "aarch64")]
use rax::smir::lower::runtime::is_aarch64_hybrid_native_safe_excluding;
#[cfg(target_arch = "x86_64")]
use rax::smir::lower::runtime::is_aarch64_x86_64_native_safe_with_fallbacks;
use rax::smir::lower::runtime::{Aarch64GuestRegs, ExecMem};

#[cfg(target_arch = "aarch64")]
use super::program_bytes;
use super::{ProgramState, SmirFunction, native_registers, program_state};

pub(super) struct NativeCode {
    memory: ExecMem,
    entry_offset: usize,
    /// The code holds guest vectors in host registers. The lowerer saves them
    /// around every callback only in such code, so other code has to use the
    /// entry that leaves them in memory.
    #[cfg(target_arch = "aarch64")]
    uses_fp: bool,
}

impl NativeCode {
    /// Compiles a whole function. An operation that the gate or the lowerer
    /// refuses fails the test: the CPU would lose the region that contains it.
    #[track_caller]
    pub(super) fn compile(function: &SmirFunction, fast_tlb: bool, case: &str) -> Self {
        let exits = HashMap::new();
        let fallbacks = HashSet::new();
        #[cfg(target_arch = "x86_64")]
        let (admitted, mut lowerer) = {
            let admitted = is_aarch64_x86_64_native_safe_with_fallbacks(
                function, &exits, true, true, &fallbacks,
            );
            let mut lowerer = Aarch64X86_64Lowerer::new();
            lowerer.set_hot_gpr_cache(true);
            lowerer.set_atomic_helpers(true);
            (admitted, lowerer)
        };
        #[cfg(target_arch = "aarch64")]
        let (admitted, mut lowerer) = {
            let admitted =
                is_aarch64_hybrid_native_safe_excluding(function, &exits, true, &fallbacks);
            let mut lowerer = Aarch64Lowerer::new();
            lowerer.set_hybrid_state_regs(true);
            lowerer.set_mem_helpers(true);
            lowerer.set_aarch64_control_exits(true);
            (admitted, lowerer)
        };
        assert!(admitted, "{case}: refused by the admission gate");
        lowerer.set_fast_tlb(fast_tlb);
        lowerer.set_atomic_pair_helpers(true);

        let lowered = lowerer
            .lower_function(function)
            .unwrap_or_else(|error| panic!("{case}: refused by the lowerer: {error:?}"));
        assert!(lowered.relocations.is_empty(), "{case}: relocations");
        let code = lowerer.finalize().unwrap();
        Self {
            memory: ExecMem::new(&code).unwrap(),
            entry_offset: lowered.entry_offset,
            #[cfg(target_arch = "aarch64")]
            uses_fp: uses_aarch64_fp_trampoline(function),
        }
    }

    /// The unmodified instructions, followed by a return to the entry code.
    #[cfg(target_arch = "aarch64")]
    pub(super) fn assembled(program: &[u32]) -> Self {
        const RET: u32 = 0xd65f_03c0;
        let mut code = program_bytes(program);
        code.extend_from_slice(&RET.to_le_bytes());
        Self {
            memory: ExecMem::new(&code).unwrap(),
            entry_offset: 0,
            uses_fp: true,
        }
    }

    pub(super) fn run(&self, registers: &mut Aarch64GuestRegs) {
        #[cfg(target_arch = "x86_64")]
        self.memory.run_aarch64(self.entry_offset, registers);
        #[cfg(target_arch = "aarch64")]
        if self.uses_fp {
            self.memory
                .run_aarch64_identity_fp(self.entry_offset, registers);
        } else {
            self.memory
                .run_aarch64_identity(self.entry_offset, registers);
        }
    }

    pub(super) fn execute(&self, state: &ProgramState) -> ProgramState {
        let mut registers = native_registers(state);
        self.run(&mut registers);
        program_state(&registers)
    }
}
