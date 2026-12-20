//! RISC-V guest lowering for the state-backed native ABI.

pub mod aarch64;
pub mod x86_64;

#[cfg(test)]
mod tests {
    use super::aarch64::RiscVAarch64Lowerer;
    use super::x86_64::RiscVX86_64Lowerer;
    use crate::ir::types::FunctionId;
    use crate::ir::{FunctionBuilder, Terminator, TrapKind};
    use crate::lower::SmirLowerer;

    fn lower_breakpoint(mut lowerer: impl SmirLowerer) -> Vec<u8> {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        builder.set_terminator(Terminator::Trap {
            kind: TrapKind::Breakpoint,
        });

        lowerer.lower_function(&builder.finish()).unwrap();
        lowerer.finalize().unwrap()
    }

    #[test]
    fn both_hosts_store_pc_and_exit_reason_at_the_guest_abi_offsets() {
        // llvm-mc -show-encoding for the two stores at a native exit.
        let x86 = lower_breakpoint(RiscVX86_64Lowerer::new());
        let x86_stores = [
            0x48, 0x89, 0x87, 0x00, 0x02, 0x00, 0x00, // movq %rax, 512(%rdi)
            0x48, 0x89, 0x8f, 0x10, 0x02, 0x00, 0x00, // movq %rcx, 528(%rdi)
        ];
        assert!(x86.windows(x86_stores.len()).any(|pair| pair == x86_stores));

        let arm = lower_breakpoint(RiscVAarch64Lowerer::new());
        let arm_stores = [
            0x69, 0x02, 0x01, 0xf9, // str x9, [x19, #512]
            0x6a, 0x0a, 0x01, 0xf9, // str x10, [x19, #528]
        ];
        assert!(
            arm.windows(arm_stores.len())
                .step_by(4)
                .any(|pair| pair == arm_stores)
        );
    }
}
