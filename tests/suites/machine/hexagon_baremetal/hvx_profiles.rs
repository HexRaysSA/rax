//! LLVM 22.1.8 HVX predicates and the revision changes in the Qualcomm
//! HVX manuals. Compare complete packets at both sides of each boundary.
use super::packet_memory::{machine, regs};
use rax::config::{Endianness, HexagonIsa};
use rax::isa::hexagon::{HexagonVcpu, decode};
use rax::smir::ir::types::SourceArch;
use rax::smir::{HexagonLifter, LiftContext, SmirLifter};
use rax::vm::vcpu::{CpuState, VCpu};
use vm_memory::{Bytes, GuestAddress};

#[test]
fn vector_availability_matches_every_public_selector() {
    use HexagonIsa::*;
    let profiles = [
        (V4, 4),
        (V5, 5),
        (V55, 55),
        (V60, 60),
        (V62, 62),
        (V65, 65),
        (V66, 66),
        (V67, 67),
        (V68, 68),
        (V69, 69),
    ];
    // LLVM packet words using distinct source and destination registers.
    for (first, word) in [
        (60, 0x1fa2_c1c0u32), // v0.b=vadd(v1.b,v2.b)
        (62, 0x1f02_c100),    // v0.b=vadd(v1.b,v2.b):sat
        (65, 0x1e01_c180),    // v0.b=vabs(v1.b)
        (66, 0x1a82_e1e0),    // v0.uw=vrotr(v1.uw,v2.uw)
        (68, 0x1f44_e280),    // v1:0.w=v6mpy(v3:2.ub,v5:4.b,#0):h
        (69, 0x1fc2_e1e0),    // v0.uh=vmpy(v1.uh,v2.uh):>>16
        (69, 0x1d01_c200),    // v0.uh=vasr(v3:2.w,v1.uh):sat
        (69, 0x1e01_c5c1),    // v1.tmp=v5
        (69, 0x1ea4_c5e0),    // v1:0.tmp=vcombine(v5,v4)
    ] {
        for (isa, version) in profiles {
            let enabled = version >= first;
            assert_eq!(
                decode::decode(word, None, isa).opcode.is_some(),
                enabled,
                "{isa:?} decode {word:#x}"
            );
            let (_, mem, mut before) = machine(word, 0x2000, 0x1000, Endianness::Little);
            before.v[1] = [0x8081_8283; 32];
            before.v[2] = [0x7172_7374; 32];
            let mut cpu = HexagonVcpu::new(0, mem, isa, Endianness::Little);
            cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
            let step = cpu.step_insn();
            let after = regs(&cpu);
            if enabled {
                assert!(
                    matches!(step, Ok(None)),
                    "{isa:?} direct {word:#x}: {step:?}"
                );
                assert_eq!(after.pc(), 0x1004);
            } else {
                let message = step.unwrap_err().to_string();
                assert!(message.contains(&format!("requires V{first}")), "{message}");
                assert_eq!(after.pc(), before.pc());
                assert_eq!(after.v, before.v);
                assert_eq!(after.r, before.r);
            }
            let mut lifter = HexagonLifter::new(isa);
            let lifted = lifter.lift_insn(
                0x1000,
                &word.to_le_bytes(),
                &mut LiftContext::new(SourceArch::Hexagon),
            );
            assert_eq!(lifted.is_ok(), enabled, "{isa:?} lift {word:#x}");
        }
    }
}

#[test]
fn unavailable_vector_access_has_no_memory_or_base_effect() {
    for word in [0x2901_c102, 0x2821_c002] {
        let (_, mem, mut before) = machine(word, 0x2000, 0x1000, Endianness::Little);
        before.v[2] = [0xdead_beef; 32];
        let mut cpu = HexagonVcpu::new(0, mem.clone(), HexagonIsa::V55, Endianness::Little);
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        assert!(
            cpu.step_insn()
                .unwrap_err()
                .to_string()
                .contains("requires V60")
        );
        let after = regs(&cpu);
        assert_eq!(after.r, before.r);
        assert_eq!(after.v, before.v);
        let mut data = [0; 32];
        mem.read_slice(&mut data, GuestAddress(0x2000)).unwrap();
        assert_eq!(data, [0xa5; 32]);
    }
}
