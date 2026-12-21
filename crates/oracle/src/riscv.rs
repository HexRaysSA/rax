//! RISC-V instruction decoding and control flow.

use rax_model_riscv::decode as rv_decode;
use rax_model_riscv::{Insn as RvInsn, Op as RvOp, Xlen};
use rax_smir::ir::types::SourceArch;
use rax_smir::lift::riscv::{RiscVExtensions, RiscVLifter};
use serde_json::{Value, json};

use super::{
    OracleOptions, RiscVIsaProfile, fallthrough_json, hex_u32, hex_u64, input_json, lift_smir,
    side_effects_not_run,
};

/// Lifter for the register width of `source` and the extensions of `profile`.
pub(super) fn lifter(source: SourceArch, profile: RiscVIsaProfile) -> RiscVLifter {
    let extensions = match profile {
        RiscVIsaProfile::Rv64Gc => RiscVExtensions::rv64gc(),
        RiscVIsaProfile::Rv64I => RiscVExtensions::rv64i(),
        RiscVIsaProfile::Rv64Imac => RiscVExtensions::rv64imac(),
    };
    if source == SourceArch::RiscV32 {
        RiscVLifter::new_rv32(extensions)
    } else {
        RiscVLifter::new_rv64(extensions)
    }
}

pub(super) fn decode_riscv(bytes: &[u8], opts: &OracleOptions) -> Result<Value, String> {
    if bytes.len() < 2 {
        return Err("RISC-V decode needs at least 2 bytes".to_string());
    }

    let isa = opts.riscv_isa.isa();
    let compressed = bytes[0] & 0x03 != 0x03;
    let insn = if compressed {
        let half = u16::from_le_bytes([bytes[0], bytes[1]]);
        rv_decode::decode_compressed(half, opts.riscv_xlen, &isa)
    } else {
        if bytes.len() < 4 {
            return Err("RISC-V 32-bit instruction needs 4 bytes".to_string());
        }
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        rv_decode::decode(word, opts.riscv_xlen, &isa)
    };
    let consumed = insn.len as usize;
    let control_flow = riscv_control_flow(&insn, opts.pc);
    let smir_source = match opts.riscv_xlen {
        Xlen::Rv32 => SourceArch::RiscV32,
        Xlen::Rv64 => SourceArch::RiscV64,
    };
    let smir = if opts.include_smir {
        lift_smir(smir_source, &bytes[..bytes.len().min(consumed)], opts)
    } else {
        json!({"available": false, "reason": "disabled"})
    };

    Ok(json!({
        "isa": "riscv",
        "xlen": opts.riscv_xlen.bits(),
        "pc": hex_u64(opts.pc),
        "input": input_json(bytes),
        "decoded_ops": [{
            "offset": 0,
            "size": insn.len,
            "raw": hex_u32(insn.raw),
            "op": format!("{:?}", insn.op),
            "disasm": insn.to_string(),
            "rd": insn.rd,
            "rs1": insn.rs1,
            "rs2": insn.rs2,
            "rs3": insn.rs3,
            "imm": insn.imm,
            "funct3": insn.funct3,
            "csr": insn.csr,
            "aq": insn.aq,
            "rl": insn.rl,
            "illegal": insn.is_illegal(),
            "debug": format!("{insn:?}"),
        }],
        "packet_flags": null,
        "control_flow": control_flow,
        "smir": smir,
        "side_effects": side_effects_not_run(),
    }))
}

fn riscv_control_flow(insn: &RvInsn, pc: u64) -> Value {
    match insn.op {
        RvOp::Jal => json!({
            "kind": if insn.rd == 1 || insn.rd == 5 { "call" } else { "branch" },
            "target": hex_u64((pc as i64).wrapping_add(insn.imm) as u64),
            "fallthrough": hex_u64(pc + insn.len as u64),
        }),
        RvOp::Jalr => json!({
            "kind": if insn.rd == 1 || insn.rd == 5 { "indirect_call" } else { "indirect_branch" },
            "base_reg": insn.rs1,
            "offset": insn.imm,
            "fallthrough": hex_u64(pc + insn.len as u64),
        }),
        RvOp::Beq | RvOp::Bne | RvOp::Blt | RvOp::Bge | RvOp::Bltu | RvOp::Bgeu => json!({
            "kind": "cond_branch",
            "condition": format!("{:?}", insn.op),
            "target": hex_u64((pc as i64).wrapping_add(insn.imm) as u64),
            "fallthrough": hex_u64(pc + insn.len as u64),
        }),
        RvOp::Ecall => json!({"kind": "syscall"}),
        RvOp::Ebreak => json!({"kind": "trap", "trap": "breakpoint"}),
        RvOp::Mret | RvOp::Sret => json!({"kind": "return"}),
        RvOp::Wfi => json!({"kind": "halt"}),
        RvOp::Illegal => json!({"kind": "trap", "trap": "illegal"}),
        _ => fallthrough_json(pc + insn.len as u64),
    }
}
