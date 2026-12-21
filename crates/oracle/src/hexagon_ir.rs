//! JSON for Hexagon SMIR operations and registers.

use rax_model_hexagon::HexagonTraceInstruction;
use rax_model_hexagon::decode as hex_decode;
use rax_smir::ir::ops::{
    HexagonSupervisorOp, HvxArithmeticOp, HvxConvertOp, HvxIndexedOp, HvxMemoryOp,
};
use rax_smir::ir::types::{HexagonReg, VReg};
use serde_json::{Value, json};

use super::OracleJson;

pub(super) fn system_json(op: hex_decode::SystemOperation<VReg>) -> Value {
    match op {
        hex_decode::SystemOperation::Thread { command, mask } => json!({
            "opcode":"hexagon_thread", "command":command.opcode(),
            "thread_mask":mask.map(|reg|reg.oracle_json()),
        }),
        hex_decode::SystemOperation::MemoryCopy {
            destination,
            source,
            modifier,
        } => json!({
            "opcode":"hexagon_memory_copy","command":op.opcode(),
            "destination":destination.oracle_json(),"source":source.oracle_json(),
            "length_minus_one":modifier.oracle_json(),"alignment_bytes":128,
        }),
        hex_decode::SystemOperation::Dma(dma) => json!({
            "opcode":"hexagon_dma","command":dma.command.opcode(),"monitor_only":dma.command.monitor_only(),
            "first":dma.first.map(|r|r.oracle_json()),"second":dma.second.map(|r|r.oracle_json()),
            "dst":dma.dst.map(|r|r.oracle_json()),"synchronizes":dma.command.synchronizes(),
        }),
        hex_decode::SystemOperation::L2Address { base, predicate } => json!({
            "opcode":"hexagon_l2_address", "command":op.opcode(),
            "base":base.oracle_json(),"predicate":predicate.map(|p|p.oracle_json()),
            "late_predicate":predicate.is_some(),
        }),
        hex_decode::SystemOperation::L2Global { command, pages } => json!({
            "opcode":"hexagon_l2_global", "command":command.opcode(pages.is_some()),
            "page_mask":pages.map(|p|p[0].oracle_json()),
            "page_match":pages.map(|p|p[1].oracle_json()),
        }),
        hex_decode::SystemOperation::CacheTag(op) => json!({
            "opcode":"hexagon_cache_tag", "command":op.command.opcode(),
            "index":op.index.oracle_json(), "value":op.value.map(|v|v.oracle_json()),
            "dst":op.dst.map(|v|v.oracle_json()),
        }),
        hex_decode::SystemOperation::InstructionCache(op) => json!({
            "opcode":"hexagon_icache_index", "command":op.command.opcode(),
            "index":op.index.oracle_json(), "value":op.value.map(|v|v.oracle_json()),
            "dst":op.dst.map(|v|v.oracle_json()),
        }),
        hex_decode::SystemOperation::Tlb(tlb) => json!({
            "opcode":"hexagon_tlb",
            "command":tlb.command.opcode(),
            "argument":tlb.argument.map(|key|key.oracle_json()),
            "entry":tlb.entry.map(|regs|regs.map(|reg|reg.oracle_json())),
            "outputs": op.destinations().map(|reg|reg.oracle_json()).collect::<Vec<_>>(),
        }),
        hex_decode::SystemOperation::InvalidateAddress { base } => json!({
            "opcode":"hexagon_icinva", "base":base.oracle_json(),
            "set_mask":0xfe0, "miss_cause":0x62
        }),
        hex_decode::SystemOperation::Invalidate(cache) => {
            json!({"opcode":"hexagon_invalidate","cache":format!("{cache:?}")})
        }
        hex_decode::SystemOperation::PhysicalLoad { dst, low, high } => json!({
            "opcode":"hexagon_physical_load", "dst":dst.oracle_json(), "low":low.oracle_json(),
            "high":high.oracle_json(), "address_bits":36, "width":4, "alignment":4
        }),
    }
}

pub(super) fn supervisor_json(op: HexagonSupervisorOp) -> Value {
    use HexagonSupervisorOp::*;
    match op {
        Return { dst } => json!({"opcode":"hexagon_rte","dst":dst.oracle_json(),"index":3}),
        Read { index, dst } => {
            json!({"opcode":"hexagon_supervisor_read","index":index,"dst":dst.oracle_json()})
        }
        ReadThread { index, thread, dst } => {
            json!({"opcode":"hexagon_supervisor_read","index":index,"thread":thread,"dst":dst.oracle_json()})
        }
        WriteThread { index, thread, src } => {
            json!({"opcode":"hexagon_supervisor_write","index":index,"thread":thread,"src":src.oracle_json()})
        }
        WriteInterrupt { auto_disable, src } => {
            json!({"opcode":"hexagon_interrupt_write","index":if auto_disable {102} else {101},"src":src.oracle_json()})
        }
        Write { index, src } => {
            json!({"opcode":"hexagon_supervisor_write","index":index,"src":src.oracle_json()})
        }
    }
}

pub(super) fn trace_json(trace: HexagonTraceInstruction) -> Value {
    let sources: Vec<_> = trace.registers().map(|n| format!("r{n}")).collect();
    json!({"opcode":"hexagon_trace","instruction":trace.opcode(),"sources":sources})
}

pub(super) fn write_claim_json(opcode: &str, mask: u32, cond: Option<VReg>, sense: bool) -> Value {
    json!({"opcode":opcode,"mask":mask,"cond":cond.oracle_json(),"sense":sense})
}

/// Observable commit boundaries are part of the public packet IR.
pub(super) fn packet_boundary_json(begin: bool) -> Value {
    json!({"opcode": if begin { "hexagon_packet_begin" } else { "hexagon_packet_commit" }})
}

pub(super) fn hvx_arithmetic_json(op: HvxArithmeticOp<VReg>) -> Value {
    use HvxArithmeticOp::*;
    use rax_smir::ir::ops::{HvxBinary, HvxQInputs};
    let binary = |kind| match kind {
        HvxBinary::Add => "add",
        HvxBinary::Subtract => "subtract",
        HvxBinary::Multiply => "multiply",
    };
    let (operation, from, to) = match op {
        QFloat { op, .. } => {
            let (kind, inputs, format) = op.details();
            let (ieee, qf) = if format.bits() == 16 {
                ("f16", "qf16")
            } else {
                ("f32", "qf32")
            };
            (
                binary(kind),
                if inputs == HvxQInputs::Ieee { ieee } else { qf },
                qf,
            )
        }
        QFloatWiden { inputs, .. } => (
            "multiply",
            if inputs == HvxQInputs::Ieee {
                "f16"
            } else {
                "qf16"
            },
            "qf32",
        ),
        Half { kind, .. } => (binary(kind), "f16", "f16"),
        Single { kind, .. } => (binary(kind), "f32", "f32"),
        Widen { kind, .. } => (binary(kind), "f16", "f32"),
        HalfAcc { .. } => ("multiply", "f16", "f16"),
        WidenAcc { .. } => ("multiply", "f16", "f32"),
        Dot { .. } => ("dot", "f16", "f32"),
    };
    let inputs = match op {
        QFloat { op, .. } => Some(op.details().1),
        QFloatWiden { inputs, .. } => Some(inputs),
        _ => None,
    };
    let from2 = if inputs == Some(HvxQInputs::Mixed) {
        if from == "qf16" { "f16" } else { "f32" }
    } else {
        from
    };
    let [a, b] = op.inputs();
    let (dst, dst_hi) = op.outputs();
    json!({
        "opcode": "hvx_arithmetic", "operation": operation,
        "from": from, "from2": from2, "to": to,
        "rounding": if inputs.is_some() {"qfloat_odd"} else {"nearest_even"},
        "accumulate": op.accumulates(),
        "src": a.oracle_json(), "src2": b.oracle_json(),
        "dst": dst.oracle_json(), "dst_hi": dst_hi.oracle_json(),
    })
}

pub(super) fn hvx_convert_json(op: HvxConvertOp<VReg>) -> Value {
    use HvxConvertOp::*;
    let (from, to) = match op {
        BytesToHalf { signed, .. } => (if signed { "i8" } else { "u8" }, "f16"),
        IntegersToHalf { signed, .. } => (if signed { "i16" } else { "u16" }, "f16"),
        SingleToHalf { .. } => ("f32", "f16"),
        HalfToBytes { signed, .. } => ("f16", if signed { "i8" } else { "u8" }),
        HalfToIntegers { signed, .. } => ("f16", if signed { "i16" } else { "u16" }),
        HalfToSingle { .. } => ("f16", "f32"),
        Qf16ToHalf { .. } => ("qf16", "f16"),
        Qf32ToSingle { .. } => ("qf32", "f32"),
        Qf32ToHalf { .. } => ("qf32", "f16"),
    };
    let (src, src2) = op.inputs();
    let (dst, dst_hi) = op.outputs();
    json!({
        "opcode": "hvx_convert", "from": from, "to": to, "rounding": "nearest_even",
        "src": src.oracle_json(), "src2": src2.oracle_json(),
        "dst": dst.oracle_json(), "dst_hi": dst_hi.oracle_json(),
    })
}

pub(super) fn hvx_memory_json(op: &HvxMemoryOp) -> Value {
    use rax_smir::ir::ops::HvxAccess;
    let guard = |(reg, sense): (VReg, bool)| json!({"reg": reg.oracle_json(), "sense": sense});
    let mut value = json!({
        "base": op.base.oracle_json(),
        "offset_bytes": op.offset,
        "width_bytes": 128,
        "aligned": op.aligned,
        "pred": op.pred.map(guard),
    });
    match op.access {
        HvxAccess::Load {
            dst,
            merge,
            histogram,
        } => {
            value["opcode"] = json!("hvx_load");
            value["dst"] = dst.oracle_json();
            value["merge"] = op.pred.map(|_| merge).oracle_json();
            value["histogram"] = json!(histogram);
        }
        HvxAccess::Store { src, mask } => {
            value["opcode"] = json!("hvx_store");
            value["src"] = src.oracle_json();
            value["mask"] = json!(mask.map(guard));
        }
    }
    value
}

pub(super) fn hvx_indexed_json(op: &HvxIndexedOp) -> Value {
    use rax_smir::ir::ops::{HvxIndexedAccess, HvxOffsets};
    let (width, offset_width, offsets) = match op.offsets {
        HvxOffsets::Halfwords(reg) => (2, 2, vec![reg.oracle_json()]),
        HvxOffsets::Words(reg) => (4, 4, vec![reg.oracle_json()]),
        HvxOffsets::WideHalfwords { even, odd } => {
            (2, 4, vec![even.oracle_json(), odd.oracle_json()])
        }
    };
    let mut value = json!({
        "base":op.base.oracle_json(),
        "modifier":op.modifier.oracle_json(),
        "element_bytes":width,
        "offset_bytes":offset_width,
        "offsets":offsets,
        "mask":op.mask.oracle_json(),
    });
    match op.access {
        HvxIndexedAccess::Gather { dst, valid } => {
            value["opcode"] = json!("hvx_gather");
            value["dst"] = dst.oracle_json();
            value["valid"] = valid.oracle_json();
        }
        HvxIndexedAccess::Scatter { data, accumulate } => {
            value["opcode"] = json!(if accumulate {
                "hvx_scatter_add"
            } else {
                "hvx_scatter"
            });
            value["data"] = data.oracle_json();
        }
    }
    value
}

pub(super) fn parse_hexagon_reg(name: &str) -> Option<HexagonReg> {
    match name {
        "pc" => Some(HexagonReg::Pc),
        "gp" | "c11" => Some(HexagonReg::Gp),
        "ugp" | "c10" => Some(HexagonReg::Ugp),
        "c5" => Some(HexagonReg::C5),
        "framelimit" | "c16" => Some(HexagonReg::FrameLimit),
        "framekey" | "c17" => Some(HexagonReg::FrameKey),
        "upcyclelo" | "c14" => Some(HexagonReg::UpCycleLo),
        "upcyclehi" | "c15" => Some(HexagonReg::UpCycleHi),
        "utimerlo" | "c30" => Some(HexagonReg::UTimerLo),
        "utimerhi" | "c31" => Some(HexagonReg::UTimerHi),
        "pktcountlo" | "c18" => Some(HexagonReg::PktCountLo),
        "pktcounthi" | "c19" => Some(HexagonReg::PktCountHi),
        "lr" => Some(HexagonReg::Lr),
        "sp" => Some(HexagonReg::Sp),
        "fp" => Some(HexagonReg::Fp),
        "lc0" => Some(HexagonReg::Lc0),
        "lc1" => Some(HexagonReg::Lc1),
        "sa0" => Some(HexagonReg::Sa0),
        "sa1" => Some(HexagonReg::Sa1),
        "usr" => Some(HexagonReg::Usr),
        _ if name.starts_with('r') => {
            let idx = name.strip_prefix('r')?.parse::<u8>().ok()?;
            (idx <= 31).then_some(HexagonReg::R(idx))
        }
        _ if name.starts_with('p') => {
            let idx = name.strip_prefix('p')?.parse::<u8>().ok()?;
            (idx <= 3).then_some(HexagonReg::P(idx))
        }
        _ if name.starts_with('m') => {
            let idx = name.strip_prefix('m')?.parse::<u8>().ok()?;
            (idx <= 1).then_some(HexagonReg::M(idx))
        }
        _ if name.starts_with("cs") => {
            let idx = name.strip_prefix("cs")?.parse::<u8>().ok()?;
            (idx <= 1).then_some(HexagonReg::Cs(idx))
        }
        _ => None,
    }
}

pub(super) fn hexagon_reg_name(reg: &HexagonReg) -> String {
    match reg {
        HexagonReg::R(n) => format!("r{n}"),
        HexagonReg::P(n) => format!("p{n}"),
        HexagonReg::Pc => "pc".to_string(),
        HexagonReg::Gp => "gp".to_string(),
        HexagonReg::Ugp => "ugp".to_string(),
        HexagonReg::C5 => "c5".to_string(),
        HexagonReg::FrameLimit => "framelimit".to_string(),
        HexagonReg::FrameKey => "framekey".to_string(),
        HexagonReg::UpCycleLo => "upcyclelo".to_string(),
        HexagonReg::UpCycleHi => "upcyclehi".to_string(),
        HexagonReg::UTimerLo => "utimerlo".to_string(),
        HexagonReg::UTimerHi => "utimerhi".to_string(),
        HexagonReg::PktCountLo => "pktcountlo".to_string(),
        HexagonReg::PktCountHi => "pktcounthi".to_string(),
        HexagonReg::Lr => "lr".to_string(),
        HexagonReg::Sp => "sp".to_string(),
        HexagonReg::Fp => "fp".to_string(),
        HexagonReg::Lc0 => "lc0".to_string(),
        HexagonReg::Lc1 => "lc1".to_string(),
        HexagonReg::Sa0 => "sa0".to_string(),
        HexagonReg::Sa1 => "sa1".to_string(),
        HexagonReg::Usr => "usr".to_string(),
        HexagonReg::V(n) => format!("v{n}"),
        HexagonReg::Q(n) => format!("q{n}"),
        HexagonReg::M(n) => format!("m{n}"),
        HexagonReg::Cs(n) => format!("cs{n}"),
    }
}
