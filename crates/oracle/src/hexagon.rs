//! Hexagon packet decoding and shared static/seeded packet lifting.

use rax_core::guest::Endianness;
use rax_model_hexagon::decode::{self as hex_decode, DecodedInsn as HexInsn};
use rax_model_hexagon::opcode as hex_opcode;
use rax_smir::ir::types::{OpId, SourceArch};
use rax_smir::lift::hexagon::HexagonLifter;
use rax_smir::lift::{LiftContext, LiftError, LiftResult, SmirLifter};
use serde_json::{Value, json};

use super::{
    OracleOptions, fallthrough_json, hex_u32, hex_u64, input_json, lift_smir, side_effects_not_run,
};

pub(super) fn decode_hexagon_packet(bytes: &[u8], opts: &OracleOptions) -> Result<Value, String> {
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return Err("Hexagon packet bytes must be a non-empty multiple of 4".to_string());
    }

    // Branch displacement, link and fallthrough are packet-relative. Resolve
    // the end before describing an early branch, ignoring any following packet.
    let extent = bytes
        .chunks_exact(4)
        .position(|chunk| {
            matches!(
                (word_from_bytes(chunk, opts.hexagon_endian) >> 14) & 3,
                0 | 3
            )
        })
        .map_or(bytes.len(), |index| 4 * (index + 1));
    let end_pc = u64::from((opts.pc as u32).wrapping_add(extent as u32));
    let mut transfers = hex_decode::PacketRules::default();
    let mut valid_order = true;
    let mut decoded_ops = Vec::new();
    let mut control_effects = Vec::new();
    let mut parse_bits = Vec::new();
    let mut warnings = Vec::new();
    let mut immext = None;
    let mut first_parse = None;
    let mut second_parse = None;
    let mut has_duplex = false;
    let mut end_seen = false;
    let mut consumed_words = 0usize;
    let mut scalar_history = Vec::with_capacity(4);

    for (idx, chunk) in bytes.chunks_exact(4).enumerate() {
        let word = word_from_bytes(chunk, opts.hexagon_endian);
        let parse = (word >> 14) & 0x3;
        valid_order &= transfers.word(word);
        parse_bits.push(parse);
        if idx == 0 {
            first_parse = Some(parse);
        } else if idx == 1 {
            second_parse = Some(parse);
        }

        let word_pc = u64::from((opts.pc as u32).wrapping_add((idx * 4) as u32));
        consumed_words = idx + 1;

        if parse == 0 {
            has_duplex = true;
            match hex_decode::decode_duplex_extended(word, opts.hexagon_isa, immext) {
                Some((slot1, slot0)) => {
                    // SA1_addi is the only extendable subinstruction
                    // wider than six bits. Its i[6] is word bit 26.
                    if immext.is_some()
                        && slot1.opcode == Some(hex_opcode::Opcode::SA1_addi)
                        && word & (1 << 26) != 0
                    {
                        warnings.push("overlapping_constant_extender_bits");
                    }
                    for (slot, sub) in [(1u8, slot1), (0u8, slot0)] {
                        valid_order &= transfers.accept(&sub.insn, sub.opcode, opts.hexagon_isa);
                        let cf = hex_control_flow(&sub.insn, opts.pc, end_pc);
                        if !is_fallthrough(&cf) {
                            control_effects.push(cf.clone());
                        }
                        decoded_ops.push(json!({
                            "offset": idx * 4,
                            "pc": hex_u64(word_pc),
                            "word": hex_u32(word),
                            "parse_bits": parse,
                            "duplex_slot": slot,
                            "used_ext": slot == 1 && immext.is_some(),
                            "opcode": sub.opcode.map(hex_opcode::opcode_name),
                            "op": format!("{:?}", sub.insn),
                            "control_flow": cf,
                        }));
                    }
                }
                None => {
                    decoded_ops.push(json!({
                        "offset": idx * 4,
                        "pc": hex_u64(word_pc),
                        "word": hex_u32(word),
                        "parse_bits": parse,
                        "error": "unknown_duplex",
                    }));
                }
            }
            end_seen = true;
            if consumed_words * 4 != bytes.len() {
                warnings.push("bytes_after_packet_end");
            }
            break;
        }

        let (decoded, result_gpr) = hex_decode::packet_word(word, immext, opts.hexagon_isa)
            .unwrap_or_else(|why| {
                warnings.push(why.warning());
                (hex_decode::DecodedWord::unknown(word), None)
            });
        if decoded.used_ext
            && hex_opcode::decode_word(word).is_some_and(|op| op.extension_overlap())
        {
            warnings.push("overlapping_constant_extender_bits");
        }
        let source = hex_decode::scalar_new_field(&decoded.insn).map(|field| {
            let register = hex_decode::scalar_new_source(&scalar_history, field);
            if register.is_none() {
                warnings.push("unresolved_scalar_new_value");
            }
            json!({"field": field, "register": register})
        });
        if !matches!(decoded.insn, HexInsn::ImmExt { .. }) {
            scalar_history.push(result_gpr);
        }
        let fields = match decoded.insn {
            HexInsn::Trap1 { reg, imm } => json!([
                {"letter":"x", "bits":[20,19,18,17,16], "value":reg, "width":5},
                {"letter":"i", "bits":[12,11,10,9,8,4,3,2], "value":imm, "width":8},
            ]),
            HexInsn::Rte | HexInsn::Breakpoint => json!([]),
            HexInsn::Trace(trace) => {
                let (s, t) = trace.operands();
                let mut fields =
                    vec![json!({"letter":"s","bits":[20,19,18,17,16],"value":s,"width":5})];
                if let Some(t) = t {
                    fields.push(json!({"letter":"t","bits":[12,11,10,9,8],"value":t,"width":5}));
                }
                Value::Array(fields)
            }
            HexInsn::System(hex_decode::SystemOperation::Thread { .. }) => json!([
                {"letter":"s","bits":[20,19,18,17,16],"value":(word>>16)&31,"width":5},
            ]),
            HexInsn::System(hex_decode::SystemOperation::MemoryCopy {
                destination,
                source,
                modifier,
            }) => {
                json!([
                    {"letter":"s","bits":[20,19,18,17,16],"value":destination,"width":5},
                    {"letter":"t","bits":[12,11,10,9,8],"value":source,"width":5},
                    {"letter":"u","bits":[13],"value":modifier,"width":1},
                ])
            }
            HexInsn::System(hex_decode::SystemOperation::PhysicalLoad { dst, low, high }) => {
                json!([
                    {"letter":"s","bits":[20,19,18,17,16],"value":low,"width":5},
                    {"letter":"t","bits":[12,11,10,9,8],"value":high,"width":5},
                    {"letter":"d","bits":[4,3,2,1,0],"value":dst,"width":5},
                ])
            }
            HexInsn::System(hex_decode::SystemOperation::Dma(op)) => {
                let mut fields = Vec::new();
                if let Some(r) = op.first {
                    fields.push(json!({"letter":"s","bits":[20,19,18,17,16],"value":r,"width":5}));
                }
                if let Some(r) = op.second {
                    fields.push(json!({"letter":"t","bits":[12,11,10,9,8],"value":r,"width":5}));
                }
                if let Some(r) = op.dst {
                    fields.push(json!({"letter":"d","bits":[4,3,2,1,0],"value":r,"width":5}));
                }
                Value::Array(fields)
            }
            HexInsn::System(hex_decode::SystemOperation::L2Address { base, predicate }) => {
                let mut fields =
                    vec![json!({"letter":"s","bits":[20,19,18,17,16],"value":base,"width":5})];
                if let Some(p) = predicate {
                    fields.push(json!({"letter":"d","bits":[1,0],"value":p,"width":2}));
                }
                Value::Array(fields)
            }
            HexInsn::System(hex_decode::SystemOperation::L2Global { pages, .. }) => pages
                .map_or_else(
                    || json!([]),
                    |[mask, _]| {
                        json!([
                            {"letter":"t","bits":[12,11,10,9,8],"value":mask,"width":5}
                        ])
                    },
                ),
            HexInsn::System(hex_decode::SystemOperation::CacheTag(op)) => {
                cache_index_fields(op.index, op.value, op.dst)
            }
            HexInsn::System(hex_decode::SystemOperation::InstructionCache(op)) => {
                cache_index_fields(op.index, op.value, op.dst)
            }
            HexInsn::System(hex_decode::SystemOperation::Tlb(op)) => {
                let mut fields = Vec::new();
                if let Some([low, _]) = op.entry {
                    fields
                        .push(json!({"letter":"s","bits":[20,19,18,17,16],"value":low,"width":5}));
                }
                if let Some(key) = op.argument {
                    fields.push(if op.entry.is_some() {
                        json!({"letter":"t","bits":[12,11,10,9,8],"value":key,"width":5})
                    } else {
                        json!({"letter":"s","bits":[20,19,18,17,16],"value":key,"width":5})
                    });
                }
                if let Some(dst) = op.result {
                    fields.push(json!({"letter":"d","bits":[4,3,2,1,0],"value":dst,"width":5}));
                }
                Value::Array(fields)
            }
            HexInsn::System(_) => json!([]),
            HexInsn::SupervisorTransfer(transfer) => {
                use hex_decode::SupervisorOperation::*;
                match transfer.operation {
                    SetPriority { predicate } => json!([
                        {"letter":"s","bits":[20,19,18,17,16],"value":transfer.gpr,"width":5},
                        {"letter":"t","bits":[9,8],"value":predicate,"width":2},
                    ]),
                    Interrupt(op) => {
                        use hex_decode::InterruptOperation::*;
                        let src = match op {
                            ReadAssignment { src } => src,
                            ReadMask { thread } => thread,
                            _ => transfer.gpr,
                        };
                        let mut fields = vec![
                            json!({"letter":"s","bits":[20,19,18,17,16],"value":src,"width":5}),
                        ];
                        if let WriteMask { predicate } = op {
                            fields.push(
                                json!({"letter":"t","bits":[9,8],"value":predicate,"width":2}),
                            );
                        }
                        if transfer.writes_gpr() {
                            fields.push(json!({"letter":"d","bits":[4,3,2,1,0],"value":transfer.gpr,"width":5}));
                        }
                        Value::Array(fields)
                    }
                    Read => json!([
                        {"letter":"s","bits":[22,21,20,19,18,17,16],"value":transfer.system,"width":7},
                        {"letter":"d","bits":[4,3,2,1,0],"value":transfer.gpr,"width":5},
                    ]),
                    Write => json!([
                        {"letter":"s","bits":[20,19,18,17,16],"value":transfer.gpr,"width":5},
                        {"letter":"d","bits":[6,5,4,3,2,1,0],"value":transfer.system,"width":7},
                    ]),
                    Swap => json!([
                        {"letter":"x","bits":[20,19,18,17,16],"value":transfer.gpr,"width":5},
                    ]),
                }
            }
            HexInsn::GuestTransfer(transfer) => {
                let (src, dst) = transfer.operands();
                json!([
                    {"letter":"s","bits":[20,19,18,17,16],"value":src,"width":5},
                    {"letter":"d","bits":[4,3,2,1,0],"value":dst,"width":5},
                ])
            }
            _ => hex_fields(word),
        };
        valid_order &= transfers.accept(&decoded.insn, decoded.opcode, opts.hexagon_isa);
        let vector_new_source = match &decoded.insn {
            HexInsn::VStore {
                src,
                new_value: true,
                ..
            } => {
                let resolved = transfers.vector_source();
                let reg = match resolved {
                    Some(hex_decode::VectorSource::Register(reg)) => Some(reg),
                    _ => None,
                };
                Some(
                    json!({"field":src,"register":reg,"gather":resolved == Some(hex_decode::VectorSource::Gather)}),
                )
            }
            _ => None,
        };
        let cf = hex_control_flow(&decoded.insn, opts.pc, end_pc);
        if !is_fallthrough(&cf) {
            control_effects.push(cf.clone());
        }
        decoded_ops.push(json!({
            "offset": idx * 4,
            "pc": hex_u64(word_pc),
            "word": hex_u32(word),
            "parse_bits": parse,
            "opcode": match decoded.insn {
                HexInsn::Rte => Some("J2_rte"),
                HexInsn::Breakpoint => Some("Y2_break"),
                HexInsn::Trace(trace)=>Some(trace.opcode()),
                HexInsn::Trap1 { .. } => Some("J2_trap1"),
                HexInsn::System(op) => Some(op.opcode()),
                HexInsn::SupervisorTransfer(transfer) => Some(transfer.opcode()),
                HexInsn::GuestTransfer(transfer) => Some(transfer.opcode()),
                _ => decoded.opcode.map(hex_opcode::opcode_name),
            },
            "op": match &decoded.insn {
                HexInsn::Generated(op) => hex_opcode::opcode_name(op.opcode).to_owned(),
                insn => format!("{insn:?}"),
            },
            "used_ext": decoded.used_ext,
            "scalar_new_source": source,
            "vector_new_source": vector_new_source,
            "fields": fields,
            "control_flow": cf,
        }));

        immext = match decoded.insn {
            HexInsn::ImmExt { value } => Some(value),
            _ => None,
        };

        if parse == 0x3 {
            end_seen = true;
            if consumed_words * 4 != bytes.len() {
                warnings.push("bytes_after_packet_end");
            }
            break;
        }
    }

    if let Some(error) = transfers.system_error {
        warnings.push(error.warning());
    } else if transfers.invalid_guest_group {
        warnings.push("invalid_guest_register_packet");
    } else if let Some(error) = transfers.extension_error {
        warnings.push(error.warning());
    } else if transfers.invalid_temporary_group {
        warnings.push("multiple_hvx_temporaries");
    } else if let Some(error) = transfers.issue_error {
        warnings.push(error.warning());
    } else if transfers.invalid_vector_source {
        warnings.push("unresolved_vector_new_value");
    } else if end_seen && let Some(error) = transfers.predicate_error() {
        valid_order = false;
        warnings.push(error.warning());
    } else if end_seen && !transfers.valid_histogram() {
        valid_order = false;
        warnings.push("invalid_hvx_histogram_packet");
    } else if !valid_order {
        warnings.push("illegal_packet_control_flow");
    }
    let (loop0_end, loop1_end) = hex_decode::loop_ends(first_parse, second_parse);
    if end_seen && valid_order && (loop0_end || loop1_end) {
        let mut loops = Vec::new();
        for (index, enabled) in [(0, loop0_end), (1, loop1_end)] {
            if enabled {
                loops.push(json!({"count":format!("lc{index}"),"target":format!("sa{index}")}));
            }
        }
        control_effects.push(json!({
            "kind":"cond_indirect_branch",
            "loop_ends":loops,
            "fallthrough":hex_u64(end_pc),
        }));
    }
    let smir = if opts.include_smir {
        lift_smir(SourceArch::Hexagon, &bytes[..consumed_words * 4], opts)
    } else {
        json!({"available": false, "reason": "disabled"})
    };

    Ok(json!({
        "isa": "hexagon",
        "hexagon_isa": format!("{:?}", opts.hexagon_isa),
        "endian": format!("{:?}", opts.hexagon_endian).to_lowercase(),
        "pc": hex_u64(opts.pc),
        "input": input_json(bytes),
        "decoded_ops": decoded_ops,
        "packet_flags": {
            "word_count": consumed_words,
            "parse_bits": parse_bits,
            "end_seen": end_seen,
            "complete": end_seen && consumed_words * 4 == bytes.len(),
            "has_duplex": has_duplex,
            "first_parse": first_parse,
            "second_parse": second_parse,
            "loop0_end": loop0_end,
            "loop1_end": loop1_end,
            "warnings": warnings,
        },
        "control_flow": packet_control_flow(control_effects, valid_order),
        "smir": smir,
        "side_effects": side_effects_not_run(),
    }))
}

/// Lift one complete ordinary-word packet. A single lifter/context retains
/// extender, producer, packet-PC and predicate state across its words. An error
/// rejects the complete result; callers never receive a successfully lifted
/// prefix after a later unsupported instruction.
pub(super) fn lift_packet(
    bytes: &[u8],
    options: &OracleOptions,
    context: &mut LiftContext,
) -> Result<LiftResult, LiftError> {
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return Err(LiftError::Incomplete {
            addr: options.pc,
            have: bytes.len(),
            need: (bytes.len() / 4 + 1) * 4,
        });
    }
    let mut lifter = HexagonLifter::new(options.hexagon_isa);
    let mut packet = LiftResult::fallthrough(Vec::new(), 0);
    for (index, chunk) in bytes.chunks_exact(4).enumerate() {
        let pc = u64::from((options.pc as u32).wrapping_add(index as u32 * 4));
        if index == 4 {
            return Err(LiftError::Unsupported {
                addr: pc,
                mnemonic: "Hexagon packet longer than four words".into(),
            });
        }
        let word = word_from_bytes(chunk, options.hexagon_endian);
        let parse = (word >> 14) & 3;
        let lifted = lifter.lift_insn(pc, &word.to_le_bytes(), context)?;
        if lifted.control_flow.ends_block() {
            packet.branch_targets = lifted.branch_targets;
            packet.control_flow = lifted.control_flow;
        }
        packet.ops.extend(lifted.ops);
        packet.bytes_consumed += 4;
        if matches!(parse, 0 | 3) {
            for (index, operation) in packet.ops.iter_mut().enumerate() {
                operation.id = OpId(index as u16);
            }
            return Ok(packet);
        }
    }
    Err(LiftError::Incomplete {
        addr: options.pc.wrapping_add(packet.bytes_consumed as u64),
        have: packet.bytes_consumed,
        need: packet.bytes_consumed + 4,
    })
}

fn hex_control_flow(insn: &HexInsn, packet_pc: u64, end_pc: u64) -> Value {
    let relative = |offset: i32| {
        let target = (packet_pc as u32).wrapping_add(offset as u32) & !3;
        hex_u64(u64::from(target))
    };
    match insn {
        HexInsn::Jump { offset } => json!({
            "kind": "branch",
            "target": relative(*offset),
        }),
        HexInsn::JumpCond {
            offset,
            pred,
            sense,
            pred_new,
        } => json!({
            "kind": "cond_branch",
            "target": relative(*offset),
            "fallthrough": hex_u64(end_pc),
            "predicate": pred,
            "sense": sense,
            "pred_new": pred_new,
        }),
        HexInsn::JumpReg { src } => json!({"kind": "indirect_branch", "reg": format!("r{src}")}),
        HexInsn::JumpRegCond {
            src,
            pred,
            sense,
            pred_new,
        } => json!({
            "kind": "cond_indirect_branch",
            "reg": format!("r{src}"),
            "fallthrough": hex_u64(end_pc),
            "predicate": pred,
            "sense": sense,
            "pred_new": pred_new,
        }),
        HexInsn::JumpRegZero { src, kind, offset } => json!({
            "kind": "cond_branch",
            "condition": format!("{kind:?}"),
            "src": format!("r{src}"),
            "target": relative(*offset),
            "fallthrough": hex_u64(end_pc),
        }),
        HexInsn::JumpSet { dst, value, offset } => json!({
            "kind": "branch",
            "target": relative(*offset),
            "writes": format!("r{dst} = {value:?}"),
        }),
        HexInsn::Call { offset, pred } => json!({
            "kind": if pred.is_some() { "cond_call" } else { "call" },
            "target": relative(*offset),
            "fallthrough": hex_u64(end_pc),
            "predicate": pred.map(|p| format!("{p:?}")),
        }),
        HexInsn::CallReg { src, pred } => json!({
            "kind": if pred.is_some() { "cond_indirect_call" } else { "indirect_call" },
            "reg": format!("r{src}"),
            "fallthrough": hex_u64(end_pc),
            "predicate": pred.map(|p| format!("{p:?}")),
        }),
        HexInsn::DeallocReturn { pred, .. } => json!({
            "kind": if pred.is_some() { "cond_return" } else { "return" },
            "predicate": pred.map(|p| format!("{p:?}")),
        }),
        HexInsn::CompoundCmpJump {
            kind,
            src1,
            src2,
            sense,
            new_value,
            offset,
            write_pred,
        } => json!({
            "kind": "cond_branch",
            "condition": format!("{kind:?}"),
            "src1": src1,
            "src2": src2,
            "sense": sense,
            "new_value": new_value,
            "write_pred": write_pred,
            "target": relative(*offset),
            "fallthrough": hex_u64(end_pc),
        }),
        HexInsn::Trap1 { reg, imm } => json!({
            "kind": "syscall", "trap": "trap1", "register": reg, "immediate": imm
        }),
        HexInsn::Rte => json!({"kind":"return","reg":"elr"}),
        HexInsn::Trap0 { imm } => json!({"kind": "syscall", "trap": "trap0", "immediate": imm}),
        HexInsn::LoopStartReg {
            loop_id,
            start_offset,
            count_reg,
            lpcfg,
        } => json!({
            "kind": "loop_setup",
            "loop_id": loop_id,
            "start": relative(*start_offset),
            "count_reg": count_reg,
            "lpcfg": lpcfg,
        }),
        HexInsn::LoopStartImm {
            loop_id,
            start_offset,
            count,
            lpcfg,
        } => json!({
            "kind": "loop_setup",
            "loop_id": loop_id,
            "start": relative(*start_offset),
            "count": count,
            "lpcfg": lpcfg,
        }),
        HexInsn::Unknown(_) => json!({"kind": "unknown"}),
        _ => fallthrough_json(end_pc),
    }
}

fn packet_control_flow(effects: Vec<Value>, valid_order: bool) -> Value {
    if effects.is_empty() {
        json!({"kind": "fallthrough"})
    } else if effects.len() == 1 {
        effects.into_iter().next().unwrap()
    } else if valid_order
        && effects.len() == 2
        && effects[0]["kind"] == "cond_branch"
        && matches!(
            effects[1]["kind"].as_str(),
            Some("branch" | "cond_branch" | "call" | "cond_call")
        )
    {
        json!({"kind":"packet_multi", "selection":"first_taken", "effects":effects})
    } else {
        json!({"kind": "packet_multi", "effects": effects})
    }
}

fn hex_fields(word: u32) -> Value {
    let Some(decoded) = hex_opcode::decode_word(word) else {
        return Value::Array(Vec::new());
    };
    let fields = decoded
        .fields
        .iter()
        .map(|field| {
            let letter = char::from(field.letter).to_string();
            let value = decoded.field(field.letter);
            json!({
                "letter": letter,
                "bits": field.bits,
                "value": value.map(|v| v.value),
                "width": value.map(|v| v.bits),
            })
        })
        .collect::<Vec<_>>();
    Value::Array(fields)
}

fn word_from_bytes(bytes: &[u8], endian: Endianness) -> u32 {
    let arr = [bytes[0], bytes[1], bytes[2], bytes[3]];
    match endian {
        Endianness::Little => u32::from_le_bytes(arr),
        Endianness::Big => u32::from_be_bytes(arr),
    }
}

fn is_fallthrough(cf: &Value) -> bool {
    cf.get("kind").and_then(Value::as_str) == Some("fallthrough")
}

fn cache_index_fields(index: u8, value: Option<u8>, dst: Option<u8>) -> Value {
    let mut fields = vec![json!({"letter":"s","bits":[20,19,18,17,16],"value":index,"width":5})];
    if let Some(t) = value {
        fields.push(json!({"letter":"t","bits":[12,11,10,9,8],"value":t,"width":5}));
    }
    if let Some(d) = dst {
        fields.push(json!({"letter":"d","bits":[4,3,2,1,0],"value":d,"width":5}));
    }
    Value::Array(fields)
}
