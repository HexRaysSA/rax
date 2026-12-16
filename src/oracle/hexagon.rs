//! Hexagon packet decoding and shared static/seeded packet lifting.

use super::*;
use crate::smir::lift::{LiftError, LiftResult};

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

pub(super) fn supervisor_json(op: crate::smir::ir::ops::HexagonSupervisorOp) -> Value {
    use crate::smir::ir::ops::HexagonSupervisorOp::*;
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

pub(super) fn trace_json(trace: crate::isa::hexagon::HexagonTraceInstruction) -> Value {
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

pub(super) fn hvx_arithmetic_json(op: crate::smir::ir::ops::HvxArithmeticOp<VReg>) -> Value {
    use crate::smir::ir::ops::{HvxArithmeticOp::*, HvxBinary, HvxQInputs};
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

pub(super) fn hvx_convert_json(op: crate::smir::ir::ops::HvxConvertOp<VReg>) -> Value {
    use crate::smir::ir::ops::HvxConvertOp::*;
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

pub(super) fn hvx_memory_json(op: &crate::smir::ir::ops::HvxMemoryOp) -> Value {
    use crate::smir::ir::ops::HvxAccess;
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

pub(super) fn hvx_indexed_json(op: &crate::smir::ir::ops::HvxIndexedOp) -> Value {
    use crate::smir::ir::ops::{HvxIndexedAccess, HvxOffsets};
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
