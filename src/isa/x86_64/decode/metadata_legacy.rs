use super::*;

pub(super) fn packed_xmm_operands(
    ctx: &mut InsnContext,
    address_bits: u32,
    long_mode: bool,
    writes: bool,
) -> Option<Vec<Operand>> {
    let raw_rm = ctx.peek_u8().ok()? & 7;
    let (group, _, mut rm) = modrm(ctx, address_bits, 16, long_mode)?;
    if rm.kind == OperandKind::Register {
        rm.reg = format!("xmm{}", raw_rm | ctx.rex_b());
        rm.width_bits = 128;
    }
    let xmm = Operand {
        kind: OperandKind::Register,
        reg: format!("xmm{}", group | ctx.rex_r()),
        width_bits: 128,
        read: true,
        write: writes,
        ..Operand::default()
    };
    Some(vec![xmm, rm])
}

pub(super) fn fixed_legacy(
    ctx: &mut InsnContext,
    op: u8,
    bits: u32,
    width: u8,
    near: u8,
    address_bits: u32,
    out: &mut Instruction,
    unsupported: &mut bool,
) -> Option<()> {
    out.mnemonic = match op {
        0x06 | 0x0e | 0x16 | 0x1e if bits != 64 => "push",
        0x07 | 0x17 | 0x1f if bits != 64 => "pop",
        0x27 if bits != 64 => "daa",
        0x2f if bits != 64 => "das",
        0x37 if bits != 64 => "aaa",
        0x3f if bits != 64 => "aas",
        0x60 if bits != 64 => "pusha",
        0x61 if bits != 64 => "popa",
        0x98 => match width {
            2 => "cbw",
            4 => "cwde",
            _ => "cdqe",
        },
        0x99 => match width {
            2 => "cwd",
            4 => "cdq",
            _ => "cqo",
        },
        0x9b => "wait",
        0x9c => "pushf",
        0x9d => "popf",
        0x9e => "sahf",
        0x9f => "lahf",
        0xc9 => "leave",
        0xcc => "int3",
        0xce if bits != 64 => "into",
        0xd6 if bits != 64 => "salc",
        0xd7 => "xlat",
        0xf1 => "int1",
        0xf4 => "hlt",
        0xf5 => "cmc",
        0xf8 => "clc",
        0xf9 => "stc",
        0xfa => "cli",
        0xfb => "sti",
        0xfc => "cld",
        0xfd => "std",
        0x6c => "insb",
        0x6d => {
            if width == 2 {
                "insw"
            } else {
                "insd"
            }
        }
        0x6e => "outsb",
        0x6f => {
            if width == 2 {
                "outsw"
            } else {
                "outsd"
            }
        }
        0xa4 => "movsb",
        0xa5 => match width {
            2 => "movsw",
            4 => "movsd",
            _ => "movsq",
        },
        0xa6 => "cmpsb",
        0xa7 => match width {
            2 => "cmpsw",
            4 => "cmpsd",
            _ => "cmpsq",
        },
        0xaa => "stosb",
        0xab => match width {
            2 => "stosw",
            4 => "stosd",
            _ => "stosq",
        },
        0xac => "lodsb",
        0xad => match width {
            2 => "lodsw",
            4 => "lodsd",
            _ => "lodsq",
        },
        0xae => "scasb",
        0xaf => match width {
            2 => "scasw",
            4 => "scasd",
            _ => "scasq",
        },
        0xec | 0xed => "in",
        0xee | 0xef => "out",
        0xe4 | 0xe5 | 0xe6 | 0xe7 => {
            out.operands.push(immediate(ctx, 1, false)?);
            if op < 0xe6 { "in" } else { "out" }
        }
        0xcd => {
            out.operands.push(immediate(ctx, 1, false)?);
            "int"
        }
        0xd4 | 0xd5 if bits != 64 => {
            out.operands.push(immediate(ctx, 1, false)?);
            if op == 0xd4 { "aam" } else { "aad" }
        }
        0xc8 => {
            out.operands.push(immediate(ctx, 2, false)?);
            out.operands.push(immediate(ctx, 1, false)?);
            "enter"
        }
        0x9a | 0xea if bits != 64 => {
            out.operands.push(immediate(ctx, width, false)?);
            out.operands.push(immediate(ctx, 2, false)?);
            // The selector names a descriptor, so the linear target is not
            // static: classify as indirect, as rax_decode reports far pointers.
            out.flow = if op == 0x9a {
                Flow::IndirectCall
            } else {
                Flow::IndirectJump
            };
            if op == 0x9a { "callf" } else { "jmpf" }
        }
        0xa0..=0xa3 => {
            if ctx.has_rex2() {
                if op != 0xa1 {
                    return None;
                }
                out.mnemonic = "jmpabs".into();
                out.flow = Flow::Branch;
                out.target = Some(ctx.consume_u64().ok()?);
                out.operands.push(Operand {
                    kind: OperandKind::Target,
                    value: out.target.unwrap(),
                    width_bits: 64,
                    read: true,
                    ..Default::default()
                });
                return Some(());
            }
            let size = if op & 1 == 0 { 1 } else { width };
            let address = immediate(ctx, (address_bits / 8) as u8, false)?.value;
            let mem = Operand {
                kind: OperandKind::Memory,
                width_bits: size as u32 * 8,
                address_bits,
                displacement: address,
                read: op < 0xa2,
                write: op >= 0xa2,
                segment: match ctx.segment_override {
                    Some(0x26) => "es",
                    Some(0x2e) => "cs",
                    Some(0x36) => "ss",
                    Some(0x3e) => "ds",
                    Some(0x64) => "fs",
                    Some(0x65) => "gs",
                    _ => "ds",
                }
                .into(),
                ..Default::default()
            };
            let reg = reg_operand(0, size, ctx.has_any_rex(), op >= 0xa2, op < 0xa2);
            out.operands = if op < 0xa2 {
                vec![reg, mem]
            } else {
                vec![mem, reg]
            };
            "mov"
        }
        0x63 => {
            // SDM Vol.2B MOVSX/MOVSXD: the REX.W destination is 64-bit,
            // but its source remains 32-bit. The other long-mode forms copy
            // equal-width 16/32-bit operands. Legacy opcode 63 is still ARPL.
            let source_width = if bits == 64 { width.min(4) } else { 2 };
            let (group, reg, rm) = modrm(ctx, address_bits, source_width, bits == 64)?;
            if bits == 64 {
                let destination = reg_operand(
                    group | ctx.any_rex_r(),
                    width,
                    ctx.has_any_rex(),
                    false,
                    true,
                );
                out.operands = vec![destination, rm];
                "movsxd"
            } else {
                out.operands = vec![reg, rm];
                out.operands_complete = false;
                "arpl"
            }
        }
        0xd9 | 0xdd => {
            let (group, _, memory) = modrm(ctx, address_bits, 2, bits == 64)?;
            if memory.kind != OperandKind::Memory {
                *unsupported = true;
                return None;
            }
            let mnemonic = match (op, group) {
                (0xd9, 5) => "fldcw",
                (0xd9, 7) => "fnstcw",
                (0xdd, 7) => "fnstsw",
                _ => {
                    *unsupported = true;
                    return None;
                }
            };
            let load = mnemonic == "fldcw";
            out.operands.push(read_write(memory, load, !load));
            mnemonic
        }
        0xc4 | 0xc5 | 0x62 if bits != 64 => {
            if ctx.peek_u8().ok()? & 0xc0 == 0xc0 {
                *unsupported = true;
                return None;
            }
            let (_, reg, rm) = modrm(ctx, address_bits, width, bits == 64)?;
            if rm.kind != OperandKind::Memory {
                return None;
            }
            out.operands = vec![reg, rm];
            out.operands_complete = false;
            match op {
                0xc4 => "les",
                0xc5 => "lds",
                _ => "bound",
            }
        }
        _ => {
            *unsupported = true;
            return None;
        }
    }
    .into();
    if matches!(op, 0xcc | 0xcd | 0xce | 0xf1 | 0xf4) {
        out.flow = Flow::Trap;
    }
    if matches!(op, 0x9c) {
        out.stack_pointer_increment = -(near as i32);
    }
    if matches!(op, 0x9d) {
        out.stack_pointer_increment = near as i32;
    }
    if matches!(op,0x06|0x07|0x0e|0x16|0x17|0x1e|0x1f|0x60|0x61|0x6c..=0x6f|0xa4..=0xa7|0xaa..=0xaf|0xec..=0xef|0xd7|0x9a|0xea)
    {
        out.operands_complete = false;
    }
    Some(())
}

pub(super) fn decode_0f(
    ctx: &mut InsnContext,
    address_bits: u32,
    width: u8,
    near: u8,
    out: &mut Instruction,
    relative: &mut Option<u64>,
    branch_bits: &mut u32,
    lockable: &mut bool,
    unsupported: &mut bool,
) -> Option<()> {
    let op = ctx.consume_u8().ok()?;
    let rex = ctx.has_any_rex();
    out.mnemonic = match op {
        0x80..=0x8f => {
            *relative = Some(immediate(ctx, near.min(4), true)?.value);
            *branch_bits = near as u32 * 8;
            out.flow = Flow::Conditional;
            JCC[(op & 15) as usize]
        }
        0x90..=0x9f => {
            let (_, _, rm) = modrm(ctx, address_bits, 1, *branch_bits == 64)?;
            out.operands.push(read_write(rm, false, true));
            SETCC[(op & 15) as usize]
        }
        0x40..=0x4f => {
            let (_, reg, rm) = modrm(ctx, address_bits, width, *branch_bits == 64)?;
            let mut dst = read_write(reg, true, true);
            dst.conditional = true;
            out.operands = vec![dst, rm];
            CMOV[(op & 15) as usize]
        }
        0x54..=0x57
        | 0x60..=0x6d
        | 0x74..=0x76
        | 0xd1..=0xd5
        | 0xd8..=0xe5
        | 0xe8..=0xef
        | 0xf1..=0xf6
        | 0xf8..=0xfe => {
            let prefix = u8::from(ctx.operand_size_override);
            let names = packed_binary_mnemonics(1, prefix, op)
                .or_else(|| packed_uniform_shift_mnemonics(1, prefix, op));
            let Some((name, _)) = names.filter(|_| ctx.rep_prefix.is_none() && !ctx.has_rex2())
            else {
                *unsupported = true;
                return None;
            };
            out.operands = packed_xmm_operands(ctx, address_bits, *branch_bits == 64, true)?;
            name
        }
        0x2c | 0x2d
            if !ctx.has_rex2()
                && !ctx.operand_size_override
                && matches!(ctx.rep_prefix, Some(0xf2 | 0xf3)) =>
        {
            let long_mode = *branch_bits == 64;
            let double = ctx.rep_prefix == Some(0xf2);
            out.operands = scalar_integer_conversion_operands(
                ctx,
                address_bits,
                long_mode,
                if long_mode && ctx.rex_w() { 8 } else { 4 },
                if double { 8 } else { 4 },
            )?;
            match (op == 0x2c, double) {
                (false, false) => "cvtss2si",
                (false, true) => "cvtsd2si",
                (true, false) => "cvttss2si",
                (true, true) => "cvttsd2si",
            }
        }
        0x2a | 0x5a
            if !ctx.has_rex2()
                && !ctx.operand_size_override
                && matches!(ctx.rep_prefix, Some(0xf2 | 0xf3)) =>
        {
            let long_mode = *branch_bits == 64;
            let integer = op == 0x2a;
            let f2 = ctx.rep_prefix == Some(0xf2);
            let wide = if integer {
                long_mode && ctx.rex_w()
            } else {
                f2
            };
            out.operands = scalar_vector_conversion_operands(
                ctx,
                address_bits,
                long_mode,
                if wide { 8 } else { 4 },
                integer,
                None,
            )?;
            match (integer, f2) {
                (true, false) => "cvtsi2ss",
                (true, true) => "cvtsi2sd",
                (false, false) => "cvtss2sd",
                (false, true) => "cvtsd2ss",
            }
        }
        0x10..=0x13
        | 0x16
        | 0x17
        | 0x28
        | 0x29
        | 0x2b
        | 0x5a
        | 0x5b
        | 0x6e
        | 0x6f
        | 0x7e
        | 0x7f
        | 0xd6
        | 0xe6
        | 0xe7
            if !ctx.has_rex2() =>
        {
            let duplicate = match (ctx.operand_size_override, ctx.rep_prefix) {
                (false, Some(0xf2)) => packed_duplicate_move(3, op),
                (false, Some(0xf3)) => packed_duplicate_move(2, op),
                _ => None,
            };
            let (load, size, vector_rm) = match (op, ctx.operand_size_override, ctx.rep_prefix) {
                _ if let Some((_, _, size)) = duplicate => (true, size, true),
                (0x10 | 0x11 | 0x28 | 0x29, _, None) => (op & 1 == 0, 16, true),
                (0x12 | 0x13 | 0x16 | 0x17, _, None) => (op & 1 == 0, 8, true),
                (0x2b, _, None) | (0xe7, true, None) => (false, 16, true),
                (0x10 | 0x11, false, Some(0xf3)) => (op == 0x10, 4, true),
                (0x10 | 0x11, false, Some(0xf2)) => (op == 0x10, 8, true),
                (0x5a, false, None) => (true, 8, true),
                (0x5a, true, None) => (true, 16, true),
                (0x5b, _, None)
                | (0xe6, true, None)
                | (0x5b, false, Some(0xf3))
                | (0xe6, false, Some(0xf2)) => (true, 16, true),
                (0xe6, false, Some(0xf3)) => (true, 8, true),
                (0x6e | 0x7e, true, None) => (op == 0x6e, if ctx.rex_w() { 8 } else { 4 }, false),
                (0x7e, false, Some(0xf3)) => (true, 8, true),
                (0xd6, true, None) => (false, 8, true),
                (0x6f | 0x7f, true, None) | (0x6f | 0x7f, false, Some(0xf3)) => {
                    (op == 0x6f, 16, true)
                }
                _ => {
                    *unsupported = true;
                    return None;
                }
            };
            let raw_rm = ctx.peek_u8().ok()? & 7;
            let (group, _, mut rm) = modrm(ctx, address_bits, size, *branch_bits == 64)?;
            let lane_move = duplicate.is_none() && matches!(op, 0x12 | 0x13 | 0x16 | 0x17);
            if lane_move && rm.kind != OperandKind::Memory {
                // The unprefixed register alternatives are MOVHLPS/MOVLHPS.
                *unsupported = load && !ctx.operand_size_override;
                return None;
            }
            if matches!(op, 0x2b | 0xe7) && rm.kind != OperandKind::Memory {
                return None;
            }
            let mut xmm = Operand {
                kind: OperandKind::Register,
                reg: format!("xmm{}", group | ctx.rex_r()),
                width_bits: 128,
                read: true,
                ..Default::default()
            };
            if vector_rm && rm.kind == OperandKind::Register {
                let rm_index = raw_rm | ctx.rex_b();
                rm.reg = format!("xmm{rm_index}");
                rm.width_bits = 128;
            }
            // A legacy register-to-register scalar move keeps the old upper
            // part of its XMM destination. A memory load clears that part.
            let merge = load && lane_move
                || rm.kind == OperandKind::Register && matches!((op, size), (0x10 | 0x11, 4 | 8));
            if load {
                xmm = read_write(xmm, merge, true);
                out.operands = vec![xmm, rm];
            } else {
                out.operands = vec![read_write(rm, merge, true), xmm];
            }
            match (op, size, ctx.operand_size_override) {
                _ if let Some((name, _, _)) = duplicate => name,
                (0x10 | 0x11, 4, _) => "movss",
                (0x10 | 0x11, 8, _) => "movsd",
                (0x10 | 0x11, 16, false) => "movups",
                (0x10 | 0x11, 16, true) => "movupd",
                (0x12 | 0x13, 8, false) => "movlps",
                (0x12 | 0x13, 8, true) => "movlpd",
                (0x16 | 0x17, 8, false) => "movhps",
                (0x16 | 0x17, 8, true) => "movhpd",
                (0x28 | 0x29, 16, false) => "movaps",
                (0x28 | 0x29, 16, true) => "movapd",
                (0x2b, 16, false) => "movntps",
                (0x2b, 16, true) => "movntpd",
                (0x5a, 8, false) => "cvtps2pd",
                (0x5a, 16, true) => "cvtpd2ps",
                (0x5b, 16, true) => "cvtps2dq",
                (0x5b, 16, false) if ctx.rep_prefix.is_none() => "cvtdq2ps",
                (0x5b, 16, false) => "cvttps2dq",
                (0xe6, 8, false) => "cvtdq2pd",
                (0xe6, 16, false) => "cvtpd2dq",
                (0xe6, 16, true) => "cvttpd2dq",
                (0xe7, 16, true) => "movntdq",
                (_, 16, true) => "movdqa",
                (_, 16, false) => "movdqu",
                (_, 8, _) => "movq",
                _ => "movd",
            }
        }
        0xc3 => {
            if ctx.operand_size_override || ctx.rep_prefix.is_some() || ctx.has_rex2() {
                return None;
            }
            // The 32-bit store is the default even in a 16-bit code segment.
            let width = if ctx.rex_w() { 8 } else { 4 };
            let (_, reg, rm) = modrm(ctx, address_bits, width, *branch_bits == 64)?;
            if rm.kind != OperandKind::Memory {
                return None;
            }
            out.operands = vec![read_write(rm, false, true), reg];
            "movnti"
        }
        0xc8..=0xcf => {
            out.operands.push(reg_operand(
                (op & 7) | ctx.any_rex_b(),
                width,
                rex,
                true,
                true,
            ));
            "bswap"
        }
        0x70 if !ctx.has_rex2() => {
            let prefix = match (ctx.operand_size_override, ctx.rep_prefix) {
                (true, None) => 1,
                (false, Some(0xf3)) => 2,
                (false, Some(0xf2)) => 3,
                _ => {
                    *unsupported = true;
                    return None;
                }
            };
            let (name, _) = packed_unary_shuffle_mnemonics(prefix)?;
            out.operands = packed_xmm_operands(ctx, address_bits, *branch_bits == 64, true)?;
            out.operands[0].read = false;
            out.operands.push(immediate(ctx, 1, false)?);
            name
        }
        0xc4 | 0xc6 | 0x3a if ctx.rep_prefix.is_none() && !ctx.has_rex2() => {
            let (map, opcode) = if op == 0x3a {
                (3, ctx.consume_u8().ok()?)
            } else {
                (1, op)
            };
            let prefix = u8::from(ctx.operand_size_override);
            if (map, prefix) == (3, 1) && (0x60..=0x63).contains(&opcode) {
                let wide_lengths = *branch_bits == 64 && ctx.rex_w();
                return packed_string_compare(
                    ctx,
                    address_bits,
                    *branch_bits,
                    opcode,
                    wide_lengths,
                    false,
                    out,
                );
            }
            if prefix == 1
                && let Some(transfer) =
                    XmmElementMove::opcode(map, opcode, *branch_bits == 64 && ctx.rex_w())
            {
                out.mnemonic = transfer.legacy.into();
                return transfer.memory_operands(
                    ctx,
                    address_bits,
                    *branch_bits == 64,
                    None,
                    out,
                    unsupported,
                );
            }
            let (name, destination_read) = if (map, prefix, opcode) == (3, 1, 0xdf) {
                ("aeskeygenassist", false)
            } else if (map, prefix, opcode) == (3, 1, 0x44) {
                ("pclmulqdq", true)
            } else if let Some((name, _)) = packed_immediate_shuffle_mnemonics(map, prefix, opcode)
            {
                (name, true)
            } else {
                *unsupported = true;
                return None;
            };
            out.operands = packed_xmm_operands(ctx, address_bits, *branch_bits == 64, true)?;
            out.operands[0].read = destination_read;
            out.operands.push(immediate(ctx, 1, false)?);
            name
        }
        0x38 => match ctx.consume_u8().ok()? {
            0xdb if ctx.operand_size_override && ctx.rep_prefix.is_none() && !ctx.has_rex2() => {
                out.operands = packed_xmm_operands(ctx, address_bits, *branch_bits == 64, true)?;
                out.operands[0].read = false;
                "aesimc"
            }
            0x2a if ctx.operand_size_override && ctx.rep_prefix.is_none() && !ctx.has_rex2() => {
                out.operands = packed_xmm_operands(ctx, address_bits, *branch_bits == 64, true)?;
                if out.operands[1].kind != OperandKind::Memory {
                    return None;
                }
                out.operands[0].read = false;
                "movntdqa"
            }
            map_opcode @ (0x10 | 0x14 | 0x15)
                if ctx.operand_size_override && ctx.rep_prefix.is_none() && !ctx.has_rex2() =>
            {
                out.operands = packed_xmm_operands(ctx, address_bits, *branch_bits == 64, true)?;
                out.operands.push(Operand {
                    kind: OperandKind::Register,
                    reg: "xmm0".into(),
                    width_bits: 128,
                    read: true,
                    ..Operand::default()
                });
                match map_opcode {
                    0x10 => "pblendvb",
                    0x14 => "blendvps",
                    _ => "blendvpd",
                }
            }
            map_opcode @ 0x1c..=0x1e
                if ctx.operand_size_override && ctx.rep_prefix.is_none() && !ctx.has_rex2() =>
            {
                out.operands = packed_xmm_operands(ctx, address_bits, *branch_bits == 64, true)?;
                out.operands[0].read = false;
                packed_absolute_mnemonics(map_opcode)?.0
            }
            map_opcode @ (0x20..=0x25 | 0x30..=0x35)
                if ctx.operand_size_override && ctx.rep_prefix.is_none() && !ctx.has_rex2() =>
            {
                let (name, _, source_size) = packed_widening(map_opcode)?;
                out.operands = packed_xmm_operands(ctx, address_bits, *branch_bits == 64, true)?;
                out.operands[0].read = false;
                if out.operands[1].kind == OperandKind::Memory {
                    out.operands[1].width_bits = u32::from(source_size) * 8;
                }
                name
            }
            map_opcode @ (0x00..=0x0b | 0x17 | 0x28..=0x29 | 0x2b | 0x37..=0x40 | 0xdc..=0xdf)
                if ctx.operand_size_override && ctx.rep_prefix.is_none() && !ctx.has_rex2() =>
            {
                let writes = map_opcode != 0x17;
                out.operands = packed_xmm_operands(ctx, address_bits, *branch_bits == 64, writes)?;
                if writes {
                    packed_binary_mnemonics(2, 1, map_opcode)?.0
                } else {
                    "ptest"
                }
            }
            0xf6 if ctx.rex2.is_none() => {
                let mnemonic = match ctx.rep_prefix {
                    Some(0xf3) => "adox",
                    None if ctx.operand_size_override => "adcx",
                    _ => {
                        *unsupported = true;
                        return None;
                    }
                };
                // Intel SDM Vol. 2A: 66 selects ADCX, whose default operand
                // size is still 32 bits in every code mode.
                let width = if ctx.rex_w() { 8 } else { 4 };
                let (_, reg, rm) = modrm(ctx, address_bits, width, *branch_bits == 64)?;
                out.operands = vec![read_write(reg, true, true), rm];
                mnemonic
            }
            map_opcode @ (0xf0 | 0xf1) if ctx.rep_prefix == Some(0xf2) && ctx.rex2.is_none() => {
                let source_width = if map_opcode == 0xf0 { 1 } else { width };
                let destination_width = if ctx.rex_w() { 8 } else { 4 };
                let (group, _, rm) = modrm(ctx, address_bits, source_width, *branch_bits == 64)?;
                out.operands = vec![
                    reg_operand(group | ctx.any_rex_r(), destination_width, rex, true, true),
                    rm,
                ];
                "crc32"
            }
            map_opcode @ (0xf0 | 0xf1) if ctx.rep_prefix != Some(0xf2) => {
                let (_, reg, rm) = modrm(ctx, address_bits, width, *branch_bits == 64)?;
                if rm.kind != OperandKind::Memory {
                    return None;
                }
                out.operands = if map_opcode == 0xf0 {
                    vec![read_write(reg, false, true), rm]
                } else {
                    vec![read_write(rm, false, true), reg]
                };
                "movbe"
            }
            _ => {
                *unsupported = true;
                return None;
            }
        },
        0xb6 | 0xb7 | 0xbe | 0xbf => {
            let m = ctx.peek_u8().ok()?;
            let (_, mut reg, rm) = modrm(
                ctx,
                address_bits,
                if op & 1 == 0 { 1 } else { 2 },
                *branch_bits == 64,
            )?;
            reg.reg = register(((m >> 3) & 7) | ctx.any_rex_r(), width, rex);
            reg.width_bits = width as u32 * 8;
            out.operands = vec![read_write(reg, false, true), rm];
            if op < 0xbe { "movzx" } else { "movsx" }
        }
        0xaf => {
            let (_, reg, rm) = modrm(ctx, address_bits, width, *branch_bits == 64)?;
            out.operands = vec![read_write(reg, true, true), rm];
            "imul"
        }
        0xa3 | 0xab | 0xb3 | 0xbb => {
            let (_, reg, rm) = modrm(ctx, address_bits, width, *branch_bits == 64)?;
            *lockable = op != 0xa3 && rm.kind == OperandKind::Memory;
            out.operands = vec![read_write(rm, true, op != 0xa3), reg];
            match op {
                0xa3 => "bt",
                0xab => "bts",
                0xb3 => "btr",
                _ => "btc",
            }
        }
        0xba => {
            let (group, _, rm) = modrm(ctx, address_bits, width, *branch_bits == 64)?;
            if group < 4 {
                return None;
            }
            *lockable = group != 4 && rm.kind == OperandKind::Memory;
            out.operands = vec![read_write(rm, true, group != 4), immediate(ctx, 1, false)?];
            ["bt", "bts", "btr", "btc"][(group - 4) as usize]
        }
        0xa4 | 0xa5 | 0xac | 0xad => {
            let (_, reg, rm) = modrm(ctx, address_bits, width, *branch_bits == 64)?;
            out.operands = vec![read_write(rm, true, true), reg];
            out.operands.push(if op & 1 == 0 {
                immediate(ctx, 1, false)?
            } else {
                reg_operand(1, 1, rex, true, false)
            });
            if op < 0xac { "shld" } else { "shrd" }
        }
        0xbc | 0xbd => {
            let (_, reg, rm) = modrm(ctx, address_bits, width, *branch_bits == 64)?;
            out.operands = vec![read_write(reg, false, true), rm];
            match (op, ctx.rep_prefix) {
                (0xbc, Some(0xf3)) => "tzcnt",
                (0xbd, Some(0xf3)) => "lzcnt",
                (0xbc, _) => "bsf",
                _ => "bsr",
            }
        }
        0xb8 if ctx.rep_prefix == Some(0xf3) => {
            let (_, reg, rm) = modrm(ctx, address_bits, width, *branch_bits == 64)?;
            out.operands = vec![read_write(reg, false, true), rm];
            "popcnt"
        }
        0xb0 | 0xb1 | 0xc0 | 0xc1 => {
            let (_, reg, rm) = modrm(
                ctx,
                address_bits,
                if op & 1 == 0 { 1 } else { width },
                *branch_bits == 64,
            )?;
            *lockable = rm.kind == OperandKind::Memory;
            out.operands = vec![
                read_write(rm, true, true),
                read_write(reg, true, op >= 0xc0),
            ];
            if op < 0xc0 { "cmpxchg" } else { "xadd" }
        }
        0xc7 if !ctx.rex2_w() => {
            let wide = ctx.rex_w();
            let (group, _, rm) = modrm(
                ctx,
                address_bits,
                if wide { 16 } else { 8 },
                *branch_bits == 64,
            )?;
            if group != 1 {
                *unsupported = true;
                return None;
            }
            if rm.kind != OperandKind::Memory {
                return None;
            }
            *lockable = true;
            out.operands.push(read_write(rm, true, true));
            if wide { "cmpxchg16b" } else { "cmpxchg8b" }
        }
        0x1f => {
            let (group, _, _) = modrm(ctx, address_bits, width, *branch_bits == 64)?;
            if group != 0 {
                return None;
            }
            "nop"
        }
        0x05 => {
            out.flow = Flow::Syscall;
            "syscall"
        }
        0x07 => {
            out.flow = Flow::Syscall;
            "sysret"
        }
        0x34 => {
            out.flow = Flow::Syscall;
            "sysenter"
        }
        0x35 => {
            out.flow = Flow::Syscall;
            "sysexit"
        }
        0x0b => {
            out.flow = Flow::Trap;
            "ud2"
        }
        0xb9 => {
            modrm(ctx, address_bits, width, *branch_bits == 64)?;
            out.flow = Flow::Trap;
            "ud1"
        }
        0xff => {
            modrm(ctx, address_bits, width, *branch_bits == 64)?;
            out.flow = Flow::Trap;
            "ud0"
        }
        0x06 => "clts",
        0x08 => "invd",
        0x09 => "wbinvd",
        0x0e => "femms",
        0x30 => "wrmsr",
        0x31 => "rdtsc",
        0x32 => "rdmsr",
        0x33 => "rdpmc",
        0x37 => "getsec",
        0x77 => "emms",
        0xa2 => "cpuid",
        0xae if matches!((ctx.peek_u8().ok()? >> 3) & 7, 2 | 3) => {
            if ctx.operand_size_override || ctx.rep_prefix.is_some() || ctx.has_rex2() {
                return None;
            }
            mxcsr_operand(ctx, address_bits, *branch_bits == 64, false, out)?
        }
        0xaa => "rsm",
        0xa0 | 0xa8 => {
            out.operands_complete = false;
            "push"
        }
        0xa1 | 0xa9 => {
            out.operands_complete = false;
            "pop"
        }
        0x1e if ctx.rep_prefix == Some(0xf3) => match ctx.consume_u8().ok()? {
            0xfa => "endbr64",
            0xfb => "endbr32",
            _ => return None,
        },
        _ => {
            *unsupported = true;
            return None;
        }
    }
    .into();
    Some(())
}
