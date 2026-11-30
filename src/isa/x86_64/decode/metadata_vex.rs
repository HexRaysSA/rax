//! Stateless projection of supported VEX-encoded instructions.
use super::*;

pub(super) fn decode_xmm_transfer(
    ctx: &mut InsnContext,
    lead: u8,
    bits: u32,
    address_bits: u32,
    out: &mut Instruction,
    unsupported: &mut bool,
) -> Option<()> {
    // Intel SDM Vol. 2A 2.3.2-2.3.5. The raw bytes catch a REX prefix
    // discarded by the generic prefix parser when another prefix followed it.
    if ctx.bytes[..ctx.cursor - 1]
        .iter()
        .any(|byte| !matches!(byte, 0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 | 0x67))
    {
        return None;
    }
    let vex = ctx.consume_u8().ok()?;
    let (extensions, flags, map) = if lead == 0xc4 {
        let flags = ctx.consume_u8().ok()?;
        let map = vex & 0x1f;
        if !matches!(map, 1..=3) {
            *unsupported = true;
            return None;
        }
        ((!vex >> 5) & 7, flags, map)
    } else {
        ((!vex >> 5) & 4, vex & 0x7f, 1)
    };
    let opcode = ctx.consume_u8().ok()?;
    if (map, opcode) == (1, 0xae) && matches!((ctx.peek_u8().ok()? >> 3) & 7, 2 | 3) {
        // NP, VEX.L=0 and encoded vvvv=1111b. VEX.W is ignored.
        if flags & 0x7f != 0x78 {
            return None;
        }
        ctx.rex = (bits == 64).then_some(0x40 | extensions);
        out.mnemonic = mxcsr_operand(ctx, address_bits, bits == 64, true, out)?.into();
        return Some(());
    }
    if (map, flags & 3) == (3, 1) && (0x60..=0x63).contains(&opcode) {
        // VEX.L must be clear and the encoded vvvv field must be all ones.
        if flags & 0x7c != 0x78 {
            return None;
        }
        ctx.rex = (bits == 64).then_some(0x40 | extensions);
        let wide_lengths = bits == 64 && flags & 0x80 != 0;
        return packed_string_compare(ctx, address_bits, bits, opcode, wide_lengths, true, out);
    }
    let pp = flags & 3;
    if matches!((map, opcode, pp), (1, 0x2c | 0x2d, 2 | 3)) {
        // Encoded vvvv must be 1111b. Intel recommends L=0 for these forms.
        if flags & 0x7c != 0x78 {
            return None;
        }
        let long_mode = bits == 64;
        ctx.rex = long_mode.then_some(0x40 | extensions);
        let double = pp == 3;
        out.operands = scalar_integer_conversion_operands(
            ctx,
            address_bits,
            long_mode,
            if long_mode && flags & 0x80 != 0 { 8 } else { 4 },
            if double { 8 } else { 4 },
        )?;
        out.mnemonic = match (opcode == 0x2c, double) {
            (false, false) => "vcvtss2si",
            (false, true) => "vcvtsd2si",
            (true, false) => "vcvttss2si",
            (true, true) => "vcvttsd2si",
        }
        .into();
        return Some(());
    }
    if matches!((map, opcode, pp), (1, 0x2a | 0x5a, 2 | 3)) {
        // Intel specifies LIG and cautions against L=1 across generations.
        if flags & 4 != 0 {
            return None;
        }
        let long_mode = bits == 64;
        ctx.rex = long_mode.then_some(0x40 | extensions);
        let integer = opcode == 0x2a;
        let wide = if integer {
            long_mode && flags & 0x80 != 0
        } else {
            pp == 3
        };
        let merge = (!flags >> 3) & if long_mode { 15 } else { 7 };
        out.operands = scalar_vector_conversion_operands(
            ctx,
            address_bits,
            long_mode,
            if wide { 8 } else { 4 },
            integer,
            Some(merge),
        )?;
        out.mnemonic = match (integer, pp == 3) {
            (true, false) => "vcvtsi2ss",
            (true, true) => "vcvtsi2sd",
            (false, false) => "vcvtss2sd",
            (false, true) => "vcvtsd2ss",
        }
        .into();
        return Some(());
    }
    if matches!((map, opcode), (2, 0x13) | (3, 0x1d)) {
        // Intel SDM: VEX.W0, 66 and encoded vvvv=1111b. L selects
        // four or eight lanes. The half operand is m64/m128 or XMM.
        if flags & !4 != 0x79 {
            return None;
        }
        let widen = map == 2;
        let wide = flags & 4 != 0;
        ctx.rex = (bits == 64).then_some(0x40 | extensions);
        let raw_rm = ctx.peek_u8().ok()? & 7;
        let (group, _, mut half) = modrm(ctx, address_bits, if wide { 16 } else { 8 }, bits == 64)?;
        if half.kind == OperandKind::Register {
            half.reg = format!("xmm{}", raw_rm | ctx.any_rex_b());
            half.width_bits = 128;
        }
        let vector = Operand {
            kind: OperandKind::Register,
            reg: format!(
                "{}{}",
                if wide { "ymm" } else { "xmm" },
                group | ctx.any_rex_r()
            ),
            width_bits: if wide { 256 } else { 128 },
            read: !widen,
            write: widen,
            ..Operand::default()
        };
        if widen {
            out.mnemonic = "vcvtph2ps".into();
            out.operands = vec![vector, half];
        } else {
            out.mnemonic = "vcvtps2ph".into();
            out.operands = vec![
                read_write(half, false, true),
                vector,
                immediate(ctx, 1, false)?,
            ];
        }
        out.flow = Flow::Next;
        return Some(());
    }
    if matches!(
        (map, opcode, pp),
        (2, 0xf2 | 0xf3, 0) | (2, 0xf5, 0 | 2 | 3) | (2, 0xf6, 3) | (2, 0xf7, _) | (3, 0xf0, 3)
    ) {
        if flags & 4 != 0 || (opcode == 0xf0 && flags & 0x78 != 0x78) {
            return None;
        }
        ctx.rex = (bits == 64).then_some(0x40 | extensions);
        let size = if bits == 64 && flags & 0x80 != 0 {
            8
        } else {
            4
        };
        let vvvv_mask = if bits == 64 { 15 } else { 7 };
        let vvvv = (!flags >> 3) & vvvv_mask;
        let (group, reg, rm) = modrm(ctx, address_bits, size, bits == 64)?;
        let operand = reg_operand(vvvv, size, true, true, false);
        let (mnemonic, operands) = match (opcode, pp) {
            (0xf2, _) => ("andn", vec![read_write(reg, false, true), operand, rm]),
            (0xf7, 0) => ("bextr", vec![read_write(reg, false, true), rm, operand]),
            (0xf7, 1) => ("shlx", vec![read_write(reg, false, true), rm, operand]),
            (0xf7, 2) => ("sarx", vec![read_write(reg, false, true), rm, operand]),
            (0xf7, 3) => ("shrx", vec![read_write(reg, false, true), rm, operand]),
            (0xf0, 3) => (
                "rorx",
                vec![read_write(reg, false, true), rm, immediate(ctx, 1, false)?],
            ),
            (0xf5, 0) => ("bzhi", vec![read_write(reg, false, true), rm, operand]),
            (0xf5, 2) => ("pext", vec![read_write(reg, false, true), operand, rm]),
            (0xf5, 3) => ("pdep", vec![read_write(reg, false, true), operand, rm]),
            (0xf6, 3) => (
                "mulx",
                vec![
                    read_write(reg, false, true),
                    read_write(operand, false, true),
                    rm,
                ],
            ),
            _ => {
                let mnemonic = match group {
                    1 => "blsr",
                    2 => "blsmsk",
                    3 => "blsi",
                    _ => return None,
                };
                (mnemonic, vec![read_write(operand, false, true), rm])
            }
        };
        out.mnemonic = mnemonic.into();
        out.operands = operands;
        out.flow = Flow::Next;
        return Some(());
    }
    let duplicate = match map {
        1 => packed_duplicate_move(flags & 3, opcode),
        _ => None,
    };
    // Intel SDM Vol. 2C, VBROADCAST and VPBROADCAST (VEX encodings).
    let broadcast = match (map, opcode) {
        (2, 0x18) => Some(("vbroadcastss", 4, false)),
        (2, 0x19) => Some(("vbroadcastsd", 8, true)),
        (2, 0x1a) => Some(("vbroadcastf128", 16, true)),
        (2, 0x58) => Some(("vpbroadcastd", 4, false)),
        (2, 0x59) => Some(("vpbroadcastq", 8, false)),
        (2, 0x5a) => Some(("vbroadcasti128", 16, true)),
        (2, 0x78) => Some(("vpbroadcastb", 1, false)),
        (2, 0x79) => Some(("vpbroadcastw", 2, false)),
        _ => None,
    };
    if let Some((_, _, ymm_only)) = broadcast
        && (flags & 0x83 != 1 || ymm_only && flags & 4 == 0)
    {
        return None;
    }
    if flags & 3 == 1
        && let Some(transfer) = XmmElementMove::opcode(map, opcode, bits == 64 && flags & 0x80 != 0)
    {
        if flags & 4 != 0 || (!transfer.insert && flags & 0x78 != 0x78) {
            return None;
        }
        ctx.rex = (bits == 64).then_some(0x40 | extensions);
        let register_mask = if bits == 64 { 15 } else { 7 };
        let merge = transfer.insert.then_some((!flags >> 3) & register_mask);
        out.mnemonic = transfer.vex.into();
        return transfer.memory_operands(ctx, address_bits, bits == 64, merge, out, unsupported);
    }
    let lane_transfer = match (map, opcode) {
        (3, 0x18) => Some(("vinsertf128", true)),
        (3, 0x38) => Some(("vinserti128", true)),
        (3, 0x19) => Some(("vextractf128", false)),
        (3, 0x39) => Some(("vextracti128", false)),
        _ => None,
    };
    if let Some((mnemonic, insert)) = lane_transfer {
        // Intel SDM Vol. 2C: VEX.256.66.0F3A.W0, reserved vvvv on extraction.
        if flags & 0x87 != 5 || (!insert && flags & 0x78 != 0x78) {
            return None;
        }
        ctx.rex = (bits == 64).then_some(0x40 | extensions);
        let raw_rm = ctx.peek_u8().ok()? & 7;
        let (group, _, mut rm) = modrm(ctx, address_bits, 16, bits == 64)?;
        if rm.kind == OperandKind::Register {
            rm.reg = format!("xmm{}", raw_rm | ctx.any_rex_b());
            rm.width_bits = 128;
        }
        let vector = Operand {
            kind: OperandKind::Register,
            reg: format!("ymm{}", group | ctx.any_rex_r()),
            width_bits: 256,
            read: !insert,
            write: insert,
            ..Operand::default()
        };
        let control = immediate(ctx, 1, false)?;
        out.mnemonic = mnemonic.into();
        out.operands = if insert {
            // Outside 64-bit mode, the high register-select bit is ignored for 3-byte VEX.
            let register_mask = if bits == 64 { 15 } else { 7 };
            let vvvv = (!flags >> 3) & register_mask;
            let merge = Operand {
                reg: format!("ymm{vvvv}"),
                read: true,
                write: false,
                ..vector.clone()
            };
            vec![vector, merge, rm, control]
        } else {
            vec![read_write(rm, false, true), vector, control]
        };
        out.flow = Flow::Next;
        return Some(());
    }
    let streaming_load = (map, flags & 3, opcode) == (2, 1, 0x2a);
    let uniform_shift = packed_uniform_shift_mnemonics(map, flags & 3, opcode);
    let immediate_shuffle = match (map, flags & 0x87, opcode) {
        (3, 1 | 5, 0x02) => Some("vpblendd"),
        (3, 5, 0x06) => Some("vperm2f128"),
        (3, 5, 0x46) => Some("vperm2i128"),
        _ => packed_immediate_shuffle_mnemonics(map, flags & 3, opcode).map(|(_, vex)| vex),
    };
    let carryless_multiply = ((map, flags & 3, opcode) == (3, 1, 0x44)).then_some("vpclmulqdq");
    let register_blend = match (map, flags & 0x83, opcode) {
        (3, 1, 0x4a) => Some("vblendvps"),
        (3, 1, 0x4b) => Some("vblendvpd"),
        (3, 1, 0x4c) => Some("vpblendvb"),
        _ => None,
    };
    let unary_shuffle = match (map, flags & 0x87, opcode) {
        (3, 0x85, 0x00) => Some("vpermq"),
        (3, 0x85, 0x01) => Some("vpermpd"),
        (3, 1 | 5, 0x04) => Some("vpermilps"),
        (3, 1 | 5, 0x05) => Some("vpermilpd"),
        (1, _, 0x70) => packed_unary_shuffle_mnemonics(flags & 3).map(|(_, vex)| vex),
        _ => None,
    };
    let indexed_permutation = match (map, flags & 0x87, opcode) {
        (2, 1 | 5, 0x0c) => Some("vpermilps"),
        (2, 1 | 5, 0x0d) => Some("vpermilpd"),
        (2, 5, 0x16) => Some("vpermps"),
        (2, 5, 0x36) => Some("vpermd"),
        _ => None,
    };
    let absolute = if map == 2 && flags & 3 == 1 {
        packed_absolute_mnemonics(opcode).map(|(_, vex)| vex)
    } else {
        None
    };
    let aes_transform = match (map, flags & 3, opcode) {
        (2, 1, 0xdb) => Some(("vaesimc", false)),
        (3, 1, 0xdf) => Some(("vaeskeygenassist", true)),
        _ => None,
    };
    let widening = if map == 2 && flags & 3 == 1 {
        packed_widening(opcode).map(|(_, name, source_size)| (name, source_size))
    } else {
        None
    };
    // Intel SDM Vol. 2C, VPSLLVD/Q, VPSRAVD, VPSRLVD/Q.
    let variable_shift = match (map, flags & 3, flags & 0x80 != 0, opcode) {
        (2, 1, false, 0x45) => Some("vpsrlvd"),
        (2, 1, true, 0x45) => Some("vpsrlvq"),
        (2, 1, false, 0x46) => Some("vpsravd"),
        (2, 1, false, 0x47) => Some("vpsllvd"),
        (2, 1, true, 0x47) => Some("vpsllvq"),
        _ => None,
    };
    let binary = uniform_shift
        .or_else(|| packed_binary_mnemonics(map, flags & 3, opcode))
        .map(|(_, vex)| vex)
        .or(variable_shift)
        .or(indexed_permutation)
        .or(immediate_shuffle)
        .or(carryless_multiply)
        .or(register_blend);
    let bit_test = match (map, flags & 3, opcode) {
        (2, 1, 0x17) => Some("vptest"),
        (2, 1, 0x0e) if flags & 0x80 == 0 => Some("vtestps"),
        (2, 1, 0x0f) if flags & 0x80 == 0 => Some("vtestpd"),
        _ => None,
    };
    let wide = bits == 64 && flags & 0x80 != 0;
    let (load, mut size, vector_rm) = match (flags & 3, opcode) {
        _ if binary.is_some()
            || bit_test.is_some()
            || unary_shuffle.is_some()
            || absolute.is_some()
            || widening.is_some()
            || aes_transform.is_some()
            || duplicate.is_some()
            || broadcast.is_some()
            || streaming_load =>
        {
            (true, 16, true)
        }
        _ if map != 1 => {
            *unsupported = true;
            return None;
        }
        (1, 0x6e) => (true, if wide { 8 } else { 4 }, false),
        (1, 0x7e) => (false, if wide { 8 } else { 4 }, false),
        (2, 0x7e) => (true, 8, true),
        (1, 0xd6) => (false, 8, true),
        (0 | 1, 0x10 | 0x11 | 0x28 | 0x29) => (opcode & 1 == 0, 16, true),
        (0 | 1, 0x12 | 0x13 | 0x16 | 0x17) => (opcode & 1 == 0, 8, true),
        (0 | 1, 0x2b) | (1, 0xe7) => (false, 16, true),
        (0 | 1, 0x5a) => (true, 16, true), // Packed precision conversions, WIG.
        (0..=2, 0x5b) => (true, 16, true), // Packed dword/binary32 conversions, WIG.
        (1..=3, 0xe6) => (true, 16, true), // Packed dword/binary64 conversions, WIG.
        (2, 0x10 | 0x11) => (opcode == 0x10, 4, true),
        (3, 0x10 | 0x11) => (opcode == 0x10, 8, true),
        (1 | 2, 0x6f | 0x7f) => (opcode == 0x6f, 16, true),
        _ => {
            *unsupported = true;
            return None;
        }
    };
    let scalar_float = matches!(opcode, 0x10 | 0x11) && matches!(size, 4 | 8);
    let lane_move = map == 1 && duplicate.is_none() && matches!(opcode, 0x12 | 0x13 | 0x16 | 0x17);
    let modrm_byte = ctx.peek_u8().ok()?;
    if scalar_float && modrm_byte >> 6 == 3 {
        // The three-register form uses vvvv and merges two sources.
        *unsupported = true;
        return None;
    }
    if lane_move && modrm_byte >> 6 == 3 {
        *unsupported = load && flags & 3 == 0;
        return None;
    }
    let explicit_source = lane_move && load || binary.is_some();
    let vvvv = !flags >> 3 & 15;
    if explicit_source && bits != 64 && vvvv >= 8 || !explicit_source && vvvv != 0 {
        return None;
    }
    if flags & 4 != 0 {
        if size != 16 || aes_transform.is_some() {
            // Scalar floating moves and the AES transforms require L=0.
            *unsupported = scalar_float;
            return None;
        }
        size = 32;
    }
    ctx.rex = (bits == 64).then_some(0x40 | extensions);
    let raw_rm = modrm_byte & 7;
    let widen_to_64 = matches!((map, opcode, pp), (1, 0x5a, 0) | (1, 0xe6, 2));
    // Uniform shifts always encode an XMM or m128 count, including VEX.256.
    let rm_size = if let Some((_, source_size, _)) = broadcast {
        source_size
    } else if let Some((_, source_size)) = widening {
        source_size * (size / 16)
    } else if let Some((_, _, source_size)) = duplicate
        && size == 16
    {
        source_size
    } else if uniform_shift.is_some() {
        16
    } else if widen_to_64 {
        size / 2
    } else {
        size
    };
    let (group, _, mut rm) = modrm(ctx, address_bits, rm_size, bits == 64)?;
    if (streaming_load
        || broadcast.is_some_and(|(_, source_size, _)| source_size == 16)
        || map == 1 && matches!(opcode, 0x2b | 0xe7))
        && rm.kind != OperandKind::Memory
    {
        return None;
    }
    let (bank, register_width) = if size == 32 {
        ("ymm", 256)
    } else {
        ("xmm", 128)
    };
    if vector_rm && rm.kind == OperandKind::Register {
        let (rm_bank, rm_width) = if uniform_shift.is_some()
            || widening.is_some()
            || broadcast.is_some()
            || widen_to_64
        {
            ("xmm", 128)
        } else {
            (bank, register_width)
        };
        rm.width_bits = rm_width;
        rm.reg = format!("{rm_bank}{}", raw_rm | ctx.any_rex_b());
    }
    let (destination_bank, destination_width) =
        if map == 1 && matches!(opcode, 0x5a | 0xe6) && !widen_to_64 {
            ("xmm", 128)
        } else {
            (bank, register_width)
        };
    let vector = Operand {
        kind: OperandKind::Register,
        reg: format!("{destination_bank}{}", group | ctx.any_rex_r()),
        width_bits: destination_width,
        read: !load || bit_test.is_some(),
        write: load && bit_test.is_none(),
        ..Operand::default()
    };
    out.operands = if explicit_source {
        let source = Operand {
            reg: format!("{bank}{vvvv}"),
            read: true,
            write: false,
            ..vector.clone()
        };
        vec![vector, source, rm]
    } else if load {
        vec![vector, rm]
    } else {
        vec![read_write(rm, false, true), vector]
    };
    if immediate_shuffle.is_some()
        || carryless_multiply.is_some()
        || unary_shuffle.is_some()
        || aes_transform.is_some_and(|(_, immediate)| immediate)
    {
        out.operands.push(immediate(ctx, 1, false)?);
    }
    if register_blend.is_some() {
        let mask = (ctx.consume_u8().ok()? >> 4) & if bits == 64 { 15 } else { 7 };
        out.operands.push(Operand {
            kind: OperandKind::Register,
            reg: format!("{bank}{mask}"),
            width_bits: register_width,
            read: true,
            ..Operand::default()
        });
    }
    out.mnemonic = match (opcode, size, flags & 3) {
        _ if let Some(name) = bit_test => name,
        _ if let Some(name) = binary => name,
        _ if let Some(name) = unary_shuffle.or(absolute) => name,
        _ if let Some((name, _)) = widening => name,
        _ if let Some((name, _)) = aes_transform => name,
        _ if let Some((_, name, _)) = duplicate => name,
        _ if let Some((name, _, _)) = broadcast => name,
        _ if streaming_load => "vmovntdqa",
        (0x10 | 0x11, 4, 2) => "vmovss",
        (0x10 | 0x11, 8, 3) => "vmovsd",
        (0x10 | 0x11, 16 | 32, 0) => "vmovups",
        (0x10 | 0x11, 16 | 32, 1) => "vmovupd",
        (0x12 | 0x13, 8, 0) => "vmovlps",
        (0x12 | 0x13, 8, 1) => "vmovlpd",
        (0x16 | 0x17, 8, 0) => "vmovhps",
        (0x16 | 0x17, 8, 1) => "vmovhpd",
        (0x28 | 0x29, 16 | 32, 0) => "vmovaps",
        (0x28 | 0x29, 16 | 32, 1) => "vmovapd",
        (0x2b, 16 | 32, 0) => "vmovntps",
        (0x2b, 16 | 32, 1) => "vmovntpd",
        (0xe7, 16 | 32, 1) => "vmovntdq",
        (0x5a, 16 | 32, 0) => "vcvtps2pd",
        (0x5a, 16 | 32, 1) => "vcvtpd2ps",
        (0x5b, 16 | 32, 0) => "vcvtdq2ps",
        (0x5b, 16 | 32, 1) => "vcvtps2dq",
        (0x5b, 16 | 32, 2) => "vcvttps2dq",
        (0xe6, 16 | 32, 3) => "vcvtpd2dq",
        (0xe6, 16 | 32, 1) => "vcvttpd2dq",
        (0xe6, 16 | 32, 2) => "vcvtdq2pd",
        (_, 16 | 32, 1) => "vmovdqa",
        (_, 16 | 32, _) => "vmovdqu",
        (_, 8, _) => "vmovq",
        _ => "vmovd",
    }
    .into();
    Some(())
}
