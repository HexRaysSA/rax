//! Architectural encoding and register-group validation for RVV data operations.
//!
//! These checks run before the data-path dispatcher mutates architectural state.
//! Keeping them together makes the direct interpreter and the opaque SMIR/JIT
//! helper paths reject the same reserved encodings at the same guest frontier.

use super::{Insn, Op, Trap, VectorUnit};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Emul {
    numerator: u8,
    denominator: u8,
}

impl Emul {
    fn from_vtype(vtype: u64) -> Option<Self> {
        match vtype & 0x7 {
            0b000 => Some(Self::new(1, 1)),
            0b001 => Some(Self::new(2, 1)),
            0b010 => Some(Self::new(4, 1)),
            0b011 => Some(Self::new(8, 1)),
            0b101 => Some(Self::new(1, 8)),
            0b110 => Some(Self::new(1, 4)),
            0b111 => Some(Self::new(1, 2)),
            0b100 => None,
            _ => None,
        }
    }

    fn new(mut numerator: u8, mut denominator: u8) -> Self {
        while numerator % 2 == 0 && denominator % 2 == 0 {
            numerator /= 2;
            denominator /= 2;
        }
        Self {
            numerator,
            denominator,
        }
    }

    fn widen(self) -> Self {
        Self::new(self.numerator * 2, self.denominator)
    }

    fn narrow(self, factor: u8) -> Self {
        Self::new(self.numerator, self.denominator * factor)
    }

    fn scale(self, numerator: u8, denominator: u8) -> Self {
        Self::new(self.numerator * numerator, self.denominator * denominator)
    }

    fn is_at_least_one(self) -> bool {
        self.numerator >= self.denominator
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RegisterGroup {
    first: u8,
    count: u8,
}

impl RegisterGroup {
    fn for_emul(first: u8, emul: Emul) -> Option<Self> {
        // RVV reserves any instruction whose effective register group is larger
        // than eight vector registers or smaller than the minimum fractional
        // LMUL supported by this ELEN=64 implementation (1/8).
        if u16::from(emul.numerator) > 8 * u16::from(emul.denominator)
            || u16::from(emul.denominator) > 8 * u16::from(emul.numerator)
        {
            return None;
        }

        // Fractional EMUL occupies a fraction of one named architectural
        // register and therefore has no multi-register alignment constraint.
        let count = if emul.numerator < emul.denominator {
            1
        } else {
            if emul.numerator % emul.denominator != 0 {
                return None;
            }
            emul.numerator / emul.denominator
        };
        if first % count != 0 || first.checked_add(count)? > 32 {
            return None;
        }
        Some(Self { first, count })
    }

    fn overlaps(self, other: Self) -> bool {
        let self_end = self.first + self.count;
        let other_end = other.first + other.count;
        self.first < other_end && other.first < self_end
    }

    fn last(self) -> u8 {
        self.first + self.count - 1
    }
}

#[inline]
fn illegal(insn: &Insn) -> Trap {
    Trap::illegal(insn.raw)
}

fn current_lmul(cpu: &VectorUnit<'_>, insn: &Insn) -> Result<Emul, Trap> {
    Emul::from_vtype(cpu.vtype).ok_or_else(|| illegal(insn))
}

fn same_width_group(cpu: &VectorUnit<'_>, insn: &Insn, first: u8) -> Result<RegisterGroup, Trap> {
    RegisterGroup::for_emul(first, current_lmul(cpu, insn)?).ok_or_else(|| illegal(insn))
}

fn validate_slide_up(cpu: &VectorUnit<'_>, insn: &Insn) -> Result<(), Trap> {
    let destination = same_width_group(cpu, insn, insn.rd)?;
    let source = same_width_group(cpu, insn, insn.rs2)?;
    if destination.overlaps(source) {
        return Err(illegal(insn));
    }
    Ok(())
}

fn validate_narrowing(cpu: &VectorUnit<'_>, insn: &Insn) -> Result<(), Trap> {
    let lmul = current_lmul(cpu, insn)?;
    let destination = RegisterGroup::for_emul(insn.rd, lmul).ok_or_else(|| illegal(insn))?;
    let source = RegisterGroup::for_emul(insn.rs2, lmul.widen()).ok_or_else(|| illegal(insn))?;

    // A narrow destination may overlap the lowest-numbered part of its wide
    // source group. Any other overlap is reserved.
    if destination.overlaps(source) && destination.first != source.first {
        return Err(illegal(insn));
    }

    let has_vector_amount =
        insn.funct3 == 0b000 && matches!(insn.op, Op::Vnsrl | Op::Vnsra | Op::Vnclipu | Op::Vnclip);
    if has_vector_amount {
        // The shift amounts have the narrow EEW, so they cannot share a
        // register with the wide source.
        let amounts = RegisterGroup::for_emul(insn.rs1, lmul).ok_or_else(|| illegal(insn))?;
        if amounts.overlaps(source) {
            return Err(illegal(insn));
        }
    }
    Ok(())
}

fn validate_wider_destination_overlap(
    insn: &Insn,
    destination: RegisterGroup,
    source: RegisterGroup,
    source_emul: Emul,
) -> Result<(), Trap> {
    // For a wider destination, overlap is legal only when the narrow source
    // has EMUL >= 1 and occupies the highest-numbered part of the destination.
    if destination.overlaps(source)
        && (!source_emul.is_at_least_one() || destination.last() != source.last())
    {
        return Err(illegal(insn));
    }
    Ok(())
}

fn validate_widening_data(
    cpu: &VectorUnit<'_>,
    insn: &Insn,
    wide_vs2: bool,
    vector_vs1: bool,
    destination_is_source: bool,
) -> Result<(), Trap> {
    let narrow_emul = current_lmul(cpu, insn)?;
    let wide_emul = narrow_emul.widen();
    let destination = RegisterGroup::for_emul(insn.rd, wide_emul).ok_or_else(|| illegal(insn))?;

    let vs2_emul = if wide_vs2 { wide_emul } else { narrow_emul };
    let vs2 = RegisterGroup::for_emul(insn.rs2, vs2_emul).ok_or_else(|| illegal(insn))?;
    if !wide_vs2 {
        if destination_is_source && destination.overlaps(vs2) {
            // A destructive widening accumulate would otherwise read the same
            // register at both the wide destination EEW and the narrow source
            // EEW, which is a reserved source-operand combination.
            return Err(illegal(insn));
        }
        validate_wider_destination_overlap(insn, destination, vs2, vs2_emul)?;
    }

    if vector_vs1 {
        let vs1 = RegisterGroup::for_emul(insn.rs1, narrow_emul).ok_or_else(|| illegal(insn))?;
        if (destination_is_source && destination.overlaps(vs1)) || (wide_vs2 && vs2.overlaps(vs1)) {
            // The first case is the other destructive-accumulate source. The
            // second would read a shared register through wide vs2 and narrow
            // vs1 in a `.w` form. Both use two EEWs for one source register.
            return Err(illegal(insn));
        }
        validate_wider_destination_overlap(insn, destination, vs1, narrow_emul)?;
    }
    Ok(())
}

fn validate_extension(cpu: &VectorUnit<'_>, insn: &Insn, factor: u8) -> Result<(), Trap> {
    let destination_emul = current_lmul(cpu, insn)?;
    let source_emul = destination_emul.narrow(factor);
    let destination =
        RegisterGroup::for_emul(insn.rd, destination_emul).ok_or_else(|| illegal(insn))?;
    let source = RegisterGroup::for_emul(insn.rs2, source_emul).ok_or_else(|| illegal(insn))?;
    validate_wider_destination_overlap(insn, destination, source, source_emul)
}

fn validate_reduction_source_group(cpu: &VectorUnit<'_>, insn: &Insn) -> Result<(), Trap> {
    // Reduction scalar operands in vd/vs1 may use any register regardless of
    // LMUL. The vector source in vs2 remains an LMUL-sized group and must be
    // aligned, in bounds, and no larger than eight registers.
    RegisterGroup::for_emul(insn.rs2, current_lmul(cpu, insn)?).ok_or_else(|| illegal(insn))?;
    Ok(())
}

fn validate_reduction(cpu: &VectorUnit<'_>, insn: &Insn) -> Result<(), Trap> {
    // Reductions are architecturally non-restartable. Their traps are always
    // reported at element zero, so a guest-supplied nonzero vstart is illegal.
    if cpu.vstart != 0 {
        return Err(illegal(insn));
    }
    validate_reduction_source_group(cpu, insn)
}

fn validate_same_width_integer_alu(
    cpu: &VectorUnit<'_>,
    insn: &Insn,
    vector_vector_funct3: u8,
) -> Result<(), Trap> {
    // Every same-width vector operand names the LMUL-sized register group.
    // Scalar/immediate forms retain only vd and vs2 as vector groups.
    same_width_group(cpu, insn, insn.rd)?;
    same_width_group(cpu, insn, insn.rs2)?;
    if insn.funct3 == vector_vector_funct3 {
        same_width_group(cpu, insn, insn.rs1)?;
    }
    Ok(())
}

fn validate_same_width_unary(cpu: &VectorUnit<'_>, insn: &Insn) -> Result<(), Trap> {
    same_width_group(cpu, insn, insn.rd)?;
    same_width_group(cpu, insn, insn.rs2)?;
    Ok(())
}

fn validate_mask_result(
    cpu: &VectorUnit<'_>,
    insn: &Insn,
    vector_vector_funct3: u8,
) -> Result<(), Trap> {
    let destination = RegisterGroup {
        first: insn.rd,
        count: 1,
    };
    let vs2 = same_width_group(cpu, insn, insn.rs2)?;
    if destination.overlaps(vs2) && destination.first != vs2.first {
        return Err(illegal(insn));
    }

    if insn.funct3 == vector_vector_funct3 {
        let vs1 = same_width_group(cpu, insn, insn.rs1)?;
        if destination.overlaps(vs1) && destination.first != vs1.first {
            return Err(illegal(insn));
        }
    }
    Ok(())
}

fn encoded_memory_width(insn: &Insn) -> Result<u8, Trap> {
    match insn.funct3 {
        0 => Ok(1),
        5 => Ok(2),
        6 => Ok(4),
        7 => Ok(8),
        _ => Err(illegal(insn)),
    }
}

fn memory_emul(cpu: &VectorUnit<'_>, insn: &Insn) -> Result<Emul, Trap> {
    let sew = u8::try_from(cpu.sew_bytes()).map_err(|_| illegal(insn))?;
    if !matches!(sew, 1 | 2 | 4 | 8) {
        return Err(illegal(insn));
    }
    Ok(current_lmul(cpu, insn)?.scale(encoded_memory_width(insn)?, sew))
}

fn validate_segment_data_groups(
    insn: &Insn,
    emul: Emul,
    fields: u8,
) -> Result<Vec<RegisterGroup>, Trap> {
    if u16::from(emul.numerator) * u16::from(fields) > 8 * u16::from(emul.denominator) {
        return Err(illegal(insn));
    }

    let first = RegisterGroup::for_emul(insn.rd, emul).ok_or_else(|| illegal(insn))?;
    let mut groups = Vec::with_capacity(usize::from(fields));
    for field in 0..fields {
        let register = insn
            .rd
            .checked_add(field.saturating_mul(first.count))
            .ok_or_else(|| illegal(insn))?;
        groups.push(RegisterGroup::for_emul(register, emul).ok_or_else(|| illegal(insn))?);
    }
    Ok(groups)
}

fn validate_indexed_memory_overlap(
    insn: &Insn,
    data_groups: &[RegisterGroup],
    data_emul: Emul,
    index: RegisterGroup,
    index_emul: Emul,
    is_load: bool,
) -> Result<(), Trap> {
    let same_eew = data_emul.numerator * index_emul.denominator
        == index_emul.numerator * data_emul.denominator;
    for data in data_groups {
        if !data.overlaps(index) || same_eew {
            continue;
        }

        // An indexed store reads both groups, so sharing a register at two
        // EEWs is always reserved. Loads use the ordinary destination/source
        // overlap rules for the data destination and index source.
        if !is_load {
            return Err(illegal(insn));
        }
        let data_is_narrower = data_emul.numerator * index_emul.denominator
            < index_emul.numerator * data_emul.denominator;
        let legal = if data_is_narrower {
            data.first == index.first
        } else {
            index_emul.is_at_least_one() && data.last() == index.last()
        };
        if !legal {
            return Err(illegal(insn));
        }
    }
    Ok(())
}

fn validate_vector_memory(cpu: &VectorUnit<'_>, insn: &Insn) -> Result<(), Trap> {
    match insn.op {
        Op::Vle | Op::Vse | Op::Vlse | Op::Vsse | Op::Vleff => {
            RegisterGroup::for_emul(insn.rd, memory_emul(cpu, insn)?)
                .ok_or_else(|| illegal(insn))?;
        }
        Op::Vlxei | Op::Vsxei => {
            let data_emul = current_lmul(cpu, insn)?;
            let data = same_width_group(cpu, insn, insn.rd)?;
            let index_emul = memory_emul(cpu, insn)?;
            let index =
                RegisterGroup::for_emul(insn.rs2, index_emul).ok_or_else(|| illegal(insn))?;
            validate_indexed_memory_overlap(
                insn,
                &[data],
                data_emul,
                index,
                index_emul,
                insn.op == Op::Vlxei,
            )?;
        }
        Op::Vlseg | Op::Vsseg => {
            let fields = ((insn.raw >> 29) & 7) as u8 + 1;
            let indexed = (insn.raw >> 26) & 3 & 1 != 0;
            let data_emul = if indexed {
                current_lmul(cpu, insn)?
            } else {
                memory_emul(cpu, insn)?
            };
            let data = validate_segment_data_groups(insn, data_emul, fields)?;
            if indexed {
                let index_emul = memory_emul(cpu, insn)?;
                let index =
                    RegisterGroup::for_emul(insn.rs2, index_emul).ok_or_else(|| illegal(insn))?;
                if insn.op == Op::Vlseg && data.iter().any(|group| group.overlaps(index)) {
                    // Indexed segment loads prohibit every destination/index
                    // overlap so a fault can be restarted without having
                    // overwritten an index needed by a later segment.
                    return Err(illegal(insn));
                }
                validate_indexed_memory_overlap(
                    insn,
                    &data,
                    data_emul,
                    index,
                    index_emul,
                    insn.op == Op::Vlseg,
                )?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn writes_nonmask_vector_destination(op: Op) -> bool {
    !matches!(
        op,
        // Stores and scalar-result operations do not write a vector group.
        Op::Vse
            | Op::Vsse
            | Op::Vsxei
            | Op::Vsseg
            | Op::Vsm
            | Op::Vsre
            | Op::VmvXS
            | Op::VfmvFS
            | Op::Vcpop
            | Op::Vfirst
            // These operations deliberately produce a single mask register.
            | Op::Vmseq
            | Op::Vmsne
            | Op::Vmsltu
            | Op::Vmslt
            | Op::Vmsleu
            | Op::Vmsle
            | Op::Vmsgtu
            | Op::Vmsgt
            | Op::Vmfeq
            | Op::Vmfne
            | Op::Vmflt
            | Op::Vmfle
            | Op::Vmfgt
            | Op::Vmfge
            | Op::Vmand
            | Op::Vmnand
            | Op::Vmandn
            | Op::Vmxor
            | Op::Vmor
            | Op::Vmnor
            | Op::Vmorn
            | Op::Vmxnor
            | Op::Vmsbf
            | Op::Vmsof
            | Op::Vmsif
            | Op::Vmadc
            | Op::Vmsbc
            // Reduction results are scalar values held in one vector register.
            | Op::Vredsum
            | Op::Vredand
            | Op::Vredor
            | Op::Vredxor
            | Op::Vredminu
            | Op::Vredmin
            | Op::Vredmaxu
            | Op::Vredmax
            | Op::Vfredusum
            | Op::Vfredosum
            | Op::Vfredmin
            | Op::Vfredmax
            | Op::Vwredsumu
            | Op::Vwredsum
            | Op::Vfwredusum
            | Op::Vfwredosum
    )
}

fn validate_gather(cpu: &VectorUnit<'_>, insn: &Insn) -> Result<(), Trap> {
    let destination = same_width_group(cpu, insn, insn.rd)?;
    let data = same_width_group(cpu, insn, insn.rs2)?;
    if destination.overlaps(data) {
        return Err(illegal(insn));
    }

    let index = match insn.op {
        Op::Vrgatherei16 => {
            let index_emul = match cpu.sew_bytes() {
                1 => current_lmul(cpu, insn)?.widen(),
                2 => current_lmul(cpu, insn)?,
                4 => current_lmul(cpu, insn)?.narrow(2),
                8 => current_lmul(cpu, insn)?.narrow(4),
                _ => return Err(illegal(insn)),
            };
            RegisterGroup::for_emul(insn.rs1, index_emul).ok_or_else(|| illegal(insn))?
        }
        Op::Vrgather if insn.funct3 == 0b000 => same_width_group(cpu, insn, insn.rs1)?,
        Op::Vrgather => return Ok(()),
        _ => unreachable!("gather validator called for non-gather operation"),
    };

    if destination.overlaps(index)
        || (matches!(insn.op, Op::Vrgatherei16) && cpu.sew_bytes() != 2 && data.overlaps(index))
    {
        return Err(illegal(insn));
    }
    Ok(())
}

fn validate_iota(cpu: &VectorUnit<'_>, insn: &Insn, vm: bool) -> Result<(), Trap> {
    if cpu.vstart != 0 {
        return Err(illegal(insn));
    }

    let destination = same_width_group(cpu, insn, insn.rd)?;
    let source_mask = RegisterGroup {
        first: insn.rs2,
        count: 1,
    };
    let execution_mask = RegisterGroup { first: 0, count: 1 };
    if destination.overlaps(source_mask) || (!vm && destination.overlaps(execution_mask)) {
        return Err(illegal(insn));
    }
    Ok(())
}

pub fn is_vector_fp_encoding(insn: &Insn) -> bool {
    // OPFVV and OPFVF are the complete floating-point classes under OP-V.
    // Classifying the encoding, rather than maintaining an operation whitelist,
    // also covers exact operations and future decoded members of these classes.
    insn.raw & 0x7f == 0x57 && matches!(insn.funct3, 0b001 | 0b101)
}

fn fp_operands_supported_at_sew8(insn: &Insn) -> bool {
    // Zvfh defines these conversions at SEW=8 because their only floating-
    // point operand is the double-width, 16-bit side. Every other decoded
    // OPFVV/OPFVF instruction would consume or produce an unsupported FP8
    // operand and is reserved.
    matches!(
        insn.op,
        Op::VfwcvtFXu
            | Op::VfwcvtFX
            | Op::VfncvtXuF
            | Op::VfncvtXF
            | Op::VfncvtRtzXuF
            | Op::VfncvtRtzXF
    )
}

pub(super) fn validate(cpu: &VectorUnit<'_>, insn: &Insn, vm: bool) -> Result<(), Trap> {
    // All vector floating-point instructions consult frm, including operations
    // whose numeric result is independent of rounding and instructions with a
    // fixed RTZ/ROD behavior. Architectural frm encodings 5, 6, and 7 are
    // reserved; frm=7 is not a second level of dynamic selection.
    let vector_fp = is_vector_fp_encoding(insn);
    if vector_fp && cpu.frm() > 4 {
        return Err(illegal(insn));
    }
    if vector_fp && cpu.sew_bytes() == 1 && !fp_operands_supported_at_sew8(insn) {
        return Err(illegal(insn));
    }
    if !vm && insn.rd == 0 && writes_nonmask_vector_destination(insn.op) {
        return Err(illegal(insn));
    }

    validate_vector_memory(cpu, insn)?;

    match insn.op {
        Op::VmvXS | Op::VmvSX | Op::VfmvFS | Op::VfmvSF if !vm => {
            return Err(illegal(insn));
        }
        Op::Vmerge | Op::Vfmerge if vm => {
            // vmv.v.v/vx/vi share the vmerge encoding and vfmv.v.f shares the
            // vfmerge encoding. The vm=1 move forms reserve vs2 and require
            // that field to encode v0.
            if insn.rs2 != 0 {
                return Err(illegal(insn));
            }
            validate_same_width_integer_alu(cpu, insn, 0b000)?;
        }
        Op::Vmsbf | Op::Vmsif | Op::Vmsof => {
            if cpu.vstart != 0 || insn.rd == insn.rs2 || (!vm && insn.rd == 0) {
                return Err(illegal(insn));
            }
        }
        Op::Vid => {
            // VMUNARY0 reserves the source field for vid.v and requires it to
            // encode v0 even though the operation does not consume a source.
            if insn.rs2 != 0 {
                return Err(illegal(insn));
            }
            same_width_group(cpu, insn, insn.rd)?;
        }
        Op::Viota => validate_iota(cpu, insn, vm)?,
        Op::Vadc | Op::Vsbc => {
            if vm || insn.rd == 0 {
                return Err(illegal(insn));
            }
            validate_same_width_integer_alu(cpu, insn, 0b000)?;
        }
        Op::Vmadc | Op::Vmsbc => validate_mask_result(cpu, insn, 0b000)?,
        Op::Vslideup | Op::Vslide1up | Op::Vfslide1up => {
            validate_slide_up(cpu, insn)?;
        }
        Op::Vslidedown | Op::Vslide1down | Op::Vfslide1down => {
            validate_same_width_unary(cpu, insn)?;
        }
        Op::Vrgather | Op::Vrgatherei16 => validate_gather(cpu, insn)?,
        // `validate_slide_up` has the same rule for the destination. `vs1` is a
        // single mask register, which must not be a part of it either.
        Op::Vcompress => {
            validate_slide_up(cpu, insn)?;
            let mask = RegisterGroup {
                first: insn.rs1,
                count: 1,
            };
            let destination = same_width_group(cpu, insn, insn.rd)?;
            if !vm || cpu.vstart != 0 || destination.overlaps(mask) {
                return Err(illegal(insn));
            }
        }
        Op::Vadd
        | Op::Vsub
        | Op::Vrsub
        | Op::Vand
        | Op::Vor
        | Op::Vxor
        | Op::Vminu
        | Op::Vmin
        | Op::Vmaxu
        | Op::Vmax
        | Op::Vsll
        | Op::Vsrl
        | Op::Vsra
        | Op::Vmerge
        | Op::Vsaddu
        | Op::Vsadd
        | Op::Vssubu
        | Op::Vssub
        | Op::Vssrl
        | Op::Vssra
        | Op::Vsmul => validate_same_width_integer_alu(cpu, insn, 0b000)?,
        Op::Vmul
        | Op::Vmulh
        | Op::Vmulhu
        | Op::Vmulhsu
        | Op::Vdivu
        | Op::Vdiv
        | Op::Vremu
        | Op::Vrem
        | Op::Vmacc
        | Op::Vnmsac
        | Op::Vmadd
        | Op::Vnmsub => validate_same_width_integer_alu(cpu, insn, 0b010)?,
        Op::Vaaddu | Op::Vaadd | Op::Vasubu | Op::Vasub => {
            validate_same_width_integer_alu(cpu, insn, 0b010)?;
        }
        // The four 8-bit elements of a product sum lie in the 32-bit element
        // that receives it, so every operand has the group of the destination.
        // Bit 26 selects a scalar first operand.
        Op::ThVmaqa | Op::ThVmaqau | Op::ThVmaqasu | Op::ThVmaqaus => {
            validate_same_width_unary(cpu, insn)?;
            if insn.raw & (1 << 26) == 0 {
                same_width_group(cpu, insn, insn.rs1)?;
            }
        }
        Op::Vmseq
        | Op::Vmsne
        | Op::Vmsltu
        | Op::Vmslt
        | Op::Vmsleu
        | Op::Vmsle
        | Op::Vmsgtu
        | Op::Vmsgt => validate_mask_result(cpu, insn, 0b000)?,
        Op::Vmfeq | Op::Vmfne | Op::Vmflt | Op::Vmfle | Op::Vmfgt | Op::Vmfge => {
            validate_mask_result(cpu, insn, 0b001)?;
        }
        Op::Vfadd
        | Op::Vfsub
        | Op::Vfmul
        | Op::Vfdiv
        | Op::Vfmin
        | Op::Vfmax
        | Op::Vfsgnj
        | Op::Vfsgnjn
        | Op::Vfsgnjx
        | Op::Vfmacc
        | Op::Vfnmacc
        | Op::Vfmsac
        | Op::Vfnmsac
        | Op::Vfmadd
        | Op::Vfnmadd
        | Op::Vfmsub
        | Op::Vfnmsub => validate_same_width_integer_alu(cpu, insn, 0b001)?,
        Op::Vfrsub
        | Op::Vfrdiv
        | Op::Vfmerge
        | Op::Vfsqrt
        | Op::Vfclass
        | Op::Vfrsqrt7
        | Op::Vfrec7
        | Op::VfcvtXuF
        | Op::VfcvtXF
        | Op::VfcvtFXu
        | Op::VfcvtFX
        | Op::VfcvtRtzXuF
        | Op::VfcvtRtzXF => validate_same_width_unary(cpu, insn)?,
        Op::Vnsrl
        | Op::Vnsra
        | Op::Vnclipu
        | Op::Vnclip
        | Op::VfncvtXuF
        | Op::VfncvtXF
        | Op::VfncvtFXu
        | Op::VfncvtFX
        | Op::VfncvtFF
        | Op::VfncvtRodFF
        | Op::VfncvtRtzXuF
        | Op::VfncvtRtzXF => validate_narrowing(cpu, insn)?,
        Op::Vwaddu | Op::Vwadd | Op::Vwsubu | Op::Vwsub => {
            validate_widening_data(cpu, insn, false, insn.funct3 == 0b010, false)?;
        }
        Op::VwadduW | Op::VwaddW | Op::VwsubuW | Op::VwsubW => {
            validate_widening_data(cpu, insn, true, insn.funct3 == 0b010, false)?;
        }
        Op::Vwmulu
        | Op::Vwmulsu
        | Op::Vwmul
        | Op::Vwmaccu
        | Op::Vwmacc
        | Op::Vwmaccsu
        | Op::Vwmaccus => {
            let accumulate = matches!(
                insn.op,
                Op::Vwmaccu | Op::Vwmacc | Op::Vwmaccsu | Op::Vwmaccus
            );
            validate_widening_data(cpu, insn, false, insn.funct3 == 0b010, accumulate)?;
        }
        Op::Vfwadd | Op::Vfwsub | Op::Vfwmul => {
            validate_widening_data(cpu, insn, false, insn.funct3 == 0b001, false)?;
        }
        Op::VfwaddW | Op::VfwsubW => {
            validate_widening_data(cpu, insn, true, insn.funct3 == 0b001, false)?;
        }
        Op::Vfwmacc | Op::Vfwnmacc | Op::Vfwmsac | Op::Vfwnmsac => {
            validate_widening_data(cpu, insn, false, insn.funct3 == 0b001, true)?;
        }
        Op::VfwcvtXuF
        | Op::VfwcvtXF
        | Op::VfwcvtFXu
        | Op::VfwcvtFX
        | Op::VfwcvtFF
        | Op::VfwcvtRtzXuF
        | Op::VfwcvtRtzXF => validate_widening_data(cpu, insn, false, false, false)?,
        Op::VzextVf2 | Op::VsextVf2 => validate_extension(cpu, insn, 2)?,
        Op::VzextVf4 | Op::VsextVf4 => validate_extension(cpu, insn, 4)?,
        Op::VzextVf8 | Op::VsextVf8 => validate_extension(cpu, insn, 8)?,
        Op::Vredsum
        | Op::Vredand
        | Op::Vredor
        | Op::Vredxor
        | Op::Vredminu
        | Op::Vredmin
        | Op::Vredmaxu
        | Op::Vredmax
        | Op::Vfredusum
        | Op::Vfredosum
        | Op::Vfredmin
        | Op::Vfredmax
        | Op::Vwredsumu
        | Op::Vwredsum
        | Op::Vfwredusum
        | Op::Vfwredosum => validate_reduction(cpu, insn)?,
        _ => {}
    }

    Ok(())
}
