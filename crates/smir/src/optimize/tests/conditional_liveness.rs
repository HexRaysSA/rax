use super::*;

#[test]
fn conditional_and_bitscan_metadata_treat_dst_as_preserved_source() {
    for dst in [VReg::Arch(ArchReg::X86(X86Reg::R9)), VReg::virt(0)] {
        let src = VReg::Arch(ArchReg::X86(X86Reg::R11));
        for width in [OpWidth::W16, OpWidth::W32, OpWidth::W64] {
            let cmove = OpKind::CMove {
                dst,
                src,
                cond: Condition::Positive,
                width,
            };
            assert_eq!(op_out_width(&cmove), None, "{cmove:?}");
            assert!(!op_fully_defines(&cmove), "{cmove:?}");
            assert_eq!(cmove.source_vregs(), vec![dst, src], "{cmove:?}");

            let bsf = OpKind::Bsf {
                dst,
                src,
                width,
                flags: FlagUpdate::All,
            };
            assert_eq!(op_out_width(&bsf), None, "{bsf:?}");
            assert!(!op_fully_defines(&bsf), "{bsf:?}");
            assert_eq!(bsf.source_vregs(), vec![dst, src], "{bsf:?}");

            let bsr = OpKind::Bsr {
                dst,
                src,
                width,
                flags: FlagUpdate::All,
            };
            assert_eq!(op_out_width(&bsr), None, "{bsr:?}");
            assert!(!op_fully_defines(&bsr), "{bsr:?}");
            assert_eq!(bsr.source_vregs(), vec![dst, src], "{bsr:?}");
        }
    }
}
