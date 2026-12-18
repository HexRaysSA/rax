//! INVPCID descriptor validation.

const CR4_PCIDE: u64 = 1 << 17;

/// The architecturally consumed fields of one 128-bit INVPCID descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86InvpcidDescriptor {
    pub pcid: u16,
    pub linear: u64,
}

/// Validate an INVPCID type and descriptor after the complete memory operand
/// has been read. Returning `Err(())` denotes the instruction's #GP(0)
/// conditions; no translation state has been changed.
pub fn validate_x86_invpcid(
    invpcid_type: u64,
    descriptor_low: u64,
    descriptor_linear: u64,
    cr4: u64,
) -> core::result::Result<X86InvpcidDescriptor, ()> {
    let pcid = (descriptor_low & 0x0FFF) as u16;
    let reserved = descriptor_low & !0x0FFF;
    if invpcid_type > 3
        || reserved != 0
        || (cr4 & CR4_PCIDE == 0 && invpcid_type <= 1 && pcid != 0)
        || (invpcid_type == 0 && !super::is_canonical_48(descriptor_linear))
    {
        return Err(());
    }
    Ok(X86InvpcidDescriptor {
        pcid,
        linear: descriptor_linear,
    })
}
