//! Call gates, task gates and TSS descriptors of protected mode without IA-32e
//! mode (Intel SDM 086 Vol. 3A, 6.8.3, 9.2.2 and 9.2.5).

use super::far::selector_error_code;
use crate::system::X86SystemDescriptorFault;
use rax_core::width::OpWidth;

const TYPE_TSS_16: u8 = 0x1;
const TYPE_TSS_16_BUSY: u8 = 0x3;
const TYPE_CALL_GATE_16: u8 = 0x4;
const TYPE_TASK_GATE: u8 = 0x5;
const TYPE_TSS_32: u8 = 0x9;
const TYPE_TSS_32_BUSY: u8 = 0xB;
const TYPE_CALL_GATE_32: u8 = 0xC;

/// A call gate of 8 bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86LegacyCallGate {
    pub selector: u16,
    pub offset: u32,
    /// Size of the return frame: [`OpWidth::W16`] or [`OpWidth::W32`].
    pub width: OpWidth,
    /// Stack elements that a CALL to an inner level copies.
    pub parameters: u8,
}

/// A TSS descriptor that is present and has the busy state that a task switch
/// needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86TaskDescriptor {
    pub base: u64,
    pub limit: u32,
    /// Whether the TSS has the 32-bit format.
    pub wide: bool,
}

/// Target of a far JMP or CALL whose selector names a system descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86SystemTarget {
    CallGate(X86LegacyCallGate),
    /// The TSS selector in a task gate.
    TaskGate(u16),
    Task(X86TaskDescriptor),
}

#[inline]
fn descriptor_type(raw: u64) -> u8 {
    (raw >> 40 & 0xF) as u8
}

#[inline]
fn is_system(raw: u64) -> bool {
    raw >> 44 & 1 == 0
}

#[inline]
fn is_present(raw: u64) -> bool {
    raw >> 47 & 1 != 0
}

fn task_descriptor(raw: u64) -> X86TaskDescriptor {
    let limit = ((raw & 0xFFFF) | ((raw >> 48 & 0xF) << 16)) as u32;
    let is_granular = raw >> 55 & 1 != 0;
    X86TaskDescriptor {
        base: (raw >> 16 & 0xFF_FFFF) | ((raw >> 56) << 24),
        limit: if is_granular {
            limit << 12 | 0xFFF
        } else {
            limit
        },
        wide: descriptor_type(raw) & 0x8 != 0,
    }
}

/// Decode the system descriptor `raw` that the selector of a far JMP or CALL
/// names. DPL protects each kind of target from CPL and RPL.
pub fn decode_x86_system_target(
    selector: u16,
    raw: u64,
    cpl: u8,
) -> Result<X86SystemTarget, X86SystemDescriptorFault> {
    let error_code = selector_error_code(selector);
    let type_ = descriptor_type(raw);
    let is_local = selector & 0x4 != 0;
    // A busy TSS is not available, and a TSS in an LDT is not valid (9.2.2).
    let is_target = is_system(raw)
        && match type_ {
            TYPE_TSS_16 | TYPE_TSS_32 => !is_local,
            TYPE_CALL_GATE_16 | TYPE_TASK_GATE | TYPE_CALL_GATE_32 => true,
            _ => false,
        };
    let dpl = (raw >> 45 & 3) as u8;
    let rpl = (selector & 3) as u8;
    if !is_target || dpl < cpl || dpl < rpl {
        return Err(X86SystemDescriptorFault::GeneralProtection { error_code });
    }
    if !is_present(raw) {
        return Err(X86SystemDescriptorFault::SegmentNotPresent { error_code });
    }

    let target = (raw >> 16 & 0xFFFF) as u16;
    Ok(match type_ {
        TYPE_TASK_GATE => X86SystemTarget::TaskGate(target),
        TYPE_TSS_16 | TYPE_TSS_32 => X86SystemTarget::Task(task_descriptor(raw)),
        _ => {
            if target & 0xFFFC == 0 {
                return Err(X86SystemDescriptorFault::GeneralProtection { error_code: 0 });
            }
            let low = (raw & 0xFFFF) as u32;
            let wide = type_ == TYPE_CALL_GATE_32;
            X86SystemTarget::CallGate(X86LegacyCallGate {
                selector: target,
                offset: if wide {
                    low | ((raw >> 48) as u32) << 16
                } else {
                    low
                },
                width: if wide { OpWidth::W32 } else { OpWidth::W16 },
                parameters: (raw >> 32 & 0x1F) as u8,
            })
        }
    })
}

/// Decode the TSS descriptor `raw` of a task gate or of a return from a nested
/// task. A return finds the TSS busy, and any other task switch must not.
/// Returns `None` if the descriptor is not one of such a TSS.
pub fn decode_x86_task_descriptor(raw: u64, is_return: bool) -> Option<X86TaskDescriptor> {
    let expected = if is_return {
        [TYPE_TSS_16_BUSY, TYPE_TSS_32_BUSY]
    } else {
        [TYPE_TSS_16, TYPE_TSS_32]
    };
    (is_system(raw) && expected.contains(&descriptor_type(raw))).then(|| task_descriptor(raw))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn system_descriptor(type_: u8, dpl: u8, present: bool, low: u64) -> u64 {
        low | u64::from(type_) << 40 | u64::from(dpl) << 45 | u64::from(present) << 47
    }

    #[test]
    fn a_call_gate_has_the_offset_and_parameters_of_its_width() {
        let fields = 0x1234 | 0x28 << 16 | 0x1F << 32 | 0xABCD << 48;
        let gate = |type_| {
            let raw = system_descriptor(type_, 3, true, fields);
            match decode_x86_system_target(0x33, raw, 3) {
                Ok(X86SystemTarget::CallGate(gate)) => gate,
                other => panic!("type {type_:#x}: {other:?}"),
            }
        };
        assert_eq!(gate(TYPE_CALL_GATE_16).offset, 0x1234);
        assert_eq!(gate(TYPE_CALL_GATE_16).width, OpWidth::W16);
        assert_eq!(gate(TYPE_CALL_GATE_32).offset, 0xABCD_1234);
        assert_eq!(gate(TYPE_CALL_GATE_32).width, OpWidth::W32);
        assert_eq!(gate(TYPE_CALL_GATE_32).selector, 0x28);
        assert_eq!(gate(TYPE_CALL_GATE_32).parameters, 0x1F);
    }

    #[test]
    fn a_system_target_checks_its_type_and_privilege_before_its_presence() {
        let fault = |type_, dpl, selector, cpl| {
            let raw = system_descriptor(type_, dpl, false, 0x28 << 16);
            decode_x86_system_target(selector, raw, cpl).unwrap_err()
        };
        let general_protection = X86SystemDescriptorFault::GeneralProtection { error_code: 0x30 };
        let not_present = X86SystemDescriptorFault::SegmentNotPresent { error_code: 0x30 };
        for type_ in 0..=0xF {
            let is_target = [0x1, 0x4, 0x5, 0x9, 0xC].contains(&type_);
            let expected = if is_target {
                not_present
            } else {
                general_protection
            };
            assert_eq!(fault(type_, 3, 0x33, 3), expected, "type {type_:#x}");
            assert_eq!(fault(type_, 2, 0x30, 3), general_protection, "CPL");
            assert_eq!(fault(type_, 2, 0x33, 0), general_protection, "RPL");
        }
    }

    #[test]
    fn a_task_return_needs_a_busy_tss() {
        for (type_, is_return, is_task) in [
            (0x1, false, true),
            (0x3, false, false),
            (0x9, false, true),
            (0xB, false, false),
            (0x1, true, false),
            (0x3, true, true),
            (0x9, true, false),
            (0xB, true, true),
            (0x2, false, false),
            (0x2, true, false),
        ] {
            let raw = system_descriptor(type_, 0, true, 0x12_3456_0067);
            let task = decode_x86_task_descriptor(raw, is_return);
            assert_eq!(task.is_some(), is_task, "type {type_:#x}, {is_return}");
            if let Some(task) = task {
                assert_eq!(task.base, 0x12_3456);
                assert_eq!(task.limit, 0x67);
                assert_eq!(task.wide, type_ & 8 != 0);
            }
        }
        let granular = system_descriptor(0x9, 0, true, 1 << 55 | 0x1);
        let task = decode_x86_task_descriptor(granular, false).unwrap();
        assert_eq!(task.limit, 0x1FFF);
    }
}
