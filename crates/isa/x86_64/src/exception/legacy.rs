//! Events outside IA-32e mode: the gates of protected mode and of virtual-8086
//! mode, and the vector table of real mode.

use super::{
    DeliveryResult, EventSource, GATE_INTERRUPT, GATE_TRAP, delivery_fault, descriptor_base,
    descriptor_limit, idt_error_code, selector_error_code,
};
use crate::cpu::{X86_64Vcpu, log_if_transition};
use crate::execute::control::{
    DescriptorMark, Frame, LoadedStack, Stack, TaskSwitch, TransferFault,
};
use crate::execute::system::x86_real_mode_segment;
use crate::flags;
use rax_state::snapshot::Segment;

const GATE_TASK: u8 = 0x5;
const GATE_INTERRUPT_16: u8 = 0x6;
const GATE_TRAP_16: u8 = 0x7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IdtGate {
    offset: u32,
    selector: u16,
    gate_type: u8,
    /// Size of each element of the frame. A task gate has none.
    width: u8,
}

/// Decode an IDT entry in the order of its checks (Intel SDM 086 Vol. 2A, INT n,
/// "PROTECTED-MODE").
fn decode_gate(
    vector: u8,
    entry: [u8; 8],
    source: EventSource,
    cpl: u8,
) -> DeliveryResult<IdtGate> {
    let error_code = idt_error_code(vector, source);
    let selector = u16::from_le_bytes([entry[2], entry[3]]);
    let type_attr = entry[5];
    let gate_type = type_attr & 0x0F;
    let system = type_attr & 0x10 == 0;
    let is_task_gate = gate_type == GATE_TASK;
    // Byte 4 of a task gate is reserved without a check.
    let is_gate = system
        && (is_task_gate
            || entry[4] == 0
                && matches!(
                    gate_type,
                    GATE_INTERRUPT_16 | GATE_TRAP_16 | GATE_INTERRUPT | GATE_TRAP
                ));
    if !is_gate {
        return Err(delivery_fault(
            "#GP",
            error_code,
            format_args!(
                "legacy IDT entry {vector} has reserved/type bits (reserved={:#x}, type_attr={type_attr:#x})",
                entry[4]
            ),
        ));
    }
    let dpl = (type_attr >> 5) & 3;
    if source == EventSource::Software && dpl < cpl {
        return Err(delivery_fault(
            "#GP",
            error_code,
            format_args!("software interrupt CPL {cpl} exceeds IDT entry {vector} DPL {dpl}"),
        ));
    }
    if type_attr & 0x80 == 0 {
        return Err(delivery_fault(
            "#NP",
            error_code,
            format_args!("IDT entry {vector} not present (type_attr={type_attr:#x})"),
        ));
    }
    if !is_task_gate && selector & 0xFFFC == 0 {
        return Err(delivery_fault(
            "#GP",
            source.ext(),
            format_args!("legacy IDT entry {vector} contains a null code selector"),
        ));
    }

    let width = if gate_type & 8 != 0 { 4 } else { 2 };
    let mut offset = u32::from(u16::from_le_bytes([entry[0], entry[1]]));
    if width == 4 {
        offset |= u32::from(u16::from_le_bytes([entry[6], entry[7]])) << 16;
    }
    Ok(IdtGate {
        offset,
        selector,
        gate_type,
        width,
    })
}

/// The code segment `selector` of a gate, and the privilege level that it runs
/// at. A task in virtual-8086 mode only continues at level 0.
fn decode_code_target(
    selector: u16,
    raw: u64,
    cpl: u8,
    virtual_8086: bool,
    source: EventSource,
) -> DeliveryResult<(Segment, u8)> {
    let error_code = selector_error_code(selector, source);
    let type_ = ((raw >> 40) & 0xF) as u8;
    let code = raw >> 44 & 1 != 0 && type_ & 0x8 != 0;
    let dpl = ((raw >> 45) & 3) as u8;
    let conforming = type_ & 0x4 != 0;
    if !code || dpl > cpl {
        return Err(delivery_fault(
            "#GP",
            error_code,
            format_args!("selector {selector:#06x} is not an accessible legacy code segment"),
        ));
    }
    if raw >> 47 & 1 == 0 {
        return Err(delivery_fault(
            "#NP",
            error_code,
            format_args!("code selector {selector:#06x} is not present"),
        ));
    }
    if virtual_8086 && (conforming || dpl != 0) {
        return Err(delivery_fault(
            "#GP",
            error_code,
            "virtual-8086 mode leaves only to a nonconforming code segment of level 0",
        ));
    }
    let target_cpl = if conforming { cpl } else { dpl };
    Ok((
        Segment {
            base: descriptor_base(raw),
            limit: descriptor_limit(raw),
            selector: (selector & !3) | u16::from(target_cpl),
            type_: type_ | 1,
            present: true,
            dpl,
            db: raw >> 54 & 1 != 0,
            s: true,
            l: false,
            g: raw >> 55 & 1 != 0,
            avl: raw >> 52 & 1 != 0,
            unusable: false,
        },
        target_cpl,
    ))
}

impl X86_64Vcpu {
    pub(super) fn deliver_legacy_protected_event(
        &mut self,
        vector: u8,
        error_code: Option<u64>,
        source: EventSource,
    ) -> DeliveryResult<()> {
        let entry_offset = u64::from(vector) * 8;
        if entry_offset + 7 > u64::from(self.sregs.idt.limit) {
            return Err(delivery_fault(
                "#GP",
                idt_error_code(vector, source),
                format_args!(
                    "legacy IDT entry {vector} exceeds IDTR limit {:#x}",
                    self.sregs.idt.limit
                ),
            ));
        }
        let entry_addr = self.sregs.idt.base.wrapping_add(entry_offset);
        let mut entry = [0_u8; 8];
        self.mmu
            .read_supervisor(entry_addr, &mut entry, &self.sregs)?;

        let old_cpl = self.cpl();
        let gate = decode_gate(vector, entry, source, old_cpl)?;
        if gate.gate_type == GATE_TASK {
            let cause = TaskSwitch::Event {
                external: source.ext(),
                error_code: error_code.map(|code| code as u32),
            };
            let return_rip = self.regs.rip;
            return Ok(self.switch_task_through_gate(gate.selector, cause, return_rip)?);
        }
        self.deliver_through_gate(vector, gate, error_code, source, old_cpl)
    }

    fn deliver_through_gate(
        &mut self,
        vector: u8,
        gate: IdtGate,
        error_code: Option<u64>,
        source: EventSource,
        old_cpl: u8,
    ) -> DeliveryResult<()> {
        let virtual_8086 = self.in_virtual_8086_mode();
        let address = self
            .far_jump_descriptor_address(gate.selector, 8)
            .map_err(|_| {
                delivery_fault(
                    "#GP",
                    selector_error_code(gate.selector, source),
                    format_args!(
                        "code selector {:#06x} exceeds descriptor-table limit",
                        gate.selector
                    ),
                )
            })?;
        let raw = self.mmu.read_u64_supervisor(address, &self.sregs)?;
        let code_mark = DescriptorMark::new(address, raw);
        let (code, target_cpl) =
            decode_code_target(gate.selector, raw, old_cpl, virtual_8086, source)?;

        let inner = if target_cpl < old_cpl {
            Some(self.load_inner_stack(target_cpl, source.ext())?)
        } else {
            None
        };
        self.materialize_flags();
        let old_flags = self.regs.rflags;
        let (stack, stack_mark, room_error) = match inner {
            Some(LoadedStack { stack, mark }) => {
                let error = selector_error_code(stack.segment.selector, source);
                (stack, Some(mark), error)
            }
            None => (Stack::current(self), None, source.ext()),
        };
        let mut frame = Frame::new(stack, gate.width);
        let old_data = [
            u64::from(self.sregs.gs.selector),
            u64::from(self.sregs.fs.selector),
            u64::from(self.sregs.ds.selector),
            u64::from(self.sregs.es.selector),
        ];
        let old_stack = [
            u64::from(self.sregs.ss.selector),
            self.regs.rsp & u64::from(u32::MAX),
        ];
        let return_address = [old_flags, u64::from(self.sregs.cs.selector), self.regs.rip];
        let has_room = (!virtual_8086 || frame.push(&old_data))
            && (stack_mark.is_none() || frame.push(&old_stack))
            && frame.push(&return_address)
            && error_code.is_none_or(|code| frame.push(&[code]));
        if !has_room {
            return Err(delivery_fault(
                "#SS",
                room_error,
                "the event frame exceeds the stack segment",
            ));
        }
        if gate.offset > code.limit {
            return Err(delivery_fault(
                "#GP",
                source.ext(),
                format_args!(
                    "handler offset {:#010x} exceeds code-segment limit {:#010x}",
                    gate.offset, code.limit
                ),
            ));
        }

        self.preflight_descriptor_mark(code_mark)?;
        if let Some(mark) = stack_mark {
            self.preflight_descriptor_mark(mark)?;
        }
        self.preflight_frame(&frame, target_cpl)?;
        self.set_descriptor_mark(code_mark)?;
        if let Some(mark) = stack_mark {
            self.set_descriptor_mark(mark)?;
        }
        self.write_frame(&frame, target_cpl)?;

        self.sregs.cs = code;
        self.regs.rsp = frame.stack.rsp();
        if stack_mark.is_some() {
            self.sregs.ss = frame.stack.segment;
        }
        if virtual_8086 {
            for segment in [
                &mut self.sregs.es,
                &mut self.sregs.ds,
                &mut self.sregs.fs,
                &mut self.sregs.gs,
            ] {
                *segment = Segment {
                    unusable: true,
                    ..Segment::default()
                };
            }
        }
        self.regs.rip = u64::from(gate.offset);

        let is_interrupt_gate = matches!(gate.gate_type, GATE_INTERRUPT_16 | GATE_INTERRUPT);
        let mut clear = flags::bits::TF | flags::bits::NT | flags::bits::RF | flags::bits::VM;
        if is_interrupt_gate {
            clear |= flags::bits::IF;
        }
        self.regs.rflags &= !clear;
        if is_interrupt_gate {
            log_if_transition(
                u64::from(gate.offset),
                old_flags & flags::bits::IF != 0,
                false,
                format_args!("LEGACY_INT_GATE(vec={vector})"),
            );
        }
        self.interrupt_inhibit = false;
        Ok(())
    }

    pub(super) fn deliver_real_mode_event(
        &mut self,
        vector: u8,
        source: EventSource,
    ) -> DeliveryResult<()> {
        let entry_offset = u64::from(vector) * 4;
        if entry_offset + 3 > u64::from(self.sregs.idt.limit) {
            return Err(delivery_fault(
                "#GP",
                source.ext(),
                format_args!(
                    "real-mode IDT entry {vector} exceeds IDTR limit {:#x}",
                    self.sregs.idt.limit
                ),
            ));
        }
        let entry_addr = self.sregs.idt.base.wrapping_add(entry_offset);
        let mut entry = [0_u8; 4];
        self.mmu
            .read_supervisor(entry_addr, &mut entry, &self.sregs)?;
        let offset = u16::from_le_bytes([entry[0], entry[1]]);
        let selector = u16::from_le_bytes([entry[2], entry[3]]);

        self.materialize_flags();
        let old_flags = self.regs.rflags as u16;
        let old_cs = self.sregs.cs.selector;
        let old_ip = self.regs.rip as u16;
        self.push16(old_flags)?;
        self.push16(old_cs)?;
        self.push16(old_ip)?;

        let old_if = self.regs.rflags & flags::bits::IF != 0;
        self.regs.rflags &= !(flags::bits::IF | flags::bits::TF | flags::bits::AC);
        log_if_transition(
            u64::from(offset),
            old_if,
            false,
            format_args!("REAL_MODE_INT(vec={vector})"),
        );
        self.sregs.cs = x86_real_mode_segment(selector, false);
        self.regs.rip = u64::from(offset);
        self.interrupt_inhibit = false;
        Ok(())
    }
}

impl From<TransferFault> for super::DeliveryFailure {
    fn from(fault: TransferFault) -> Self {
        match fault {
            TransferFault::Exception { vector, error_code } => Self::Architectural {
                vector,
                error_code: u64::from(error_code),
                cr2: None,
                detail: format!("exception {vector}({error_code:#x}) during event delivery"),
            },
            TransferFault::Memory(error) => error.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gate_has_the_offset_and_frame_of_its_width() {
        let mut entry = [0_u8; 8];
        entry[0..2].copy_from_slice(&0x5678_u16.to_le_bytes());
        entry[2..4].copy_from_slice(&8_u16.to_le_bytes());
        entry[5] = 0x8E;
        entry[6..8].copy_from_slice(&0x1234_u16.to_le_bytes());
        let gate = decode_gate(0x20, entry, EventSource::External, 3).unwrap();
        assert_eq!(gate.offset, 0x1234_5678);
        assert_eq!(gate.width, 4);

        entry[5] = 0xE7;
        let gate = decode_gate(0x20, entry, EventSource::Software, 3).unwrap();
        assert_eq!(gate.offset, 0x5678, "16-bit gates ignore offset[31:16]");
        assert_eq!(gate.width, 2);

        entry[4] = 1;
        let error = decode_gate(0x20, entry, EventSource::External, 0)
            .unwrap_err()
            .to_string();
        assert!(error.contains("#GP(0x103)"), "{error}");

        // A task gate has no offset, and its reserved bytes have no check.
        entry[5] = 0x85;
        let gate = decode_gate(0x20, entry, EventSource::External, 3).unwrap();
        assert_eq!(gate.gate_type, GATE_TASK);
    }

    /// Intel SDM 086 Vol. 2A, INT n: the DPL of the gate comes before its P bit.
    #[test]
    fn a_software_interrupt_checks_the_privilege_of_the_gate_before_its_presence() {
        let mut entry = [0_u8; 8];
        entry[2..4].copy_from_slice(&8_u16.to_le_bytes());
        entry[5] = 0x0E;
        let error = decode_gate(0x80, entry, EventSource::Software, 3)
            .unwrap_err()
            .to_string();
        assert!(error.contains("CPL 3 exceeds"), "{error}");
        for source in [EventSource::External, EventSource::ExceptionFault] {
            let error = decode_gate(0x80, entry, source, 3).unwrap_err().to_string();
            assert!(error.contains("not present"), "{error}");
        }

        entry[5] = 0x8E;
        assert!(decode_gate(0x80, entry, EventSource::Software, 3).is_err());
        assert!(decode_gate(0x80, entry, EventSource::External, 3).is_ok());
    }
}
