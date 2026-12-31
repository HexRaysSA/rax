//! Interrupt- and exception-gate validation and delivery.
//!
//! Delivery is kept outside `cpu.rs` because it is a complete architectural
//! operation: every descriptor, stack pointer, and frame address is validated
//! before visible register state is committed. This file holds the choice of the
//! event and the gates of IA-32e mode. `legacy` holds the other modes.

mod legacy;

use crate::cpu::{X86_64Vcpu, log_if_transition};
use crate::execute::system::is_canonical_48;
use crate::user_mode::{X86EventSource, X86UserEvent, X86UserTrap};
use crate::{flags, privilege};
use rax_core::attempt::{Exception, Notice};
use rax_core::error::{Error, Result};
use rax_state::snapshot::{Segment, SystemRegisters};

const EFER_LMA: u64 = 1 << 10;
const GATE_INTERRUPT: u8 = 0xE;
const GATE_TRAP: u8 = 0xF;

type DeliveryResult<T> = std::result::Result<T, DeliveryFailure>;

#[derive(Debug)]
enum DeliveryFailure {
    Architectural {
        vector: u8,
        error_code: u64,
        cr2: Option<u64>,
        detail: String,
    },
    Other(Error),
}

impl std::fmt::Display for DeliveryFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Architectural { detail, .. } => formatter.write_str(detail),
            Self::Other(error) => std::fmt::Display::fmt(error, formatter),
        }
    }
}

impl From<Error> for DeliveryFailure {
    fn from(error: Error) -> Self {
        match error {
            Error::PageFault { vaddr, error_code } => Self::Architectural {
                vector: 14,
                error_code,
                cr2: Some(vaddr),
                detail: format!("#PF({error_code:#x}) during event delivery at {vaddr:#018x}"),
            },
            Error::GeneralProtection { error_code } => Self::Architectural {
                vector: 13,
                error_code,
                cr2: None,
                detail: format!("#GP({error_code:#x}) during event delivery"),
            },
            error => Self::Other(error),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EventSource {
    /// INT n, INT3, or INTO. The DPL of the gate applies.
    Software,
    /// Processor-detected faults. The DPL of the gate is ignored.
    ExceptionFault,
    /// A processor trap after a completed instruction (ICEBP).
    ExceptionTrap,
    /// NMI and maskable external interrupts. The DPL of the gate is ignored.
    External,
}

impl EventSource {
    /// EXT bit of the error code of an exception during the delivery. Only a
    /// software interrupt leaves it clear (Intel SDM 086 Vol. 3A, 7.13).
    #[inline]
    fn ext(self) -> u32 {
        u32::from(self != Self::Software)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IdtGate64 {
    offset: u64,
    selector: u16,
    ist: u8,
    gate_type: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CodeTarget64 {
    segment: SegmentFields,
    accessed_descriptor: u64,
    descriptor_addr: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SegmentFields {
    base: u64,
    limit: u32,
    type_: u8,
    dpl: u8,
    l: bool,
    db: bool,
    g: bool,
    avl: bool,
}

#[inline]
fn idt_error_code(vector: u8, source: EventSource) -> u32 {
    (u32::from(vector) << 3) | 2 | source.ext()
}

#[inline]
fn selector_error_code(selector: u16, source: EventSource) -> u32 {
    u32::from(selector & 0xFFFC) | source.ext()
}

fn delivery_fault(kind: &str, error_code: u32, detail: impl std::fmt::Display) -> DeliveryFailure {
    let vector = match kind {
        "#TS" => 10,
        "#NP" => 11,
        "#SS" => 12,
        "#GP" => 13,
        _ => unreachable!("internal event-delivery fault kind {kind}"),
    };
    DeliveryFailure::Architectural {
        vector,
        error_code: u64::from(error_code),
        cr2: None,
        detail: format!("{kind}({error_code:#x}) during event delivery: {detail}"),
    }
}

/// Decode an IDT entry in the order of its checks (Intel SDM 086 Vol. 2A, INT n,
/// "IA-32e-MODE").
fn decode_gate64(
    vector: u8,
    entry: [u8; 16],
    source: EventSource,
    cpl: u8,
) -> DeliveryResult<IdtGate64> {
    let error_code = idt_error_code(vector, source);
    let selector = u16::from_le_bytes([entry[2], entry[3]]);
    let reserved_ist = entry[4] & 0xF8;
    let type_attr = entry[5];
    let gate_type = type_attr & 0x0F;
    let system = type_attr & 0x10 == 0;
    if reserved_ist != 0
        || entry[12..16] != [0; 4]
        || !system
        || !matches!(gate_type, GATE_INTERRUPT | GATE_TRAP)
    {
        return Err(delivery_fault(
            "#GP",
            error_code,
            format_args!(
                "IDT entry {vector} has reserved/type bits (ist={:#x}, type_attr={type_attr:#x}, reserved={:02x?})",
                entry[4],
                &entry[12..16]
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
    if selector & 0xFFFC == 0 {
        return Err(delivery_fault(
            "#GP",
            source.ext(),
            format_args!("IDT entry {vector} contains a null code selector"),
        ));
    }

    let offset = u64::from(u16::from_le_bytes([entry[0], entry[1]]))
        | (u64::from(u16::from_le_bytes([entry[6], entry[7]])) << 16)
        | (u64::from(u32::from_le_bytes([
            entry[8], entry[9], entry[10], entry[11],
        ])) << 32);
    if !is_canonical_48(offset) {
        return Err(delivery_fault(
            "#GP",
            source.ext(),
            format_args!("IDT entry {vector} handler {offset:#018x} is non-canonical"),
        ));
    }

    Ok(IdtGate64 {
        offset,
        selector,
        ist: entry[4] & 7,
        gate_type,
    })
}

#[inline]
fn descriptor_base(raw: u64) -> u64 {
    ((raw >> 16) & 0xFFFF) | (((raw >> 32) & 0xFF) << 16) | (((raw >> 56) & 0xFF) << 24)
}

#[inline]
fn descriptor_limit(raw: u64) -> u32 {
    let raw_limit = ((raw & 0xFFFF) | (((raw >> 48) & 0x0F) << 16)) as u32;
    if raw >> 55 & 1 != 0 {
        (raw_limit << 12) | 0xFFF
    } else {
        raw_limit
    }
}

fn decode_code_target64(
    selector: u16,
    raw: u64,
    descriptor_addr: u64,
    old_cpl: u8,
    source: EventSource,
) -> DeliveryResult<(CodeTarget64, u8)> {
    let error_code = selector_error_code(selector, source);
    let type_ = ((raw >> 40) & 0xF) as u8;
    let code = raw >> 44 & 1 != 0 && type_ & 0x8 != 0;
    let dpl = ((raw >> 45) & 3) as u8;
    let conforming = type_ & 0x4 != 0;
    if !code || dpl > old_cpl {
        return Err(delivery_fault(
            "#GP",
            error_code,
            format_args!("selector {selector:#06x} is not an accessible code segment"),
        ));
    }
    if raw >> 47 & 1 == 0 {
        return Err(delivery_fault(
            "#NP",
            error_code,
            format_args!("code selector {selector:#06x} is not present"),
        ));
    }
    let l = raw >> 53 & 1 != 0;
    let db = raw >> 54 & 1 != 0;
    if !l || db {
        return Err(delivery_fault(
            "#GP",
            error_code,
            format_args!("selector {selector:#06x} is not a 64-bit L=1,D=0 code segment"),
        ));
    }
    let target_cpl = if conforming { old_cpl } else { dpl };
    Ok((
        CodeTarget64 {
            segment: SegmentFields {
                base: descriptor_base(raw),
                limit: descriptor_limit(raw),
                type_: type_ | 1,
                dpl,
                l,
                db,
                g: raw >> 55 & 1 != 0,
                avl: raw >> 52 & 1 != 0,
            },
            accessed_descriptor: raw | (1 << 40),
            descriptor_addr,
        },
        target_cpl,
    ))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExceptionClass {
    Benign,
    Contributory,
    PageFault,
}

/// Class of an exception (Intel SDM 086 Vol. 3A, Table 7-4). INT n and external
/// interrupts are benign with every vector.
fn exception_class(vector: u8) -> ExceptionClass {
    match vector {
        0 | 10..=13 | 21 => ExceptionClass::Contributory,
        14 | 20 => ExceptionClass::PageFault,
        _ => ExceptionClass::Benign,
    }
}

/// Whether the exception `second` in the delivery of the exception `first` is a
/// double fault (Intel SDM 086 Vol. 3A, Table 7-5).
fn becomes_double_fault(first: u8, second: u8) -> bool {
    matches!(
        (exception_class(first), exception_class(second)),
        (
            ExceptionClass::Contributory | ExceptionClass::PageFault,
            ExceptionClass::Contributory
        ) | (ExceptionClass::PageFault, ExceptionClass::PageFault)
    )
}

impl X86_64Vcpu {
    pub fn inject_exception(&mut self, vector: u8, error_code: Option<u64>) -> Result<()> {
        let pc = self.regs.rip;
        self.deliver_event(vector, error_code, EventSource::ExceptionFault, None)
            .map_err(|error| {
                // A failed #UD delivery must not be mistaken for an ordinary
                // sparse guest access and "repaired" with fabricated IDT bytes.
                // A user-mode report is not a delivery failure.
                if vector == 6 && !matches!(error, Error::GuestEvent { .. }) {
                    Error::InvalidInstruction {
                        pc,
                        diagnosis: error.to_string(),
                    }
                } else {
                    error
                }
            })
    }

    pub(super) fn inject_debug_trap(&mut self) -> Result<()> {
        self.deliver_event(1, None, EventSource::ExceptionTrap, None)
    }

    pub(super) fn inject_software_interrupt(
        &mut self,
        vector: u8,
        error_code: Option<u64>,
        fault_rip: u64,
    ) -> Result<()> {
        self.deliver_event(vector, error_code, EventSource::Software, Some(fault_rip))
    }

    pub(super) fn inject_external_event(
        &mut self,
        vector: u8,
        error_code: Option<u64>,
    ) -> Result<()> {
        self.deliver_event(vector, error_code, EventSource::External, None)
    }

    fn deliver_event(
        &mut self,
        vector: u8,
        error_code: Option<u64>,
        source: EventSource,
        software_fault_rip: Option<u64>,
    ) -> Result<()> {
        if source == EventSource::ExceptionFault {
            self.instruction_faulted = true;
        }
        self.mmu.set_data_access_state(self.regs.rflags, self.pkru);
        // Intel SDM 086 Vol. 3B 19.2.4: every user debug-exception entry
        // clears DR7.GD so the handler can access the debug registers.
        if vector == 1 && source != EventSource::External && self.user_mode_enabled() {
            self.sregs.dr7 &= !(1 << 13);
        }
        // User mode: report the event to the embedder instead of vectoring
        // through the IDT. Software interrupts arrive with RIP already past
        // the instruction and `software_fault_rip` naming it; exceptions
        // arrive with RIP equal to the return RIP of the architectural frame
        // (the faulting instruction for faults, the next one for traps).
        if self.user_mode_enabled() && source != EventSource::External {
            let return_rip = self.regs.rip;
            let (insn_rip, event_source) = match (source, software_fault_rip) {
                (EventSource::Software, Some(rip)) => (rip, X86EventSource::SoftwareInterrupt),
                _ => (return_rip, X86EventSource::Exception),
            };
            self.record_user_trap(X86UserTrap::Event(X86UserEvent {
                vector,
                error_code,
                source: event_source,
                insn_rip,
                return_rip,
            }));
            return Err(Error::GuestEvent { vector });
        }
        self.interrupt_attempt();
        let original_vector = vector;
        let mut current_vector = vector;
        let mut current_error = error_code;
        let mut current_source = source;
        let mut chain = Vec::new();
        let mut first_attempt = true;
        let task = self.sregs.tr.selector;
        let externally_caused = source == EventSource::External;
        // INT 8 and an external interrupt with the vector 8 are no double fault.
        let mut is_exception = matches!(
            source,
            EventSource::ExceptionFault | EventSource::ExceptionTrap
        );

        loop {
            let source = self.linear_rip();
            match self.deliver_event_once(current_vector, current_error, current_source) {
                Ok(()) => {
                    // A fault during the delivery of an interrupt has its source.
                    let is_page_fault = is_exception && current_vector == 14;
                    self.notice(Notice::Exception(Exception {
                        is_interrupt: externally_caused && !is_exception,
                        number: current_vector.into(),
                        detail: current_error.unwrap_or(0),
                        address: is_page_fault.then_some(self.sregs.cr2),
                        source,
                    }));
                    return Ok(());
                }
                Err(DeliveryFailure::Other(error)) => return Err(error),
                Err(DeliveryFailure::Architectural {
                    vector: nested_vector,
                    error_code: nested_error,
                    cr2,
                    detail,
                }) => {
                    chain.push(detail);
                    if is_exception && current_vector == 8 {
                        return Err(Error::Emulator(format!(
                            "triple fault while delivering vector {original_vector}; original IDT entry {original_vector} not present or valid: {}",
                            chain.join("; ")
                        )));
                    }
                    // A task gate can have completed the software interrupt. The
                    // fault then belongs to the first instruction of the new task.
                    let is_in_new_task = self.sregs.tr.selector != task;
                    let is_restarted = first_attempt && !is_in_new_task;
                    if let Some(rip) = software_fault_rip.filter(|_| is_restarted) {
                        // A protection fault discovered while evaluating a
                        // software interrupt is fault-class, not the INT's
                        // post-instruction trap return address.
                        self.regs.rip = rip;
                    }
                    first_attempt = false;
                    if let Some(vaddr) = cr2 {
                        self.sregs.cr2 = vaddr;
                    }
                    if is_exception && becomes_double_fault(current_vector, nested_vector) {
                        current_vector = 8;
                        current_error = Some(0);
                    } else {
                        current_vector = nested_vector;
                        current_error = Some(nested_error);
                    }
                    is_exception = true;
                    if !externally_caused && !is_in_new_task {
                        // A failed software trap gate restarts its instruction;
                        // it cannot retain the original trap's retirement.
                        self.instruction_faulted = true;
                    }
                    current_source = if externally_caused {
                        EventSource::External
                    } else {
                        EventSource::ExceptionFault
                    };
                }
            }
        }
    }

    fn deliver_event_once(
        &mut self,
        vector: u8,
        error_code: Option<u64>,
        source: EventSource,
    ) -> DeliveryResult<()> {
        if self.sregs.cr0 & 1 == 0 {
            return self.deliver_real_mode_event(vector, source);
        }
        if self.sregs.efer & EFER_LMA == 0 {
            return self.deliver_legacy_protected_event(vector, error_code, source);
        }
        self.deliver_ia32e_event(vector, error_code, source)
    }

    fn deliver_ia32e_event(
        &mut self,
        vector: u8,
        error_code: Option<u64>,
        source: EventSource,
    ) -> DeliveryResult<()> {
        let entry_offset = u64::from(vector) * 16;
        if entry_offset
            .checked_add(15)
            .is_none_or(|last| last > u64::from(self.sregs.idt.limit))
        {
            return Err(delivery_fault(
                "#GP",
                idt_error_code(vector, source),
                format_args!(
                    "IDT entry {vector} exceeds IDTR limit {:#x}",
                    self.sregs.idt.limit
                ),
            ));
        }
        let Some(entry_addr) = self.sregs.idt.base.checked_add(entry_offset) else {
            return Err(delivery_fault(
                "#GP",
                idt_error_code(vector, source),
                "IDT address overflow",
            ));
        };
        if !is_canonical_48(entry_addr) || !is_canonical_48(entry_addr + 15) {
            return Err(delivery_fault(
                "#GP",
                idt_error_code(vector, source),
                format_args!("IDT entry address {entry_addr:#018x} is non-canonical"),
            ));
        }

        // One copy for the accesses to the tables and to the frame.
        let system = privilege::supervisor(&self.sregs).into_owned();
        let mut entry = [0_u8; 16];
        self.mmu.read_supervisor(entry_addr, &mut entry, &system)?;
        let old_cpl = self.cpl();
        let gate = decode_gate64(vector, entry, source, old_cpl)?;

        let ti = gate.selector & 4 != 0;
        if ti && (self.sregs.ldt.selector & 0xFFFC == 0 || self.sregs.ldt.unusable) {
            return Err(delivery_fault(
                "#GP",
                selector_error_code(gate.selector, source),
                "gate selects an unusable LDT",
            ));
        }
        let (table_base, table_limit) = if ti {
            (self.sregs.ldt.base, u64::from(self.sregs.ldt.limit))
        } else {
            (self.sregs.gdt.base, u64::from(self.sregs.gdt.limit))
        };
        let descriptor_offset = u64::from(gate.selector >> 3) * 8;
        if descriptor_offset
            .checked_add(7)
            .is_none_or(|last| last > table_limit)
        {
            return Err(delivery_fault(
                "#GP",
                selector_error_code(gate.selector, source),
                format_args!(
                    "code selector {:#06x} exceeds descriptor-table limit",
                    gate.selector
                ),
            ));
        }
        let Some(descriptor_addr) = table_base.checked_add(descriptor_offset) else {
            return Err(delivery_fault(
                "#GP",
                selector_error_code(gate.selector, source),
                "code-descriptor address overflow",
            ));
        };
        if !is_canonical_48(descriptor_addr) || !is_canonical_48(descriptor_addr + 7) {
            return Err(delivery_fault(
                "#GP",
                selector_error_code(gate.selector, source),
                format_args!("code-descriptor address {descriptor_addr:#018x} is non-canonical"),
            ));
        }
        let raw = self.mmu.read_u64_supervisor(descriptor_addr, &system)?;
        let (target, target_cpl) =
            decode_code_target64(gate.selector, raw, descriptor_addr, old_cpl, source)?;

        self.materialize_flags();
        let old_ss = self.sregs.ss.selector;
        let old_rsp = self.regs.rsp;
        let old_rflags = self.regs.rflags;
        let old_cs = self.sregs.cs.selector;
        let old_rip = self.regs.rip;

        let stack_switch = gate.ist != 0 || target_cpl < old_cpl;
        // Intel SDM Vol. 3A 7.14.2: with EFER.LMA set, the frame is always
        // aligned to 16 bytes, also on the interrupted stack.
        let mut frame_rsp = if stack_switch {
            self.load_ia32e_event_stack(gate.ist, target_cpl, source, &system)?
        } else {
            old_rsp & !0xF
        };

        let mut frame = [0_u64; 6];
        let mut frame_len = 5;
        frame[..5].copy_from_slice(&[
            u64::from(old_ss),
            old_rsp,
            old_rflags,
            u64::from(old_cs),
            old_rip,
        ]);
        if let Some(code) = error_code {
            frame[5] = code;
            frame_len = 6;
        }
        let final_rsp = frame_rsp.wrapping_sub((frame_len as u64) * 8);
        if !is_canonical_48(frame_rsp) || !is_canonical_48(final_rsp) {
            return Err(delivery_fault(
                "#SS",
                source.ext(),
                format_args!("event frame [{final_rsp:#018x}, {frame_rsp:#018x}) is non-canonical"),
            ));
        }

        // Loading CS marks the descriptor accessed. Complete this store and all
        // frame stores before exposing the new architectural register state.
        if target.accessed_descriptor != raw {
            self.mmu.write_u64_supervisor(
                target.descriptor_addr,
                target.accessed_descriptor,
                &system,
            )?;
        }
        for value in frame.into_iter().take(frame_len) {
            frame_rsp = frame_rsp.wrapping_sub(8);
            self.mmu.write_u64_supervisor(frame_rsp, value, &system)?;
        }

        let fields = target.segment;
        self.sregs.cs = Segment {
            base: fields.base,
            limit: fields.limit,
            selector: (gate.selector & !3) | u16::from(target_cpl),
            type_: fields.type_,
            present: true,
            dpl: fields.dpl,
            db: fields.db,
            s: true,
            l: fields.l,
            g: fields.g,
            avl: fields.avl,
            unusable: false,
        };
        if stack_switch {
            self.sregs.ss = Segment {
                selector: u16::from(target_cpl),
                dpl: target_cpl,
                present: true,
                unusable: false,
                ..Segment::default()
            };
        }
        self.regs.rsp = frame_rsp;
        self.regs.rip = gate.offset;

        let old_if = old_rflags & flags::bits::IF != 0;
        let mut clear = flags::bits::TF | flags::bits::NT | flags::bits::RF | flags::bits::VM;
        if gate.gate_type == GATE_INTERRUPT {
            clear |= flags::bits::IF;
        }
        self.regs.rflags &= !clear;
        if gate.gate_type == GATE_INTERRUPT {
            log_if_transition(
                gate.offset,
                old_if,
                false,
                format_args!("INT_GATE(vec={vector})"),
            );
        }
        self.interrupt_inhibit = false;
        Ok(())
    }

    /// The aligned stack pointer that the 64-bit TSS holds for the interrupt
    /// stack `ist`, or for the privilege `level` if `ist` is 0. `system` are the
    /// registers for accesses of the processor.
    fn load_ia32e_event_stack(
        &mut self,
        ist: u8,
        level: u8,
        source: EventSource,
        system: &SystemRegisters,
    ) -> DeliveryResult<u64> {
        let tr_error = selector_error_code(self.sregs.tr.selector, source);
        if self.sregs.tr.selector & 0xFFFC == 0
            || self.sregs.tr.unusable
            || !self.sregs.tr.present
            || !matches!(self.sregs.tr.type_ & 0xF, 9 | 11)
        {
            return Err(delivery_fault(
                "#TS",
                tr_error,
                "stack switch requires a present 64-bit TSS",
            ));
        }
        let tss_offset = if ist == 0 {
            4 + u64::from(level) * 8
        } else {
            0x24 + (u64::from(ist) - 1) * 8
        };
        if tss_offset + 7 > u64::from(self.sregs.tr.limit) {
            return Err(delivery_fault(
                "#TS",
                tr_error,
                format_args!("TSS stack pointer at offset {tss_offset:#x} exceeds its limit"),
            ));
        }
        let Some(tss_addr) = self.sregs.tr.base.checked_add(tss_offset) else {
            return Err(delivery_fault("#TS", tr_error, "TSS address overflow"));
        };
        if !is_canonical_48(tss_addr) || !is_canonical_48(tss_addr + 7) {
            return Err(delivery_fault(
                "#TS",
                tr_error,
                format_args!("TSS stack-pointer address {tss_addr:#018x} is non-canonical"),
            ));
        }
        let rsp = self.mmu.read_u64_supervisor(tss_addr, system)?;
        if !is_canonical_48(rsp) {
            return Err(delivery_fault(
                "#SS",
                source.ext(),
                format_args!("TSS supplied non-canonical RSP {rsp:#018x}"),
            ));
        }
        Ok(rsp & !0xF)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gate(type_attr: u8) -> [u8; 16] {
        let mut entry = [0_u8; 16];
        entry[2..4].copy_from_slice(&8_u16.to_le_bytes());
        entry[5] = type_attr;
        entry[6..8].copy_from_slice(&1_u16.to_le_bytes());
        entry
    }

    #[test]
    fn gate_validation_rejects_every_reserved_surface_before_presence() {
        for mutate in [
            |e: &mut [u8; 16]| e[4] = 8,
            |e: &mut [u8; 16]| e[12] = 1,
            |e: &mut [u8; 16]| e[5] = 0x9E,
            |e: &mut [u8; 16]| e[5] = 0x8C,
        ] {
            let mut entry = gate(0x8E);
            mutate(&mut entry);
            let error = decode_gate64(13, entry, EventSource::External, 0)
                .unwrap_err()
                .to_string();
            assert!(error.contains("#GP(0x6b)"), "{error}");
        }
    }

    #[test]
    fn software_gate_dpl_is_checked_but_external_delivery_ignores_it() {
        let entry = gate(0x8E);
        let error = decode_gate64(0x80, entry, EventSource::Software, 3)
            .unwrap_err()
            .to_string();
        assert!(error.contains("#GP(0x402)"), "{error}");
        assert!(decode_gate64(0x80, entry, EventSource::External, 3).is_ok());
    }

    #[test]
    fn gate_target_must_be_canonical_and_present() {
        let mut absent = gate(0x0E);
        let error = decode_gate64(3, absent, EventSource::Software, 0)
            .unwrap_err()
            .to_string();
        assert!(error.contains("IDT entry 3 not present"), "{error}");

        absent[5] = 0x8E;
        absent[10] = 0x80;
        let error = decode_gate64(3, absent, EventSource::Software, 0)
            .unwrap_err()
            .to_string();
        assert!(error.contains("non-canonical"), "{error}");
    }

    #[test]
    fn nested_exception_matrix_matches_contributory_and_page_fault_rules() {
        const CONTRIBUTORY: [u8; 6] = [0, 10, 11, 12, 13, 21];
        const PAGE_FAULTS: [u8; 2] = [14, 20];
        for second in CONTRIBUTORY {
            for first in CONTRIBUTORY.into_iter().chain(PAGE_FAULTS) {
                assert!(becomes_double_fault(first, second), "{first} + {second}");
            }
        }
        for second in PAGE_FAULTS {
            for first in PAGE_FAULTS {
                assert!(becomes_double_fault(first, second), "{first} + {second}");
            }
            // The page fault handler runs first.
            for first in CONTRIBUTORY {
                assert!(!becomes_double_fault(first, second), "{first} + {second}");
            }
        }
        for benign in [1_u8, 2, 3, 4, 5, 6, 7, 9, 16, 17, 18, 19, 32, 255] {
            for other in CONTRIBUTORY.into_iter().chain(PAGE_FAULTS) {
                assert!(!becomes_double_fault(benign, other), "{benign} + {other}");
                assert!(!becomes_double_fault(other, benign), "{other} + {benign}");
            }
        }
    }

    /// Intel SDM 086 Vol. 2A, INT n: the DPL of the gate comes before its P bit.
    #[test]
    fn a_software_interrupt_checks_the_privilege_of_the_gate_before_its_presence() {
        let absent = gate(0x0E);
        let error = decode_gate64(0x80, absent, EventSource::Software, 3)
            .unwrap_err()
            .to_string();
        assert!(error.contains("CPL 3 exceeds"), "{error}");
        for source in [EventSource::External, EventSource::ExceptionFault] {
            let error = decode_gate64(0x80, absent, source, 3)
                .unwrap_err()
                .to_string();
            assert!(error.contains("not present"), "{error}");
        }
    }

    /// Intel SDM 086 Vol. 3A, 7.13: EXT is clear only for INT n, INT3 and INTO.
    #[test]
    fn only_a_software_interrupt_leaves_the_external_bit_clear() {
        for (source, ext) in [
            (EventSource::Software, 0),
            (EventSource::ExceptionFault, 1),
            (EventSource::ExceptionTrap, 1),
            (EventSource::External, 1),
        ] {
            assert_eq!(idt_error_code(0x20, source), 0x102 | ext, "{source:?}");
            assert_eq!(selector_error_code(0x33, source), 0x30 | ext, "{source:?}");
        }
    }
}
