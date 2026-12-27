//! Fault-precise JIT runtime callbacks for Track 2C helper-backed x86 ops:
//! - `rax_jit_x87_op`: helper-backed x87 control and data operations
//! - `rax_jit_cmpxchg8b16b`: atomic `CMPXCHG8B`/`CMPXCHG16B` transactions
//! - `rax_jit_xsave`: `FXSAVE`/`FXRSTOR`/`XSAVE*`/`XRSTOR*` transfers
//! - `rax_jit_cache_control`: `CLFLUSH`/`CLFLUSHOPT`/`CLWB` validation

use super::inline_tables::InlineTables;
use crate::cpu::X86_64Vcpu;
use crate::cpu::jit::jit_mxcsr_masks_all_exceptions;
use crate::flags;
use crate::memory::AccessType;
use rax_core::width::MemWidth;
use rax_smir::abi::x86_64::GuestRegs;
use rax_smir::ir::memory::{MemoryError, SmirMemory};
use rax_smir::ir::ops::{X86X87ControlKind, X86X87DataKind, X86XSaveKind};
use rax_smir::ir::types::{AtomicOp, Condition, FenceKind, GuestAddr, MemoryOrder};
use rax_smir_interpreter::context::{ArchRegState, SmirContext};
use rax_smir_interpreter::interpret::{SmirInterpreter, X87Memory};
use rax_smir_x86_64::lower::{
    X86_CACHE_CONTROL_TAG_CLFLUSH, X86_CACHE_CONTROL_TAG_CLFLUSHOPT, X86_CACHE_CONTROL_TAG_CLWB,
    X86_XSAVE_TAG_FXRSTOR, X86_XSAVE_TAG_FXSAVE, X86_XSAVE_TAG_REX_W_BIT, X86_XSAVE_TAG_XRSTOR,
    X86_XSAVE_TAG_XRSTORS, X86_XSAVE_TAG_XSAVE, X86_XSAVE_TAG_XSAVEC, X86_XSAVE_TAG_XSAVEOPT,
    X86_XSAVE_TAG_XSAVES, X87HelperOp, decode_x87_op_tag,
};

const CR0_EM: u64 = 1 << 2;
const CR0_TS: u64 = 1 << 3;
const CR0_NE: u64 = 1 << 5;
const CR0_AM: u64 = 1 << 18;
const CR4_OSXSAVE: u64 = 1 << 18;
const EFER_LME: u64 = 1 << 8;
const EFER_LMA: u64 = 1 << 10;
const FSW_ES: u16 = 1 << 7;

#[inline]
fn is_canonical_48(addr: u64) -> bool {
    ((addr as i64) << 16 >> 16) as u64 == addr
}

#[inline]
fn range_is_canonical(vcpu: &X86_64Vcpu, addr: u64, len: usize) -> bool {
    if vcpu.sregs.efer & (EFER_LME | EFER_LMA) != (EFER_LME | EFER_LMA) || len == 0 {
        return true;
    }
    let Some(last) = u64::try_from(len - 1)
        .ok()
        .and_then(|off| addr.checked_add(off))
    else {
        return false;
    };
    is_canonical_48(addr) && is_canonical_48(last)
}

#[inline]
fn write_range_is_plain_non_code_ram(vcpu: &mut X86_64Vcpu, addr: u64, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if !range_is_canonical(vcpu, addr, len) {
        return false;
    }
    let Some(last) = u64::try_from(len - 1)
        .ok()
        .and_then(|off| addr.checked_add(off))
    else {
        return false;
    };
    // Check every page touched by [addr, last] for SMC code-page collisions.
    let mut page = addr & !0xFFF;
    let last_page = last & !0xFFF;
    loop {
        if vcpu.mmu.is_code_page(page) {
            return false;
        }
        if page == last_page {
            break;
        }
        page = page.wrapping_add(0x1000);
    }
    vcpu.mmu.write_range_is_plain_ram(addr, len, &vcpu.sregs)
}

/// Write `bytes` and, while a verification run keeps an undo log, record the
/// bytes that they replace. Returns whether the write succeeded.
fn write_recorded(vcpu: &mut X86_64Vcpu, addr: u64, bytes: &[u8]) -> bool {
    let recorded = vcpu.jit_step_undo_log;
    vcpu.jit_step_undo_log = vcpu.jit_mem_log.is_some();
    let result = vcpu.write_bytes(addr, bytes);
    vcpu.jit_step_undo_log = recorded;
    result.is_ok()
}

fn x87_from_guest_regs(gr: &GuestRegs) -> rax_smir::ir::context::X86X87State {
    let mut regs = [[0u8; 10]; 8];
    for (i, slot) in regs.iter_mut().enumerate() {
        slot[..8].copy_from_slice(&gr.x87_payload[i].to_le_bytes());
        slot[8..10].copy_from_slice(&(gr.x87_payload_high[i] as u16).to_le_bytes());
    }
    rax_smir::ir::context::X86X87State {
        control_word: gr.x87_control_word as u16,
        status_word: gr.x87_status_word as u16,
        tag_word: gr.x87_tag_word as u16,
        data_ptr: gr.x87_data_ptr,
        instr_ptr: gr.x87_instr_ptr,
        last_opcode: gr.x87_last_opcode as u16,
        regs,
    }
}

fn x87_to_guest_regs(gr: &mut GuestRegs, x87: &rax_smir::ir::context::X86X87State) {
    gr.x87_control_word = u64::from(x87.control_word);
    gr.x87_status_word = u64::from(x87.status_word);
    gr.x87_tag_word = u64::from(x87.tag_word);
    gr.x87_data_ptr = x87.data_ptr;
    gr.x87_instr_ptr = x87.instr_ptr;
    gr.x87_last_opcode = u64::from(x87.last_opcode);
    for (i, raw) in x87.regs.iter().enumerate() {
        gr.x87_payload[i] = u64::from_le_bytes(raw[..8].try_into().unwrap());
        gr.x87_payload_high[i] = u64::from(u16::from_le_bytes([raw[8], raw[9]]));
    }
}

fn eval_fcmov_condition(rflags: u64, condition: Condition) -> Option<bool> {
    let cf = rflags & flags::bits::CF != 0;
    let pf = rflags & flags::bits::PF != 0;
    let zf = rflags & flags::bits::ZF != 0;
    Some(match condition {
        Condition::Ult => cf,
        Condition::Eq => zf,
        Condition::Ule => cf || zf,
        Condition::Parity => pf,
        Condition::Uge => !cf,
        Condition::Ne => !zf,
        Condition::Ugt => !cf && !zf,
        Condition::NoParity => !pf,
        _ => return None,
    })
}

/// Staged plain-RAM memory adapter for `SmirInterpreter::x86_x87_data_step`.
/// Writes are buffered and committed only after the entire x87 step succeeds.
struct StagedPlainRamX87Memory<'a> {
    vcpu: &'a mut X86_64Vcpu,
    /// Address, bytes and length of the one store that an instruction can have.
    staged_write: Option<(u64, [u8; 10], usize)>,
    /// Address and length of the operand that the inline TLB can serve.
    read: Option<(u64, usize)>,
}

impl X87Memory for StagedPlainRamX87Memory<'_> {
    fn read_x87(&mut self, addr: u64, buf: &mut [u8]) -> Result<(), MemoryError> {
        if !range_is_canonical(self.vcpu, addr, buf.len())
            || !self
                .vcpu
                .mmu
                .read_range_is_plain_ram(addr, buf.len(), &self.vcpu.sregs)
        {
            return Err(MemoryError::AccessViolation { addr, write: false });
        }
        let bytes = self
            .vcpu
            .read_bytes(addr, buf.len())
            .map_err(|_| MemoryError::AccessViolation { addr, write: false })?;
        buf.copy_from_slice(&bytes);
        self.read = Some((addr, buf.len()));
        Ok(())
    }

    fn write_x87(&mut self, addr: u64, data: &[u8]) -> Result<(), MemoryError> {
        debug_assert!(self.staged_write.is_none(), "an instruction stores once");
        let mut bytes = [0; 10];
        let Some(staged) = bytes.get_mut(..data.len()) else {
            return Err(MemoryError::AccessViolation { addr, write: true });
        };
        if !write_range_is_plain_non_code_ram(self.vcpu, addr, data.len()) {
            return Err(MemoryError::AccessViolation { addr, write: true });
        }
        staged.copy_from_slice(data);
        self.staged_write = Some((addr, bytes, data.len()));
        Ok(())
    }
}

/// Validate `CLFLUSH`/`CLFLUSHOPT`/`CLWB` against plain RAM. Returns `1` on
/// success and `0` to request exact direct replay on fault.
pub(in crate::cpu::jit) unsafe extern "C" fn rax_jit_cache_control(
    state: *mut GuestRegs,
    addr: u64,
    kind_tag: u64,
) -> u64 {
    // SAFETY: Caller passes a valid aligned `*mut GuestRegs` owned by the JIT frame.
    let Some(state) = (unsafe { state.as_mut() }) else {
        return 0;
    };
    if !matches!(
        kind_tag,
        X86_CACHE_CONTROL_TAG_CLFLUSH
            | X86_CACHE_CONTROL_TAG_CLFLUSHOPT
            | X86_CACHE_CONTROL_TAG_CLWB
    ) {
        return 0;
    }
    // SAFETY: `state.ctx` points to the owning `X86_64Vcpu` during native execution.
    let Some(vcpu) = (unsafe { (state.ctx as *mut X86_64Vcpu).as_mut() }) else {
        return 0;
    };
    vcpu.sync_paging_controls_from_values(state.ac_flag != 0, state.pkru);
    if !range_is_canonical(vcpu, addr, 1) || !vcpu.mmu.read_range_is_plain_ram(addr, 1, &vcpu.sregs)
    {
        return 0;
    }
    1
}

/// Execute one complete `CMPXCHG8B`/`CMPXCHG16B` transaction against plain RAM.
/// Returns `1` on success (having updated `state.gpr[0]`, `state.gpr[2]`, and
/// `state.rflags` ZF) or `0` to request exact direct replay before any commit.
pub(in crate::cpu::jit) unsafe extern "C" fn rax_jit_cmpxchg8b16b(
    state: *mut GuestRegs,
    addr: u64,
    flags_arg: u64,
) -> u64 {
    // SAFETY: Caller passes a valid aligned `*mut GuestRegs` owned by the JIT frame.
    let Some(state) = (unsafe { state.as_mut() }) else {
        return 0;
    };
    // SAFETY: `state.ctx` points to the owning `X86_64Vcpu` during native execution.
    let Some(vcpu) = (unsafe { (state.ctx as *mut X86_64Vcpu).as_mut() }) else {
        return 0;
    };
    vcpu.sync_paging_controls_from_values(state.ac_flag != 0, state.pkru);
    let wide = (flags_arg & 1) != 0;
    let size: usize = if wide { 16 } else { 8 };

    if !range_is_canonical(vcpu, addr, size) {
        return 0;
    }
    if wide && (addr & 15) != 0 {
        // CMPXCHG16B requires 16-byte alignment (#GP(0)).
        return 0;
    }
    if !wide && (addr & 7) != 0 && (state.cr0 & CR0_AM) != 0 && state.ac_flag != 0 && state.cpl == 3
    {
        return 0;
    }
    if !write_range_is_plain_non_code_ram(vcpu, addr, size)
        || !vcpu.mmu.read_range_is_plain_ram(addr, size, &vcpu.sregs)
    {
        return 0;
    }

    // The operand is RAM that the guest can write, so the access succeeds.
    InlineTables::of(state).fill(vcpu, addr, size, AccessType::Write);
    let staged_trace = vcpu.jit_mem_trace.take();
    let record_checkpoint = vcpu.mmu.mem_record_checkpoint();
    if wide {
        let Ok(((old_lo, old_hi), matched)) = vcpu.mmu.atomic_cas_128_mem(
            addr,
            (state.gpr[0], state.gpr[2]),
            (state.gpr[3], state.gpr[1]),
            &vcpu.sregs,
        ) else {
            vcpu.jit_mem_trace = staged_trace;
            vcpu.mmu.restore_mem_record_checkpoint(record_checkpoint);
            return 0;
        };
        let (new_lo, new_hi) = if matched {
            (state.gpr[3], state.gpr[1])
        } else {
            (old_lo, old_hi)
        };
        vcpu.jit_mem_trace = staged_trace;
        vcpu.push_jit_mem_trace((0, addr, 8, old_lo));
        vcpu.push_jit_mem_trace((0, addr + 8, 8, old_hi));
        vcpu.push_jit_mem_trace((1, addr, 8, new_lo));
        vcpu.push_jit_mem_trace((1, addr + 8, 8, new_hi));
        if vcpu.jit_mem_log_active() {
            vcpu.push_jit_mem_log((addr, 8, old_lo));
            vcpu.push_jit_mem_log((addr + 8, 8, old_hi));
        }
        if !matched {
            state.gpr[0] = old_lo;
            state.gpr[2] = old_hi;
        }
        state.rflags =
            (state.rflags & !flags::bits::ZF) | if matched { flags::bits::ZF } else { 0 };
        1
    } else {
        let expected = u64::from(state.gpr[0] as u32) | (u64::from(state.gpr[2] as u32) << 32);
        let replacement = u64::from(state.gpr[3] as u32) | (u64::from(state.gpr[1] as u32) << 32);
        let Ok((old, matched)) =
            vcpu.mmu
                .atomic_cas_mem(addr, 8, expected, replacement, &vcpu.sregs)
        else {
            vcpu.jit_mem_trace = staged_trace;
            vcpu.mmu.restore_mem_record_checkpoint(record_checkpoint);
            return 0;
        };
        let written = if matched { replacement } else { old };
        vcpu.jit_mem_trace = staged_trace;
        vcpu.push_jit_mem_trace((0, addr, 8, old));
        vcpu.push_jit_mem_trace((1, addr, 8, written));
        if vcpu.jit_mem_log_active() {
            vcpu.push_jit_mem_log((addr, 8, old));
        }
        if !matched {
            state.gpr[0] = u64::from(old as u32);
            state.gpr[2] = old >> 32;
        }
        state.rflags =
            (state.rflags & !flags::bits::ZF) | if matched { flags::bits::ZF } else { 0 };
        1
    }
}

/// Execute one helper-backed x87 control or data operation via the shared
/// binary80 x87 core. Returns `1` on clean architectural commit or `0` to
/// deoptimize cleanly at `guest_pc` without modifying state or guest RAM.
///
/// The interpreter runs an instruction that leaves an unmasked exception
/// pending. Native MMX instructions rely on that, because they do not check for
/// the #MF that the pending exception causes.
pub(in crate::cpu::jit) unsafe extern "C" fn rax_jit_x87_op(
    state: *mut GuestRegs,
    addr: u64,
    op_tag: u64,
    st_fop: u64,
    guest_pc: u64,
) -> u64 {
    // SAFETY: Caller passes a valid aligned `*mut GuestRegs` owned by the JIT frame.
    let Some(state) = (unsafe { state.as_mut() }) else {
        return 0;
    };
    // SAFETY: `state.ctx` points to the owning `X86_64Vcpu` during native execution.
    let Some(vcpu) = (unsafe { (state.ctx as *mut X86_64Vcpu).as_mut() }) else {
        return 0;
    };
    vcpu.sync_paging_controls_from_values(state.ac_flag != 0, state.pkru);
    let Some(decoded) = decode_x87_op_tag(op_tag) else {
        return 0;
    };

    if state.cr0 & (CR0_EM | CR0_TS) != 0 {
        return 0;
    }

    let mut x87 = x87_from_guest_regs(state);
    let had_error = x87.status_word & FSW_ES != 0;
    let waiting = match decoded {
        X87HelperOp::Data { .. } => true,
        X87HelperOp::Control(kind) => !matches!(
            kind,
            X86X87ControlKind::StoreStatusWord
                | X86X87ControlKind::StoreControlWord
                | X86X87ControlKind::StoreEnvironment(_)
                | X86X87ControlKind::SaveState(_)
        ),
    };
    if waiting && (state.cr0 & CR0_NE) != 0 && had_error {
        return 0;
    }

    let tables = InlineTables::of(state);
    match decoded {
        X87HelperOp::Control(kind) => {
            let mut staged_write: Option<(u64, Vec<u8>)> = None;
            match kind {
                X86X87ControlKind::StoreStatusWord => {
                    if !write_range_is_plain_non_code_ram(vcpu, addr, 2) {
                        return 0;
                    }
                    staged_write = Some((addr, x87.status_word.to_le_bytes().to_vec()));
                }
                X86X87ControlKind::StoreControlWord => {
                    if !write_range_is_plain_non_code_ram(vcpu, addr, 2) {
                        return 0;
                    }
                    staged_write = Some((addr, x87.control_word.to_le_bytes().to_vec()));
                }
                X86X87ControlKind::LoadControlWord => {
                    if !range_is_canonical(vcpu, addr, 2)
                        || !vcpu.mmu.read_range_is_plain_ram(addr, 2, &vcpu.sregs)
                    {
                        return 0;
                    }
                    let Ok(bytes) = vcpu.read_bytes(addr, 2) else {
                        return 0;
                    };
                    x87.set_control_word(u16::from_le_bytes([bytes[0], bytes[1]]));
                    tables.fill(vcpu, addr, 2, AccessType::Read);
                }
                X86X87ControlKind::LoadEnvironment(width) => {
                    let len = SmirInterpreter::x86_x87_environment_len(width);
                    if !range_is_canonical(vcpu, addr, len)
                        || !vcpu.mmu.read_range_is_plain_ram(addr, len, &vcpu.sregs)
                    {
                        return 0;
                    }
                    let Ok(image) = vcpu.read_bytes(addr, len) else {
                        return 0;
                    };
                    SmirInterpreter::restore_x86_x87_environment(&mut x87, &image, width);
                }
                X86X87ControlKind::StoreEnvironment(width) => {
                    let (image, len) = SmirInterpreter::x86_x87_environment_image(&x87, width);
                    if !write_range_is_plain_non_code_ram(vcpu, addr, len) {
                        return 0;
                    }
                    staged_write = Some((addr, image[..len].to_vec()));
                    x87.set_control_word(x87.control_word | 0x003F);
                }
                X86X87ControlKind::RestoreState(width) => {
                    let len = SmirInterpreter::x86_x87_environment_len(width) + 80;
                    if !range_is_canonical(vcpu, addr, len)
                        || !vcpu.mmu.read_range_is_plain_ram(addr, len, &vcpu.sregs)
                    {
                        return 0;
                    }
                    let Ok(image) = vcpu.read_bytes(addr, len) else {
                        return 0;
                    };
                    SmirInterpreter::restore_x86_x87_state(&mut x87, &image, width);
                }
                X86X87ControlKind::SaveState(width) => {
                    let (image, len) = SmirInterpreter::x86_x87_state_image(&x87, width);
                    if !write_range_is_plain_non_code_ram(vcpu, addr, len) {
                        return 0;
                    }
                    staged_write = Some((addr, image[..len].to_vec()));
                    x87.init();
                }
                _ => return 0,
            }
            if !had_error && x87.status_word & FSW_ES != 0 {
                return 0;
            }
            if let Some((write_addr, bytes)) = staged_write {
                if !write_recorded(vcpu, write_addr, &bytes) {
                    return 0;
                }
                tables.fill(vcpu, write_addr, bytes.len(), AccessType::Write);
            }
            x87_to_guest_regs(state, &x87);
            vcpu.fpu.load_x87(&x87);
            1
        }
        X87HelperOp::Data { kind, has_addr } => {
            let st = (st_fop & 0xFF) as u8;
            let fop = ((st_fop >> 8) & 0xFFFF) as u16;
            if st >= 8 {
                return 0;
            }
            let cond_taken = match kind {
                X86X87DataKind::ConditionalMove(cond) => {
                    let Some(taken) = eval_fcmov_condition(state.rflags, cond) else {
                        return 0;
                    };
                    Some(taken)
                }
                _ => None,
            };
            let mut mem = StagedPlainRamX87Memory {
                vcpu,
                staged_write: None,
                read: None,
            };
            let Ok(eflags_update) = SmirInterpreter::x86_x87_data_step(
                &mut x87,
                &mut mem,
                guest_pc,
                kind,
                has_addr.then_some(addr),
                st,
                fop,
                cond_taken,
            ) else {
                return 0;
            };
            if !had_error && x87.status_word & FSW_ES != 0 {
                return 0;
            }
            if let Some((read_addr, len)) = mem.read {
                tables.fill(mem.vcpu, read_addr, len, AccessType::Read);
            }
            if let Some((write_addr, bytes, len)) = mem.staged_write {
                if !write_recorded(mem.vcpu, write_addr, &bytes[..len]) {
                    return 0;
                }
                tables.fill(mem.vcpu, write_addr, len, AccessType::Write);
            }
            x87_to_guest_regs(state, &x87);
            mem.vcpu.fpu.load_x87(&x87);
            if let Some(update) = eflags_update {
                state.rflags &= !(flags::bits::OF | flags::bits::SF | flags::bits::AF);
                if let Some(codes) = update.codes {
                    state.rflags &= !(flags::bits::ZF | flags::bits::PF | flags::bits::CF);
                    if codes & 0x4000 != 0 {
                        state.rflags |= flags::bits::ZF;
                    }
                    if codes & 0x0400 != 0 {
                        state.rflags |= flags::bits::PF;
                    }
                    if codes & 0x0100 != 0 {
                        state.rflags |= flags::bits::CF;
                    }
                }
            }
            1
        }
    }
}

/// Staged plain-RAM `SmirMemory` adapter used by `rax_jit_xsave`.
struct StagedPlainRamSmirMemory<'a> {
    vcpu: &'a mut X86_64Vcpu,
    staged_writes: Vec<(u64, Vec<u8>)>,
}

impl SmirMemory for StagedPlainRamSmirMemory<'_> {
    fn read(&mut self, addr: GuestAddr, buf: &mut [u8]) -> Result<(), MemoryError> {
        if !range_is_canonical(self.vcpu, addr, buf.len())
            || !self
                .vcpu
                .mmu
                .read_range_is_plain_ram(addr, buf.len(), &self.vcpu.sregs)
        {
            return Err(MemoryError::AccessViolation { addr, write: false });
        }
        let bytes = self
            .vcpu
            .read_bytes(addr, buf.len())
            .map_err(|_| MemoryError::AccessViolation { addr, write: false })?;
        buf.copy_from_slice(&bytes);
        Ok(())
    }

    fn write(&mut self, addr: GuestAddr, data: &[u8]) -> Result<(), MemoryError> {
        if !write_range_is_plain_non_code_ram(self.vcpu, addr, data.len()) {
            return Err(MemoryError::AccessViolation { addr, write: true });
        }
        self.staged_writes.push((addr, data.to_vec()));
        Ok(())
    }

    fn atomic_load(
        &mut self,
        addr: GuestAddr,
        _: MemWidth,
        _: MemoryOrder,
    ) -> Result<u64, MemoryError> {
        Err(MemoryError::AccessViolation { addr, write: false })
    }

    fn atomic_store(
        &mut self,
        addr: GuestAddr,
        _: u64,
        _: MemWidth,
        _: MemoryOrder,
    ) -> Result<(), MemoryError> {
        Err(MemoryError::AccessViolation { addr, write: true })
    }

    fn compare_and_swap(
        &mut self,
        addr: GuestAddr,
        _: u64,
        _: u64,
        _: MemWidth,
        _: MemoryOrder,
        _: MemoryOrder,
    ) -> Result<(u64, bool), MemoryError> {
        Err(MemoryError::AccessViolation { addr, write: true })
    }

    fn atomic_rmw(
        &mut self,
        addr: GuestAddr,
        _: AtomicOp,
        _: u64,
        _: MemWidth,
        _: MemoryOrder,
    ) -> Result<u64, MemoryError> {
        Err(MemoryError::AccessViolation { addr, write: true })
    }

    fn load_exclusive(&mut self, addr: GuestAddr, _: MemWidth) -> Result<u64, MemoryError> {
        Err(MemoryError::AccessViolation { addr, write: false })
    }

    fn store_exclusive(
        &mut self,
        addr: GuestAddr,
        _: u64,
        _: MemWidth,
    ) -> Result<bool, MemoryError> {
        Err(MemoryError::AccessViolation { addr, write: true })
    }

    fn clear_exclusive(&mut self) {}
    fn fence(&mut self, _: FenceKind) {}

    fn probe(&self, addr: GuestAddr, size: usize, write: bool) -> Result<(), MemoryError> {
        if !range_is_canonical(self.vcpu, addr, size) {
            return Err(MemoryError::AccessViolation { addr, write });
        }
        Ok(())
    }
}

/// Execute `FXSAVE`/`FXRSTOR`/`XSAVE*`/`XRSTOR*` against plain RAM and the
/// marshalled `GuestRegs` state. Returns `1` on success or `0` to request exact
/// direct replay before modifying any architectural state or guest memory.
pub(in crate::cpu::jit) unsafe extern "C" fn rax_jit_xsave(
    state: *mut GuestRegs,
    addr: u64,
    op_tag: u64,
) -> u64 {
    // SAFETY: Caller passes a valid aligned `*mut GuestRegs` owned by the JIT frame.
    let Some(state) = (unsafe { state.as_mut() }) else {
        return 0;
    };
    // SAFETY: `state.ctx` points to the owning `X86_64Vcpu` during native execution.
    let Some(vcpu) = (unsafe { (state.ctx as *mut X86_64Vcpu).as_mut() }) else {
        return 0;
    };
    vcpu.sync_paging_controls_from_values(state.ac_flag != 0, state.pkru);
    if state.cr0 & (CR0_EM | CR0_TS) != 0 {
        return 0;
    }

    let kind_code = op_tag & 0xFF;
    let rex_w = (op_tag & X86_XSAVE_TAG_REX_W_BIT) != 0;
    let is_fx = matches!(kind_code, X86_XSAVE_TAG_FXSAVE | X86_XSAVE_TAG_FXRSTOR);
    if is_fx {
        if addr & 0xF != 0 {
            return 0;
        }
    } else {
        if state.cr4 & CR4_OSXSAVE == 0 || addr & 0x3F != 0 {
            return 0;
        }
        if matches!(kind_code, X86_XSAVE_TAG_XSAVES | X86_XSAVE_TAG_XRSTORS) && state.cpl != 0 {
            return 0;
        }
    }

    // Build a SmirContext synchronized with GuestRegs (and vcpu.regs.k when vector_active==0).
    let mut ctx = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.x87 = x87_from_guest_regs(state);
        x86.mxcsr = state.mxcsr as u32;
        x86.xcr0 = state.xcr0;
        x86.cs_l = state.cs_l != 0;
        x86.pkru = state.pkru as u32;
        for i in 0..32 {
            x86.xmm[i][..8].copy_from_slice(&state.zmm[i]);
        }
        x86.k = if state.vector_active != 0 {
            state.k
        } else {
            vcpu.regs.k
        };
        x86.gpr[16..32].copy_from_slice(&state.gpr[16..32]);
    }

    let requested = u64::from(state.gpr[0] as u32) | (u64::from(state.gpr[2] as u32) << 32);
    let mut mem = StagedPlainRamSmirMemory {
        vcpu,
        staged_writes: Vec::new(),
    };

    let is_restore = matches!(
        kind_code,
        X86_XSAVE_TAG_FXRSTOR | X86_XSAVE_TAG_XRSTOR | X86_XSAVE_TAG_XRSTORS
    );
    let ok = match kind_code {
        X86_XSAVE_TAG_FXSAVE => {
            let image = SmirInterpreter::x86_fxsave_image(&ctx, rex_w);
            mem.write(addr, &image).is_ok()
        }
        X86_XSAVE_TAG_FXRSTOR => {
            let mut image = [0u8; 512];
            if mem.read(addr, &mut image).is_err() {
                false
            } else {
                let mxcsr = u32::from_le_bytes(image[24..28].try_into().unwrap());
                if mxcsr & !0x0000_FFFF != 0 {
                    false
                } else {
                    SmirInterpreter::restore_x86_fxsave_image(&mut ctx, &image, rex_w);
                    true
                }
            }
        }
        X86_XSAVE_TAG_XSAVE => SmirInterpreter::save_x86_xsave_standard(
            &ctx,
            &mut mem,
            addr,
            rex_w,
            requested,
            X86XSaveKind::XSave,
        )
        .is_ok(),
        X86_XSAVE_TAG_XSAVEOPT => SmirInterpreter::save_x86_xsave_standard(
            &ctx,
            &mut mem,
            addr,
            rex_w,
            requested,
            X86XSaveKind::XSaveOpt,
        )
        .is_ok(),
        X86_XSAVE_TAG_XSAVEC => {
            SmirInterpreter::save_x86_xsave_compacted(&ctx, &mut mem, addr, rex_w, requested)
                .is_ok()
        }
        X86_XSAVE_TAG_XSAVES => {
            SmirInterpreter::save_x86_xsave_compacted(&ctx, &mut mem, addr, rex_w, requested)
                .is_ok()
        }
        X86_XSAVE_TAG_XRSTOR => matches!(
            SmirInterpreter::restore_x86_xsave(&mut ctx, &mut mem, addr, rex_w, requested, false),
            Ok(true)
        ),
        X86_XSAVE_TAG_XRSTORS => matches!(
            SmirInterpreter::restore_x86_xsave(&mut ctx, &mut mem, addr, rex_w, requested, true),
            Ok(true)
        ),
        _ => false,
    };
    if !ok {
        return 0;
    }
    // An unmasked exception of a native vector instruction would become a host
    // signal, and native MMX instructions do not check for a pending x87
    // exception. The interpreter runs a restore that leads to either.
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs
        && is_restore
    {
        let unmasks = state.vector_active != 0 && !jit_mxcsr_masks_all_exceptions(x86.mxcsr);
        let had_error = state.x87_status_word & u64::from(FSW_ES) != 0;
        if unmasks || !had_error && x86.x87.status_word & FSW_ES != 0 {
            return 0;
        }
    }

    for (write_addr, bytes) in mem.staged_writes {
        if !write_recorded(mem.vcpu, write_addr, &bytes) {
            return 0;
        }
    }

    if is_restore {
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            x87_to_guest_regs(state, &x86.x87);
            mem.vcpu.fpu.load_x87(&x86.x87);
            state.mxcsr = x86.mxcsr;
            mem.vcpu.mxcsr = x86.mxcsr;
            if state.pkru != x86.pkru {
                state.pkru = x86.pkru;
                mem.vcpu.pkru = x86.pkru;
                // The inline TLB holds pages that the previous keys permitted.
                let mut rflags = mem.vcpu.regs.rflags & !flags::bits::AC;
                if state.ac_flag != 0 {
                    rflags |= flags::bits::AC;
                }
                mem.vcpu.prepare_jit_fast_tlbs(rflags, x86.pkru);
            }
            for i in 0..32 {
                state.zmm[i].copy_from_slice(&x86.xmm[i][..8]);
            }
            if state.vector_active != 0 {
                state.k = x86.k;
            } else {
                mem.vcpu.regs.k = x86.k;
            }
            state.gpr[16..32].copy_from_slice(&x86.gpr[16..32]);
        }
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_contracts::{VCpu, VcpuExit};
    use std::sync::Arc;
    use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

    fn make_long_mode_vcpu(code: &[u8], jit_enabled: bool) -> (X86_64Vcpu, Arc<GuestMemoryMmap>) {
        let mem =
            Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x20000)]).unwrap());
        mem.write_slice(code, GuestAddress(0x1000)).unwrap();
        let mut vcpu = X86_64Vcpu::new(0, mem.clone());
        vcpu.sregs.cr0 = 0x0000_0021; // PE | NE
        vcpu.sregs.cr4 = (1 << 9) | (1 << 18); // OSFXSR | OSXSAVE
        vcpu.sregs.efer = (1 << 8) | (1 << 10); // LME | LMA
        vcpu.sregs.cs.l = true;
        vcpu.sregs.cs.selector = 0x08;
        vcpu.xcr0 = 0x7; // x87 | SSE | AVX
        vcpu.regs.rip = 0x1000;
        vcpu.regs.rsp = 0x8000;
        vcpu.regs.rflags = 0x2;
        vcpu.set_jit_enabled(jit_enabled);
        vcpu.set_jit_mem(jit_enabled);
        (vcpu, mem)
    }

    fn run_until_hlt(vcpu: &mut X86_64Vcpu) {
        for _ in 0..50_000 {
            match vcpu.run().expect("vcpu run") {
                VcpuExit::Hlt if vcpu.halted => return,
                VcpuExit::Hlt => continue, // periodic ~1ms wall-clock housekeeping yield
                other => panic!("unexpected vcpu exit: {other:?}"),
            }
        }
        panic!("vcpu did not reach HLT");
    }

    #[test]
    fn native_vcpu_cmpxchg8b_and_cmpxchg16b_hot_loop_match_direct() {
        // Assembled with llvm-mc:
        //   loop1:
        //     cmpxchg8b [rsi]       ; 0F C7 0E
        //     cmpxchg8b [rsi]       ; 0F C7 0E
        //     cmpxchg16b [rdi]      ; 48 0F C7 0F
        //     cmpxchg16b [rdi]      ; 48 0F C7 0F
        //     dec r8                ; 49 FF C8
        //     jnz loop1             ; 75 ED (-19)
        //     hlt                   ; F4
        let code: &[u8] = &[
            0x0F, 0xC7, 0x0E, 0x0F, 0xC7, 0x0E, 0x48, 0x0F, 0xC7, 0x0F, 0x48, 0x0F, 0xC7, 0x0F,
            0x49, 0xFF, 0xC8, 0x75, 0xED, 0xF4,
        ];

        let run_case = |jit: bool| {
            let (mut vcpu, mem) = make_long_mode_vcpu(code, jit);
            mem.write_slice(
                &0x1122_3344_5566_7788u64.to_le_bytes(),
                GuestAddress(0x4000),
            )
            .unwrap();
            mem.write_slice(
                &0xAABB_CCDD_EEFF_0011u64.to_le_bytes(),
                GuestAddress(0x4100),
            )
            .unwrap();
            mem.write_slice(
                &0x2233_4455_6677_8899u64.to_le_bytes(),
                GuestAddress(0x4108),
            )
            .unwrap();
            vcpu.regs.rsi = 0x4000;
            vcpu.regs.rdi = 0x4100;
            vcpu.regs.rax = 0;
            vcpu.regs.rdx = 0;
            vcpu.regs.rbx = 0xCAFE_BABE_DEAD_BEEF;
            vcpu.regs.rcx = 0x0123_4567_89AB_CDEF;
            vcpu.regs.r8 = 128;
            run_until_hlt(&mut vcpu);
            vcpu.materialize_flags();
            let mut m8 = [0u8; 8];
            let mut m16 = [0u8; 16];
            mem.read_slice(&mut m8, GuestAddress(0x4000)).unwrap();
            mem.read_slice(&mut m16, GuestAddress(0x4100)).unwrap();
            (
                vcpu.regs.rax,
                vcpu.regs.rdx,
                vcpu.regs.rflags,
                m8,
                m16,
                vcpu.jit_region_count(),
            )
        };

        let direct = run_case(false);
        let jit = run_case(true);
        assert!(jit.5 > 0, "CMPXCHG8B/16B hot loop must compile natively");
        assert_eq!(jit.0, direct.0, "RAX mismatch");
        assert_eq!(jit.1, direct.1, "RDX mismatch");
        assert_eq!(jit.2, direct.2, "RFLAGS mismatch");
        assert_eq!(jit.3, direct.3, "8-byte memory mismatch");
        assert_eq!(jit.4, direct.4, "16-byte memory mismatch");
    }

    #[test]
    fn native_vcpu_fxsave_xsave_and_clflush_hot_loop_match_direct() {
        // Assembled with llvm-mc:
        //   loop2:
        //     fxsave64 [rsi]        ; 48 0F AE 06
        //     fxrstor64 [rsi]       ; 48 0F AE 0E
        //     xsave64 [rdi]         ; 48 0F AE 27
        //     xrstor64 [rdi]        ; 48 0F AE 2F
        //     clflush [rsi]         ; 0F AE 3E
        //     clflushopt [rsi]      ; 66 0F AE 3E
        //     clwb [rsi]            ; 66 0F AE 36
        //     dec r8                ; 49 FF C8
        //     jnz loop2             ; 75 E0 (-32)
        //     hlt                   ; F4
        let code: &[u8] = &[
            0x48, 0x0F, 0xAE, 0x06, 0x48, 0x0F, 0xAE, 0x0E, 0x48, 0x0F, 0xAE, 0x27, 0x48, 0x0F,
            0xAE, 0x2F, 0x0F, 0xAE, 0x3E, 0x66, 0x0F, 0xAE, 0x3E, 0x66, 0x0F, 0xAE, 0x36, 0x49,
            0xFF, 0xC8, 0x75, 0xE0, 0xF4,
        ];

        let run_case = |jit: bool| {
            let (mut vcpu, mem) = make_long_mode_vcpu(code, jit);
            vcpu.regs.rsi = 0x5000;
            vcpu.regs.rdi = 0x6000;
            vcpu.regs.rax = 0x7;
            vcpu.regs.rdx = 0;
            vcpu.regs.r8 = 128;
            vcpu.mxcsr = 0x3F80;
            vcpu.regs.xmm[0] = [0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210];
            vcpu.regs.ymm_high[0] = [0xDEAD_BEEF_CAFE_BABE, 0x1357_9BDF_2468_ACE0];
            vcpu.fpu.set_st(0, 3.5);
            run_until_hlt(&mut vcpu);
            let mut fx = [0u8; 464];
            let mut xs = [0u8; 832];
            mem.read_slice(&mut fx, GuestAddress(0x5000)).unwrap();
            mem.read_slice(&mut xs, GuestAddress(0x6000)).unwrap();
            (
                vcpu.mxcsr,
                vcpu.regs.xmm[0],
                vcpu.regs.ymm_high[0],
                vcpu.fpu.get_st_raw(0),
                fx,
                xs,
                vcpu.jit_region_count(),
            )
        };

        let direct = run_case(false);
        let jit = run_case(true);
        assert!(
            jit.6 > 0,
            "FXSAVE/XSAVE/CLFLUSH hot loop must compile natively"
        );
        assert_eq!(jit.0, direct.0, "MXCSR mismatch");
        assert_eq!(jit.1, direct.1, "XMM0 mismatch");
        assert_eq!(jit.2, direct.2, "YMM0 high mismatch");
        assert_eq!(jit.3, direct.3, "x87 ST(0) mismatch");
        assert_eq!(jit.4, direct.4, "FXSAVE image mismatch");
        assert_eq!(jit.5, direct.5, "XSAVE image mismatch");
    }

    #[test]
    fn native_vcpu_helper_backed_x87_pipeline_matches_direct() {
        // Assembled with llvm-mc:
        //   loop3:
        //     fnstcw [rbp]          ; D9 7D 00
        //     fldcw [rbp]           ; D9 6D 00
        //     fld qword ptr [rsi]   ; DD 06
        //     fldpi                 ; D9 EB
        //     faddp st(1), st(0)    ; DE C1
        //     fsqrt                 ; D9 FA
        //     fstp qword ptr [rdi]  ; DD 1F
        //     fnstsw [rbp + 4]      ; DD 7D 04
        //     dec r8                ; 49 FF C8
        //     jnz loop3             ; 75 E8 (-24)
        //     hlt                   ; F4
        let code: &[u8] = &[
            0xD9, 0x7D, 0x00, 0xD9, 0x6D, 0x00, 0xDD, 0x06, 0xD9, 0xEB, 0xDE, 0xC1, 0xD9, 0xFA,
            0xDD, 0x1F, 0xDD, 0x7D, 0x04, 0x49, 0xFF, 0xC8, 0x75, 0xE8, 0xF4,
        ];

        let run_case = |jit: bool| {
            let (mut vcpu, mem) = make_long_mode_vcpu(code, jit);
            mem.write_slice(
                &12.858_407_346_410_207f64.to_le_bytes(),
                GuestAddress(0x4000),
            )
            .unwrap();
            vcpu.regs.rsi = 0x4000;
            vcpu.regs.rdi = 0x4010;
            vcpu.regs.rbp = 0x4020;
            vcpu.regs.r8 = 128;
            run_until_hlt(&mut vcpu);
            let mut out_f64 = [0u8; 8];
            let mut cw_sw = [0u8; 8];
            mem.read_slice(&mut out_f64, GuestAddress(0x4010)).unwrap();
            mem.read_slice(&mut cw_sw, GuestAddress(0x4020)).unwrap();
            (
                u64::from_le_bytes(out_f64),
                cw_sw,
                vcpu.fpu.control_word,
                vcpu.fpu.status_word,
                vcpu.fpu.tag_word,
                vcpu.jit_region_count(),
            )
        };

        let direct = run_case(false);
        let jit = run_case(true);
        assert!(
            jit.5 > 0,
            "helper-backed x87 hot loop must compile natively"
        );
        assert_eq!(jit.0, direct.0, "FSTP f64 result mismatch");
        assert_eq!(jit.1, direct.1, "FNSTCW/FNSTSW memory mismatch");
        assert_eq!(jit.2, direct.2, "FCW mismatch");
        assert_eq!(jit.3, direct.3, "FSW mismatch");
        assert_eq!(jit.4, direct.4, "FTW mismatch");
        assert!((f64::from_bits(jit.0) - 4.0).abs() < 1e-12);
    }

    #[test]
    fn stores_of_a_verified_run_can_be_undone() {
        const OPERAND: u64 = 0x4003;
        /// FNSTENV with 16-bit operand size, which stores 14 bytes.
        const STORE_ENVIRONMENT: u64 = 5;

        let data = |kind| rax_smir_x86_64::lower::encode_x87_data_tag(kind, true).unwrap();
        let store_integer = X86X87DataKind::StoreInteger {
            width: rax_smir::ir::ops::X86X87IntWidth::I32,
            pop: true,
            truncate: true,
        };
        let old: [u8; 16] = std::array::from_fn(|index| 0x40 + index as u8);
        for tag in [
            data(store_integer),
            data(X86X87DataKind::StorePopExtended),
            STORE_ENVIRONMENT,
        ] {
            let (mut vcpu, mem) = make_long_mode_vcpu(&[0xF4], true);
            mem.write_slice(&old, GuestAddress(OPERAND)).unwrap();
            let mut gr = GuestRegs::default();
            gr.ctx = (&mut vcpu as *mut X86_64Vcpu) as u64;
            gr.cr0 = vcpu.sregs.cr0;
            gr.x87_control_word = 0x037F;
            gr.x87_tag_word = 0xFFFF;
            vcpu.jit_mem_log = Some(Vec::new());

            // SAFETY: `gr` is live, and its context is the CPU of this test.
            let completed = unsafe { rax_jit_x87_op(&mut gr, OPERAND, tag, 0, 0x1000) };

            assert_eq!(completed, 1, "{tag:#x}");
            let mut bytes = [0; 16];
            mem.read_slice(&mut bytes, GuestAddress(OPERAND)).unwrap();
            assert_ne!(bytes, old, "{tag:#x}");
            for (address, size, value) in vcpu.jit_mem_log.take().unwrap().into_iter().rev() {
                vcpu.write_mem(address, value, size).unwrap();
            }
            mem.read_slice(&mut bytes, GuestAddress(OPERAND)).unwrap();
            assert_eq!(bytes, old, "{tag:#x}");
        }

        // The log of the tests has no room for this image. A run without a log is
        // not compared.
        let (mut vcpu, _mem) = make_long_mode_vcpu(&[0xF4], true);
        let mut gr = GuestRegs::default();
        gr.ctx = (&mut vcpu as *mut X86_64Vcpu) as u64;
        gr.cr0 = vcpu.sregs.cr0;
        gr.cr4 = vcpu.sregs.cr4;
        gr.xcr0 = vcpu.xcr0;
        vcpu.jit_mem_log = Some(Vec::new());
        // SAFETY: as above.
        let completed = unsafe { rax_jit_xsave(&mut gr, 0x5000, X86_XSAVE_TAG_FXSAVE) };
        assert_eq!(completed, 1);
        assert_eq!(vcpu.jit_mem_log, None);
    }

    #[test]
    fn helper_callbacks_reject_faulting_inputs_without_committing_state() {
        let (mut vcpu, mem) = make_long_mode_vcpu(&[0xF4], true);
        let mut gr = GuestRegs::default();
        gr.ctx = (&mut vcpu as *mut X86_64Vcpu) as u64;
        gr.cr0 = vcpu.sregs.cr0;
        gr.cr4 = vcpu.sregs.cr4;
        gr.xcr0 = vcpu.xcr0;

        // 1. Unaligned CMPXCHG16B must fail closed (return 0) without mutating RAX/RDX/RFLAGS.
        gr.gpr[0] = 0x1111;
        gr.gpr[2] = 0x2222;
        gr.rflags = 0x2;
        assert_eq!(unsafe { rax_jit_cmpxchg8b16b(&mut gr, 0x4008, 1) }, 0);
        assert_eq!(gr.gpr[0], 0x1111);
        assert_eq!(gr.gpr[2], 0x2222);
        assert_eq!(gr.rflags, 0x2);

        // 2. FXRSTOR with reserved MXCSR bits set must fail closed without mutating MXCSR.
        let mut bad_fx = [0u8; 512];
        bad_fx[24..28].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        mem.write_slice(&bad_fx, GuestAddress(0x5000)).unwrap();
        gr.mxcsr = 0x1F80;
        assert_eq!(
            unsafe { rax_jit_xsave(&mut gr, 0x5000, X86_XSAVE_TAG_FXRSTOR) },
            0
        );
        assert_eq!(gr.mxcsr, 0x1F80);

        // 3. Helper-backed x87 with CR0.TS=1 must fail closed without mutating FSW/TOP.
        gr.cr0 |= CR0_TS;
        gr.x87_status_word = 0x0000;
        let pi_tag = rax_smir_x86_64::lower::encode_x87_data_tag(
            X86X87DataKind::LoadConstant(rax_smir::ir::ops::X86X87Constant::Pi),
            false,
        )
        .unwrap();
        assert_eq!(
            unsafe { rax_jit_x87_op(&mut gr, 0, pi_tag, 0x01EB00, 0x1000) },
            0
        );
        assert_eq!(gr.x87_status_word, 0x0000);

        // 4. CLFLUSH on non-canonical address must fail closed (return 0).
        assert_eq!(
            unsafe {
                rax_jit_cache_control(
                    &mut gr,
                    0x0001_0000_0000_0000,
                    X86_CACHE_CONTROL_TAG_CLFLUSH,
                )
            },
            0
        );
    }
}
