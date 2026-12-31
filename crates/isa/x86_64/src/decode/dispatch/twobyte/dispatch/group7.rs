//! Two-byte opcode instruction implementation for x86_64 emulator.

use rax_contracts::VcpuExit;
use rax_core::error::Result;

use super::super::xsave::StateTransfer;
use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::decode::{MemoryOperand, Operand};
use crate::execute;
use crate::flags;
use crate::mxcsr_value_is_valid;

const CR0_TS: u64 = 1 << 3;
const CR4_FSGSBASE: u64 = 1 << 16;
const CR4_PKE: u64 = 1 << 22;

#[inline(always)]
fn is_canonical_48(addr: u64) -> bool {
    ((addr as i64) << 16 >> 16) as u64 == addr
}

/// Whether the prefixes of 0F AE /`group` with a memory operand select no
/// instruction.
///
/// The CPU has neither PTWRITE (F3 /4) nor the shadow stack of CLRSSBSY (F3 /6).
pub(crate) fn group_15_memory_is_reserved(ctx: &InsnContext, group: u8) -> bool {
    match group {
        4 | 5 => ctx.operand_size_override || ctx.rep_prefix.is_some(),
        6 | 7 => ctx.rep_prefix.is_some(),
        _ => false,
    }
}

impl X86_64Vcpu {
    #[inline(always)]
    fn monitor_mwait_cpl0(&self) -> bool {
        self.cpl() == 0
    }

    #[inline(always)]
    fn clac_stac_allowed(&self) -> bool {
        self.cpl() == 0
    }

    #[inline(always)]
    fn monitor_mwait_extension(&self) -> u64 {
        if self.sregs.cs.l {
            self.regs.rcx
        } else {
            u64::from(self.regs.rcx as u32)
        }
    }

    #[inline(always)]
    pub(crate) fn require_cr0_ts_clear_for_nm(&mut self) -> Result<bool> {
        if self.sregs.cr0 & CR0_TS != 0 {
            self.inject_exception(7, None)?;
            return Ok(false);
        }
        Ok(true)
    }

    #[inline(always)]
    fn require_cr4_bit_for_ud(&mut self, bit: u64) -> Result<bool> {
        if self.sregs.cr4 & bit == 0 {
            self.inject_undefined_instruction()?;
            return Ok(false);
        }
        Ok(true)
    }

    #[inline(always)]
    pub(crate) fn execute_0f01(&mut self, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
        // Peek at modrm to determine instruction
        let modrm = ctx.peek_u8()?;

        // Check for special instructions with mod=3
        if modrm >> 6 == 3 {
            match modrm {
                0xC0 | 0xCF | 0xD7 => {
                    // ENCLV, ENCLS, and ENCLU are Intel SGX root instructions.
                    // The fixed profile never enters an active RTM transaction
                    // and does not enumerate SGX or any leaf-12H SGX
                    // capability, so #UD precedes VMX, CPL, CR0.TS, leaf, and
                    // architectural-state checks for all three fixed encodings.
                    ctx.consume_u8()?; // consume modrm
                    self.inject_undefined_instruction()
                }
                0xC1 => {
                    // VMCALL (0x0F 0x01 0xC1) - VMX hypercall
                    ctx.consume_u8()?; // consume modrm
                    // In a real hypervisor, this would cause a VM exit.
                    // When running without VMX, this should generate #UD.
                    // For our emulator, treat as NOP - kernel uses this for
                    // paravirtualized hints in delay loops.
                    self.regs.rip += ctx.cursor as u64;
                    Ok(None)
                }
                0xC6 => {
                    // NP/F2/F3 forms select WRMSRNS/RDMSRLIST/WRMSRLIST.
                    // The fixed CPUID profile exposes neither WRMSRNS nor
                    // MSRLIST, so feature absence raises #UD before mode,
                    // privilege, register, memory, or MSR state is observed.
                    ctx.consume_u8()?; // consume modrm
                    self.inject_undefined_instruction()
                }
                0xC8 => {
                    ctx.consume_u8()?; // consume modrm
                    // MONITOR is available in the fixed guest CPUID profile but
                    // remains privileged. Undefined optional extensions fault
                    // before the architecturally ordered byte read.
                    if !self.monitor_mwait_cpl0() {
                        return self.inject_undefined_instruction();
                    }
                    if self.monitor_mwait_extension() != 0 {
                        self.inject_exception(13, Some(0))?;
                        return Ok(None);
                    }
                    // Monitor hardware state is intentionally not retained;
                    // the deterministic MWAIT profile returns immediately.
                    let operand = MemoryOperand::at_register(self, ctx, 0);
                    execute::system::monitor_address(self, &operand, ctx.cursor as u64)
                }
                0xC9 => {
                    ctx.consume_u8()?; // consume modrm
                    if !self.monitor_mwait_cpl0() {
                        return self.inject_undefined_instruction();
                    }
                    // CPUID.05H:ECX[1]=0, so RCX[0] is not an accepted
                    // interrupt-break extension and every RCX bit is reserved.
                    if self.monitor_mwait_extension() != 0 {
                        self.inject_exception(13, Some(0))?;
                        return Ok(None);
                    }
                    self.regs.rip += ctx.cursor as u64;
                    Ok(None)
                }
                0xD0 => {
                    // XGETBV (0F 01 D0) - read extended control register XCR[ECX].
                    ctx.consume_u8()?; // consume modrm
                    execute::system::read_extended_control(self, ctx.cursor as u64)
                }
                0xD1 => {
                    // XSETBV (0F 01 D1) - write XCR[ECX] from EDX:EAX (privileged).
                    ctx.consume_u8()?; // consume modrm
                    execute::system::write_extended_control(self, ctx.cursor as u64)
                }
                0xD4 => {
                    // VMFUNC (0x0F 0x01 0xD4) requires VMX operation. The
                    // emulator does not expose VMX execution state, so this
                    // form is #UD.
                    ctx.consume_u8()?; // consume modrm
                    self.inject_undefined_instruction()
                }
                0xD5 => {
                    ctx.consume_u8()?; // consume modrm
                    execute::system::end_transaction(self)
                }
                0xD9 if ctx.rep_prefix.is_some() || ctx.has_rex2() => {
                    // AMD assigns F2/F3 0F 01 D9 to VMGEXIT. This emulator
                    // exposes neither SVM nor SEV-ES, so the aliases are #UD.
                    // REX2 is Intel APX while VMMCALL is AMD-only; the
                    // compressed D9 form is therefore undefined as well.
                    ctx.consume_u8()?; // consume modrm
                    self.inject_undefined_instruction()
                }
                0xD9 => {
                    // VMMCALL (0x0F 0x01 0xD9) - AMD SVM hypercall
                    ctx.consume_u8()?; // consume modrm
                    // The deterministic non-virtualized profile treats the
                    // ordinary encoding as a paravirtualized hint, like VMCALL.
                    self.regs.rip += ctx.cursor as u64;
                    Ok(None)
                }
                0xD6 => {
                    // Outside transactional execution XTEST sets ZF and clears
                    // CF/PF/AF/SF/OF. The emulator has no transactional state,
                    // so every XTEST follows this path.
                    ctx.consume_u8()?; // consume modrm
                    self.clear_lazy_flags();
                    const STATUS_MASK: u64 = flags::bits::CF
                        | flags::bits::PF
                        | flags::bits::AF
                        | flags::bits::ZF
                        | flags::bits::SF
                        | flags::bits::OF;
                    self.regs.rflags = (self.regs.rflags & !STATUS_MASK) | flags::bits::ZF;
                    self.regs.rip += ctx.cursor as u64;
                    Ok(None)
                }
                0xD8 | 0xDA..=0xDF => {
                    // VMRUN, VMLOAD, VMSAVE, STGI, CLGI, SKINIT, and INVLPGA
                    // require AMD SVM or an associated optional facility. The
                    // fixed guest profile advertises none of SVM, SVML, DEV,
                    // or SKINIT and keeps EFER.SVME reserved, so #UD precedes
                    // CPL, operand, and architectural-state checks.
                    ctx.consume_u8()?; // consume modrm
                    self.inject_undefined_instruction()
                }
                0xCA => {
                    // CLAC (0x0F 0x01 0xCA) - Clear AC flag
                    ctx.consume_u8()?; // consume modrm
                    if !self.clac_stac_allowed() {
                        return self.inject_undefined_instruction();
                    }
                    // Materialize (do not discard) pending status flags: CLAC
                    // changes only AC.
                    self.materialize_flags();
                    self.regs.rflags &= !flags::bits::AC;
                    self.regs.rip += ctx.cursor as u64;
                    Ok(None)
                }
                0xCB => {
                    // STAC (0x0F 0x01 0xCB) - Set AC flag
                    ctx.consume_u8()?; // consume modrm
                    if !self.clac_stac_allowed() {
                        return self.inject_undefined_instruction();
                    }
                    // Materialize (do not discard) pending status flags: STAC
                    // changes only AC.
                    self.materialize_flags();
                    self.regs.rflags |= flags::bits::AC;
                    self.regs.rip += ctx.cursor as u64;
                    Ok(None)
                }
                0xE8 | 0xE9 if ctx.rep_prefix == Some(0xF2) => {
                    // XSUSLDTRK/XRESLDTRK require TSXLDTRK, which the emulator
                    // does not expose. Keep the F2 forms distinct from SERIALIZE.
                    ctx.consume_u8()?; // consume modrm
                    self.inject_undefined_instruction()
                }
                0xE8 if ctx.rep_prefix == Some(0xF3) => {
                    // SETSSBSY is a CET shadow-stack instruction. The emulator
                    // does not expose CET shadow stacks, so this form is #UD.
                    ctx.consume_u8()?; // consume modrm
                    self.inject_undefined_instruction()
                }
                0xE8 => {
                    // SERIALIZE (0x0F 0x01 0xE8) - Serialize instruction execution
                    ctx.consume_u8()?; // consume modrm
                    execute::system::serialize(self, ctx.cursor as u64)
                }
                0xEA if ctx.rep_prefix == Some(0xF3) => {
                    // SAVEPREVSSP is a CET shadow-stack instruction. The emulator
                    // does not expose CET shadow stacks, so this form is #UD.
                    ctx.consume_u8()?; // consume modrm
                    self.inject_undefined_instruction()
                }
                0xEC..=0xEF if ctx.rep_prefix == Some(0xF3) => {
                    // UIRET/TESTUI/CLUI/STUI require User Interrupts, which the
                    // emulator does not expose. Without this prefix-sensitive
                    // guard, CLUI/STUI aliases would be decoded as RDPKRU/WRPKRU.
                    ctx.consume_u8()?; // consume modrm
                    self.inject_undefined_instruction()
                }
                0xEE => {
                    // RDPKRU (0x0F 0x01 0xEE) - Read PKRU into EAX, clear EDX
                    ctx.consume_u8()?; // consume modrm
                    if !self.require_cr4_bit_for_ud(CR4_PKE)? {
                        return Ok(None);
                    }
                    if (self.regs.rcx as u32) != 0 {
                        self.inject_exception(13, Some(0))?;
                        return Ok(None);
                    }
                    self.regs.rax = self.pkru as u64;
                    self.regs.rdx = 0;
                    self.regs.rip += ctx.cursor as u64;
                    Ok(None)
                }
                0xEF => {
                    // WRPKRU (0x0F 0x01 0xEF) - Write EAX into PKRU
                    ctx.consume_u8()?; // consume modrm
                    if !self.require_cr4_bit_for_ud(CR4_PKE)? {
                        return Ok(None);
                    }
                    if (self.regs.rcx as u32) != 0 || (self.regs.rdx as u32) != 0 {
                        self.inject_exception(13, Some(0))?;
                        return Ok(None);
                    }
                    self.pkru = self.regs.rax as u32;
                    self.regs.rip += ctx.cursor as u64;
                    Ok(None)
                }
                0xF8 => {
                    // SWAPGS (0x0F 0x01 0xF8): #UD outside 64-bit mode,
                    // then #GP(0) at CPL != 0, before either base is committed.
                    ctx.consume_u8()?; // consume modrm
                    if !self.sregs.cs.l {
                        return self.inject_undefined_instruction();
                    }
                    if self.cpl() != 0 {
                        self.inject_exception(13, Some(0))?;
                        return Ok(None);
                    }
                    // Exchange GS.base with IA32_KERNEL_GS_BASE MSR (0xC0000102)
                    let gs_base = self.sregs.gs.base;
                    let kernel_gs_base = self.kernel_gs_base;
                    self.sregs.gs.base = kernel_gs_base;
                    self.kernel_gs_base = gs_base;
                    self.regs.rip += ctx.cursor as u64;
                    Ok(None)
                }
                0xF9 => {
                    // RDTSCP (0x0F 0x01 0xF9)
                    ctx.consume_u8()?; // consume modrm
                    execute::system::rdtscp(self, ctx)
                }
                _ => execute::system::group7(self, ctx),
            }
        } else {
            execute::system::group7(self, ctx)
        }
    }

    /// Execute 0x0F 0xAE opcodes (Group 15 - fences, CLFLUSH, etc.)
    #[inline(always)]
    pub(crate) fn execute_0fae(&mut self, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
        let modrm = ctx.consume_u8()?;
        let reg_op = (modrm >> 3) & 0x07;

        if reg_op == 4 && ctx.rep_prefix == Some(0xF3) {
            // The deterministic CPUID profile returns zero for leaf 14H, so
            // PTWRITE must #UD before observing either register or memory data.
            return self.inject_undefined_instruction();
        }

        // Memory fences and FSGSBASE (mod=3, specific reg values)
        if modrm >> 6 == 3 {
            let rm = (modrm & 0x07) | ctx.any_rex_b();
            if matches!(reg_op, 0..=3) && ctx.rep_prefix == Some(0xF3) {
                // FSGSBASE is defined only in 64-bit mode and has no W16 form.
                if !self.sregs.cs.l || (ctx.operand_size_override && !ctx.any_rex_w()) {
                    return self.inject_undefined_instruction();
                }
            }
            match reg_op {
                // WAITPKG register forms using the 0F AE /6 slot.
                6 if ctx.rep_prefix == Some(0xF3) => {
                    // UMONITOR performs the permission checks and ordered byte
                    // read but does not retain monitor hardware state.
                    let operand = MemoryOperand::at_register(self, ctx, rm);
                    execute::system::monitor_address(self, &operand, ctx.cursor as u64)
                }
                6 if ctx.rep_prefix == Some(0xF2) || ctx.operand_size_override => {
                    execute::system::wait_for_deadline(self, rm, ctx.cursor as u64)
                }
                // FSGSBASE instructions (require F3 prefix)
                0 if ctx.rep_prefix == Some(0xF3) => {
                    // RDFSBASE - Read FS base to register
                    if !self.require_cr4_bit_for_ud(CR4_FSGSBASE)? {
                        return Ok(None);
                    }
                    let value = if ctx.any_rex_w() {
                        self.sregs.fs.base
                    } else {
                        self.sregs.fs.base & 0xFFFF_FFFF
                    };
                    self.set_reg(rm, value, if ctx.any_rex_w() { 8 } else { 4 });
                    self.regs.rip += ctx.cursor as u64;
                    Ok(None)
                }
                1 if ctx.rep_prefix == Some(0xF3) => {
                    // RDGSBASE - Read GS base to register
                    if !self.require_cr4_bit_for_ud(CR4_FSGSBASE)? {
                        return Ok(None);
                    }
                    let value = if ctx.any_rex_w() {
                        self.sregs.gs.base
                    } else {
                        self.sregs.gs.base & 0xFFFF_FFFF
                    };
                    self.set_reg(rm, value, if ctx.any_rex_w() { 8 } else { 4 });
                    self.regs.rip += ctx.cursor as u64;
                    Ok(None)
                }
                2 if ctx.rep_prefix == Some(0xF3) => {
                    // WRFSBASE - Write register to FS base
                    if !self.require_cr4_bit_for_ud(CR4_FSGSBASE)? {
                        return Ok(None);
                    }
                    let value = if ctx.any_rex_w() {
                        self.get_reg(rm, 8)
                    } else {
                        self.get_reg(rm, 4)
                    };
                    if !is_canonical_48(value) {
                        self.inject_exception(13, Some(0))?;
                        return Ok(None);
                    }
                    self.sregs.fs.base = value;
                    self.regs.rip += ctx.cursor as u64;
                    Ok(None)
                }
                3 if ctx.rep_prefix == Some(0xF3) => {
                    // WRGSBASE - Write register to GS base
                    if !self.require_cr4_bit_for_ud(CR4_FSGSBASE)? {
                        return Ok(None);
                    }
                    let value = if ctx.any_rex_w() {
                        self.get_reg(rm, 8)
                    } else {
                        self.get_reg(rm, 4)
                    };
                    if !is_canonical_48(value) {
                        self.inject_exception(13, Some(0))?;
                        return Ok(None);
                    }
                    self.sregs.gs.base = value;
                    self.regs.rip += ctx.cursor as u64;
                    Ok(None)
                }
                5 if ctx.rep_prefix == Some(0xF3) => {
                    // INCSSPD/INCSSPQ are CET shadow-stack instructions. The
                    // emulator does not expose CET shadow stacks, so these
                    // F3-prefixed register forms are #UD instead of LFENCE.
                    self.inject_undefined_instruction()
                }
                5 => execute::system::lfence(self, ctx), // LFENCE (E8-EF)
                6 => execute::system::mfence(self, ctx), // MFENCE (F0-F7)
                7 => execute::system::sfence(self, ctx), // SFENCE (F8-FF)
                _ => {
                    self.inject_exception(6, None)?;
                    Ok(None)
                }
            }
        } else {
            if group_15_memory_is_reserved(ctx, reg_op) {
                return self.inject_undefined_instruction();
            }

            // Memory operand forms (FXSAVE, FXRSTOR, LDMXCSR, STMXCSR, XSAVE, XRSTOR, CLFLUSH)
            // ModRM belongs to the operand.
            ctx.cursor -= 1;
            let (_, Operand::Memory(operand)) = ctx.parse_modrm(self)? else {
                unreachable!("0F AE has the memory form here");
            };
            let length = ctx.cursor as u64;
            if let Some(transfer) = StateTransfer::in_group_15(ctx, reg_op) {
                return self.execute_state_transfer(transfer, &operand, ctx.any_rex_w(), length);
            }

            if matches!(reg_op, 6 | 7) {
                // CLWB, CLFLUSH and CLFLUSHOPT
                return execute::system::flush_cache_line(self, &operand, length);
            }
            let addr = operand.linear_address(self);
            match reg_op {
                2 => {
                    if !self.require_cr0_ts_clear_for_nm()? {
                        return Ok(None);
                    }
                    // LDMXCSR - load MXCSR register from memory
                    let value = self.read_mem32(addr)?;
                    if !mxcsr_value_is_valid(value) {
                        self.inject_exception(13, Some(0))?;
                        return Ok(None);
                    }
                    self.mxcsr = value;
                    self.regs.rip += length;
                    Ok(None)
                }
                _ => {
                    if !self.require_cr0_ts_clear_for_nm()? {
                        return Ok(None);
                    }
                    // STMXCSR - store MXCSR register to memory
                    self.write_mem(addr, self.mxcsr as u64, 4)?;
                    self.regs.rip += length;
                    Ok(None)
                }
            }
        }
    }
}
