//! Context save/restore: a self-contained snapshot of CPU state, extended
//! emulator state, and all mapped memory and its contents.
//!
//! The blob format is versioned and little-endian:
//! ```text
//!   magic   u32  = 0x52415843 ("RAXC")
//!   version u32  = architecture-specific format (see below)
//!   arch    i32
//!   mode    u32
//!   flags   u32  (bit0: extended emulator state present)
//!   cpu_len u64; cpu_bytes[cpu_len]      (legacy fixed-width codec of CpuState)
//!   emu_len u64; emu_bytes[emu_len]      (legacy fixed-width codec of EmulatorState; if flag)
//!   [format 11: profile, features, board (u32 each), optional user coprocessors]
//!   [formats 3/11 user: arm_len u64 = 20; TLS + exclusive-monitor bytes[20]]
//!   [formats 5/6/7/8/9/10 and 11 system: producer u32; backend_len u64; backend[backend_len]]
//!   [format 7: resources_len u64; resources[resources_len]]
//!   nregion u64
//!   per region: base u64, size u64, perms u32, _pad u32, bytes[size]
//! ```
//!
//! Version 2 (ABI 1.5) changed the extended x86 state, where the engine now
//! keeps the x87 registers in their exact 80-bit encoding, and the RISC-V
//! CPU state, which gained the privilege level, the CSRs, and the vector
//! state. Version 1, which ABI 1.4 and earlier wrote, is still restored: each
//! x87 register is widened exactly (see [`decode_v1_emulator_state`]), and a
//! RISC-V hart restores with the reset privilege, CSRs, and vector state
//! (see [`decode_v1_riscv_state`]).
//! Format 3 is used only by AArch32 user engines (ABI 1.7); existing engines
//! use the formats documented below. Its five little-endian u32 words are TPIDRURW,
//! TPIDRURO, exclusive address, exclusive size, and exclusive-present (0/1).

//! Legacy format 4 is read for AArch64 engines. It records mandatory keys,
//! algorithm/profile, feature configuration, full modeled PSTATE, and all
//! system-register banks. Legacy AArch64 formats 1/2 restore only when their
//! SCTLR has no enabled authentication keys; they contain no key material.
//! Format 5 is used by system-mode AArch32 engines. After the emulator image,
//! it carries a u32 producer kind, u64 length, and the full backend context.
//! Formats 1/2 remain readable with their original projection-only semantics.
//! Format 6 uses the same backend framing for system/user RISC-V contexts,
//! retaining the hart profile, reservations, counters and ordered events.
//! Format 7 carries the full software-x86 backend context, followed by a u64
//! resource-section length and complete immutable media (zero means none).
//! Format 8 carries the software AArch64 core/adapter context, including pending
//! faults, memory observations, counters and physical reservation rights.
//! Format 9 carries represented Cortex-M core/controllers, sleep/events, counters
//! and local reservation state; legacy formats 1/2 remain projection-only.
//! Format 10 carries Hexagon represented packet/core state, pending input,
//! deferred RAM/output, forwarding values, counters and local reservation state.
//! Format 11 retains the explicitly configured ARM32 profile. User engines
//! carry the profile's Jazelle or XScale registers ahead of the format 3
//! block. System engines retain them in the format 5 backend block.

use std::sync::Arc;

use rax_engine::vm::memory::vm::GuestAddress;
use rax_engine::vm::snapshot::{EmulatorState, FpuSnapshot, LazyFlagsSnapshot};
use rax_engine::vm::vcpu::{CpuState, RiscVRegisters};
use rax_model_riscv::Xlen;

use crate::arch::{self, RaxArch};
use crate::engine::{Engine, engine_mut};
use crate::guard;
use crate::status::RaxStatus;
use crate::user::{RaxExceptionInfo, RegionTranslation};

const CTX_MAGIC: u32 = 0x5241_5843; // "RAXC"
/// Written by this library.
const CTX_VERSION: u32 = 2;
/// AArch32 user-mode contexts append TLS and exclusive-monitor state after
/// the emulator image. Existing architectures continue to write version 2.
const CTX_VERSION_ARM_USER: u32 = 3;
/// AArch64 keys, algorithm/profile, full PSTATE, and system-register banks.
const CTX_VERSION_AARCH64: u32 = 4;
const CTX_VERSION_AARCH32: u32 = 5;
const CTX_VERSION_RISCV: u32 = 6;
const CTX_VERSION_X86: u32 = 7;
/// Complete represented software-AArch64 backend and memory context.
const CTX_VERSION_AARCH64_PRIVATE: u32 = 8;
const CTX_VERSION_CORTEX_M: u32 = 9;
const CTX_VERSION_HEXAGON: u32 = 10;
const CTX_VERSION_ARM_PROFILE: u32 = 11;
const MAX_BACKEND_CONTEXT: usize = 16 * 1024 * 1024;

#[cfg(feature = "guest-arm")]
mod aarch64;
mod arm32;

#[cfg(feature = "guest-arm")]
use aarch64::decode_state as decode_aarch64_state;

/// No AArch64 engine exists to restore into without `guest-arm`.
#[cfg(not(feature = "guest-arm"))]
fn decode_aarch64_state(_bytes: &[u8], _version: u32) -> Option<CpuState> {
    None
}

/// ABI 1.4 and earlier: binary64 x87 registers in the extended state.
const CTX_VERSION_V1: u32 = 1;
const FLAG_HAS_EMU: u32 = 1 << 0;

struct Writer {
    buf: Vec<u8>,
}
impl Writer {
    fn new() -> Self {
        Writer { buf: Vec::new() }
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn bytes(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if n > self.buf.len() - self.pos {
            return None;
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Some(s)
    }
    fn at_end(&self) -> bool {
        self.pos == self.buf.len()
    }
    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }
    fn bool(&mut self) -> Option<bool> {
        match self.u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
    fn u16(&mut self) -> Option<u16> {
        let b = self.take(2)?;
        Some(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Option<u32> {
        let b = self.take(4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn i32(&mut self) -> Option<i32> {
        self.u32().map(|v| v as i32)
    }
    fn u64(&mut self) -> Option<u64> {
        let b = self.take(8)?;
        let mut t = [0u8; 8];
        t.copy_from_slice(b);
        Some(u64::from_le_bytes(t))
    }
}

/// `CpuState::RiscV`'s bincode variant index (declaration order).
const CPU_STATE_RISCV_VARIANT: u32 = 5;

/// Decodes the RISC-V `CpuState` of a version-1 context: the variant index,
/// then the registers of ABI 1.4 and earlier (`x`, `pc`, `f`, `fcsr`, and an
/// optional `tohost` address) in bincode 1's default fixed-width
/// little-endian encoding (`Option` as a one-byte tag). The privilege level,
/// CSRs, and vector state were not recorded: the restored hart has their
/// reset values. The input must be consumed exactly.
fn decode_v1_riscv_state(bytes: &[u8]) -> Option<CpuState> {
    let mut r = Reader::new(bytes);
    if r.u32()? != CPU_STATE_RISCV_VARIANT {
        return None;
    }
    let mut regs = RiscVRegisters::default();
    for x in &mut regs.x {
        *x = r.u64()?;
    }
    regs.pc = r.u64()?;
    for f in &mut regs.f {
        *f = r.u64()?;
    }
    regs.fcsr = r.u32()?;
    regs.tohost_addr = match r.u8()? {
        0 => None,
        1 => Some(r.u64()?),
        _ => return None,
    };
    r.at_end().then(|| CpuState::riscv(regs))
}

/// Decodes the extended x86 state of a version-1 context: the
/// `EmulatorState` of ABI 1.4 and earlier in bincode 1's default fixed-width
/// little-endian encoding (fields in declaration order, `bool` as one byte),
/// whose only difference from the current layout is the x87 registers,
/// stored as binary64 values. Each is widened to its exact binary80 encoding.
/// The input must be consumed exactly.
fn decode_v1_emulator_state(bytes: &[u8]) -> Option<EmulatorState> {
    let mut r = Reader::new(bytes);
    let control_word = r.u16()?;
    let status_word = r.u16()?;
    let tag_word = r.u16()?;
    let data_ptr = r.u64()?;
    let instr_ptr = r.u64()?;
    let last_opcode = r.u16()?;
    let mut st = [[0u8; 10]; 8];
    for reg in &mut st {
        *reg = crate::x87::from_f64_bits(r.u64()?);
    }
    let top = r.u8()?;
    let lazy_flags = LazyFlagsSnapshot {
        op: r.u8()?,
        result: r.u64()?,
        src: r.u64()?,
        dst: r.u64()?,
        size: r.u8()?,
    };
    let state = EmulatorState {
        fpu: FpuSnapshot {
            control_word,
            status_word,
            tag_word,
            data_ptr,
            instr_ptr,
            last_opcode,
            st,
            top,
        },
        lazy_flags,
        kernel_gs_base: r.u64()?,
        tsc_adjust: r.u64()?,
        tsc_aux: r.u32()?,
        misc_enable: r.u64()?,
        pat: r.u64()?,
        umwait_control: r.u64()?,
        pkru: r.u32()?,
        mxcsr: r.u32()?,
        halted: r.bool()?,
        interrupt_inhibit: r.bool()?,
    };
    r.at_end().then_some(state)
}

impl Engine {
    /// Serializes the full engine context into a byte vector.
    fn serialize_context(&self) -> Result<Vec<u8>, RaxStatus> {
        if self.arch == RaxArch::Riscv64
            && !matches!(self.vcpu.riscv_configuration(), Some(config)
                if config.xlen == Xlen::Rv64)
        {
            return Err(RaxStatus::Format);
        }
        let arm_user = self.vcpu.arm_user_state();
        let backend_context = if (self.arch == RaxArch::Arm && arm_user.is_none())
            || matches!(
                self.arch,
                RaxArch::Riscv64
                    | RaxArch::X86
                    | RaxArch::Arm64
                    | RaxArch::CortexM
                    | RaxArch::Hexagon
            ) {
            Some(
                self.vcpu
                    .capture_backend_context()
                    .map_err(|e| crate::status::status_from_engine_error(&e))?
                    .ok_or(RaxStatus::Format)?,
            )
        } else {
            None
        };
        let mut w = Writer::new();
        w.u32(CTX_MAGIC);
        w.u32(if self.arch == RaxArch::X86 {
            CTX_VERSION_X86
        } else if self.arch == RaxArch::Riscv64 {
            CTX_VERSION_RISCV
        } else if self.arch == RaxArch::Arm64 {
            CTX_VERSION_AARCH64_PRIVATE
        } else if self.arch == RaxArch::CortexM {
            CTX_VERSION_CORTEX_M
        } else if self.arch == RaxArch::Hexagon {
            CTX_VERSION_HEXAGON
        } else if self.arch == RaxArch::Arm && self.arm32_profile.is_some() {
            CTX_VERSION_ARM_PROFILE
        } else if backend_context.is_some() {
            CTX_VERSION_AARCH32
        } else if arm_user.is_some() {
            CTX_VERSION_ARM_USER
        } else {
            CTX_VERSION
        });
        w.i32(self.arch as i32);
        w.u32(self.mode);

        let cpu = self
            .vcpu
            .get_state()
            .map_err(|e| crate::status::status_from_engine_error(&e))?;
        if let CpuState::Aarch64(state) = &cpu {
            if state.sregs.execution.is_none() {
                return Err(RaxStatus::Format);
            }
        }
        let cpu_bytes = rax_engine::codec::serialize(&cpu).map_err(|_| RaxStatus::Format)?;
        let emu = self.vcpu.get_emulator_state();
        let mut flags = 0u32;
        if emu.is_some() {
            flags |= FLAG_HAS_EMU;
        }
        w.u32(flags);
        w.u64(cpu_bytes.len() as u64);
        w.bytes(&cpu_bytes);
        if let Some(es) = &emu {
            let eb = rax_engine::codec::serialize(es).map_err(|_| RaxStatus::Format)?;
            w.u64(eb.len() as u64);
            w.bytes(&eb);
        } else {
            w.u64(0);
        }

        if self.arch == RaxArch::Arm
            && let Some(profile) = self.arm32_profile
        {
            arm32::write(
                &mut w,
                profile,
                self.arm32_board,
                &self.vcpu,
                arm_user.is_some(),
            )?;
        }
        if let Some(state) = arm_user {
            let bytes = state.encode();
            w.u64(bytes.len() as u64);
            w.bytes(&bytes);
        }
        if let Some(context) = backend_context {
            let expected_kind = if self.arch == RaxArch::Riscv64 {
                rax_engine::vm::snapshot::RISCV_CONTEXT
            } else if self.arch == RaxArch::X86 {
                rax_engine::vm::snapshot::X86_64_CONTEXT
            } else if self.arch == RaxArch::Arm64 {
                rax_engine::vm::snapshot::AARCH64_CONTEXT
            } else if self.arch == RaxArch::CortexM {
                rax_engine::vm::snapshot::CORTEX_M_CONTEXT
            } else if self.arch == RaxArch::Hexagon {
                rax_engine::vm::snapshot::HEXAGON_CONTEXT
            } else {
                rax_engine::vm::snapshot::AARCH32_CONTEXT
            };
            if context.kind != expected_kind
                || context.data.is_empty()
                || context.data.len() > MAX_BACKEND_CONTEXT
            {
                return Err(RaxStatus::Format);
            }
            w.u32(context.kind);
            w.u64(context.data.len() as u64);
            w.bytes(&context.data);
        }

        if self.arch == RaxArch::X86 {
            let resources = self
                .vcpu
                .capture_checkpoint_resources()
                .map_err(|e| crate::status::status_from_engine_error(&e))?;
            let raw = if resources.is_empty() {
                Vec::new()
            } else {
                rax_engine::vm::snapshot::ResourcesSnapshot::capture(resources)
                    .and_then(|snapshot| snapshot.encode())
                    .map_err(|e| crate::status::status_from_engine_error(&e))?
            };
            w.u64(raw.len() as u64);
            w.bytes(&raw);
        }

        w.u64(self.regions.len() as u64);
        for r in &self.regions {
            w.u64(r.base);
            w.u64(r.size);
            w.u32(r.perms);
            w.u32(0);
            let mut bytes = vec![0u8; r.size as usize];
            // Read region contents from the backing store.
            use rax_engine::vm::memory::vm::Bytes;
            if self
                .mem
                .read_slice(&mut bytes, GuestAddress(r.base))
                .is_err()
            {
                return Err(RaxStatus::Map);
            }
            w.bytes(&bytes);
        }
        Ok(w.buf)
    }

    /// Restores engine context from a byte slice produced by
    /// [`serialize_context`].
    fn deserialize_context(&mut self, data: &[u8]) -> RaxStatus {
        let mut r = Reader::new(data);
        let magic = match r.u32() {
            Some(v) => v,
            None => return self.fail(RaxStatus::Format, "context too short"),
        };
        if magic != CTX_MAGIC {
            return self.fail(RaxStatus::Format, "bad context magic");
        }
        let version = r.u32().unwrap_or(0);
        if !matches!(
            version,
            CTX_VERSION
                | CTX_VERSION_V1
                | CTX_VERSION_ARM_USER
                | CTX_VERSION_AARCH64
                | CTX_VERSION_AARCH32
                | CTX_VERSION_RISCV
                | CTX_VERSION_X86
                | CTX_VERSION_AARCH64_PRIVATE
                | CTX_VERSION_CORTEX_M
                | CTX_VERSION_HEXAGON
                | CTX_VERSION_ARM_PROFILE
        ) {
            return self.fail(RaxStatus::Format, "unsupported context version");
        }
        let has_backend = matches!(
            version,
            CTX_VERSION_AARCH32
                | CTX_VERSION_RISCV
                | CTX_VERSION_X86
                | CTX_VERSION_AARCH64_PRIVATE
                | CTX_VERSION_CORTEX_M
                | CTX_VERSION_HEXAGON
        );
        let backend_arch = if version == CTX_VERSION_RISCV {
            "RISC-V"
        } else if version == CTX_VERSION_X86 {
            "x86"
        } else if version == CTX_VERSION_AARCH64_PRIVATE {
            "AArch64"
        } else if version == CTX_VERSION_CORTEX_M {
            "Cortex-M"
        } else if version == CTX_VERSION_HEXAGON {
            "Hexagon"
        } else {
            "AArch32"
        };
        let arch = r.i32().unwrap_or(-1);
        let mode = r.u32().unwrap_or(0);
        if RaxArch::from_i32(arch) != Some(self.arch) {
            return self.fail(RaxStatus::Arch, "context architecture mismatch");
        }
        if arch::normalize_mode(self.arch, mode) != Some(mode) {
            return self.fail(
                RaxStatus::Format,
                "context mode is invalid for its architecture",
            );
        }
        let is_arm_user = self.arch == RaxArch::Arm && arch::is_user(mode);
        let profiled = version == CTX_VERSION_ARM_PROFILE;
        if profiled && self.arch != RaxArch::Arm {
            return self.fail(RaxStatus::Format, "format 11 requires AArch32");
        }
        if !profiled && (version == CTX_VERSION_ARM_USER) != is_arm_user {
            return self.fail(
                RaxStatus::Format,
                "AArch32 user contexts require format 3 or 11",
            );
        }
        let has_backend = has_backend || (profiled && !is_arm_user);
        if version == CTX_VERSION_AARCH64 && self.arch != RaxArch::Arm64 {
            return self.fail(RaxStatus::Format, "format 4 requires AArch64");
        }
        if version == CTX_VERSION_AARCH64_PRIVATE && self.arch != RaxArch::Arm64 {
            return self.fail(RaxStatus::Format, "format 8 requires AArch64");
        }
        if version == CTX_VERSION_HEXAGON && self.arch != RaxArch::Hexagon {
            return self.fail(RaxStatus::Format, "format 10 requires Hexagon");
        }
        if version == CTX_VERSION_CORTEX_M && self.arch != RaxArch::CortexM {
            return self.fail(RaxStatus::Format, "format 9 requires Cortex-M");
        }
        if version == CTX_VERSION_AARCH32 && (self.arch != RaxArch::Arm || is_arm_user) {
            return self.fail(RaxStatus::Format, "format 5 requires system-mode AArch32");
        }
        if version == CTX_VERSION_RISCV && self.arch != RaxArch::Riscv64 {
            return self.fail(RaxStatus::Format, "format 6 requires RISC-V");
        }
        if version == CTX_VERSION_X86 && self.arch != RaxArch::X86 {
            return self.fail(RaxStatus::Format, "format 7 requires x86");
        }
        let flags = match r.u32() {
            Some(v) => v,
            None => return self.fail(RaxStatus::Format, "truncated context"),
        };
        if is_arm_user && flags != 0 {
            return self.fail(RaxStatus::Format, "invalid AArch32 user context flags");
        }
        let valid_backend_flags = match version {
            CTX_VERSION_X86 => flags == FLAG_HAS_EMU,
            CTX_VERSION_AARCH32 | CTX_VERSION_ARM_PROFILE => flags & !FLAG_HAS_EMU == 0,
            _ => flags == 0,
        };
        if has_backend && !valid_backend_flags {
            return self.fail(
                RaxStatus::Format,
                &format!("invalid {backend_arch} backend context flags"),
            );
        }
        let cpu_len = match r.u64() {
            Some(v) => v as usize,
            None => return self.fail(RaxStatus::Format, "truncated context"),
        };
        let cpu_bytes = match r.take(cpu_len) {
            Some(b) => b,
            None => return self.fail(RaxStatus::Format, "truncated cpu state"),
        };
        let decoded = if self.arch == RaxArch::Arm64 {
            decode_aarch64_state(cpu_bytes, version)
        } else if has_backend || profiled {
            rax_engine::codec::deserialize_strict(cpu_bytes).ok()
        } else if version == CTX_VERSION_V1 && self.arch == RaxArch::Riscv64 {
            decode_v1_riscv_state(cpu_bytes)
        } else {
            rax_engine::codec::deserialize(cpu_bytes).ok()
        };
        let cpu: CpuState = match decoded {
            Some(c) => c,
            None => return self.fail(RaxStatus::Format, "bad cpu state encoding"),
        };
        let emu_len = match r.u64() {
            Some(v) => v as usize,
            None => return self.fail(RaxStatus::Format, "truncated context"),
        };
        let has_emulator = flags & FLAG_HAS_EMU != 0;
        let unexpected_emulator_section = match version {
            CTX_VERSION_AARCH32 | CTX_VERSION_ARM_PROFILE => has_emulator != (emu_len != 0),
            CTX_VERSION_X86 => false,
            _ => (is_arm_user || has_backend) && emu_len != 0,
        };
        if unexpected_emulator_section {
            return self.fail(
                RaxStatus::Format,
                &format!("unexpected {backend_arch} generic emulator state"),
            );
        }
        let emu: Option<EmulatorState> = if has_emulator {
            let eb = match r.take(emu_len) {
                Some(b) => b,
                None => return self.fail(RaxStatus::Format, "truncated emulator state"),
            };
            let decoded = if version == CTX_VERSION_V1 {
                decode_v1_emulator_state(eb)
            } else if version == CTX_VERSION_X86 {
                rax_engine::codec::deserialize_strict(eb).ok()
            } else if version == CTX_VERSION_AARCH32 || profiled {
                // System AArch32 uses this projection only for WFI. Every
                // other field belongs to the generic x86 emulator payload.
                let waiting = EmulatorState {
                    halted: true,
                    ..Default::default()
                };
                rax_engine::codec::serialize(&waiting)
                    .is_ok_and(|expected| expected == eb)
                    .then_some(waiting)
            } else {
                rax_engine::codec::deserialize(eb).ok()
            };
            match decoded {
                Some(e) => Some(e),
                None => return self.fail(RaxStatus::Format, "bad emulator state encoding"),
            }
        } else {
            None
        };

        let arm_config = if profiled {
            let Some(saved) = arm32::read(&mut r, is_arm_user, mode, &cpu) else {
                return self.fail(
                    RaxStatus::Format,
                    "invalid AArch32 profile or coprocessor state",
                );
            };
            Some(saved)
        } else {
            if let CpuState::Aarch32(state) = &cpu
                && state.regs.cpsr & (1 << 24) != 0
            {
                return self.fail(
                    RaxStatus::Format,
                    "legacy Jazelle state requires a fresh boot",
                );
            }
            None
        };
        let arm_user = if is_arm_user {
            let len = match r.u64() {
                Some(20) => 20,
                _ => return self.fail(RaxStatus::Format, "invalid AArch32 user state size"),
            };
            let state = r.take(len).and_then(crate::arm_user::ArmUserState::decode);
            match state {
                Some(state) => Some(state),
                None => return self.fail(RaxStatus::Format, "invalid AArch32 user state"),
            }
        } else {
            None
        };
        let backend_context = if has_backend {
            let kind = r.u32().unwrap_or(0);
            let length = r.u64().and_then(|length| usize::try_from(length).ok());
            let expected_kind = if version == CTX_VERSION_RISCV {
                rax_engine::vm::snapshot::RISCV_CONTEXT
            } else if version == CTX_VERSION_X86 {
                rax_engine::vm::snapshot::X86_64_CONTEXT
            } else if version == CTX_VERSION_AARCH64_PRIVATE {
                rax_engine::vm::snapshot::AARCH64_CONTEXT
            } else if version == CTX_VERSION_CORTEX_M {
                rax_engine::vm::snapshot::CORTEX_M_CONTEXT
            } else if version == CTX_VERSION_HEXAGON {
                rax_engine::vm::snapshot::HEXAGON_CONTEXT
            } else {
                rax_engine::vm::snapshot::AARCH32_CONTEXT
            };
            if kind != expected_kind || !matches!(length, Some(1..=MAX_BACKEND_CONTEXT)) {
                return self.fail(
                    RaxStatus::Format,
                    &format!("invalid {backend_arch} backend context kind or length"),
                );
            }
            let bytes = match r.take(length.unwrap()) {
                Some(bytes) => bytes,
                None => {
                    return self.fail(
                        RaxStatus::Format,
                        &format!("truncated {backend_arch} backend context"),
                    );
                }
            };
            Some(rax_engine::vm::snapshot::BackendContext {
                kind,
                data: bytes.to_vec(),
            })
        } else {
            None
        };

        let resources = if version == CTX_VERSION_X86 {
            if !matches!(&cpu, CpuState::X86_64(_)) {
                return self.fail(RaxStatus::Format, "format 7 requires x86 CPU state");
            }
            let length = match r.u64().and_then(|length| usize::try_from(length).ok()) {
                Some(length) => length,
                None => return self.fail(RaxStatus::Format, "truncated resource length"),
            };
            let raw = match r.take(length) {
                Some(raw) => raw,
                None => return self.fail(RaxStatus::Format, "truncated resources"),
            };
            if raw.is_empty() {
                Arc::new(rax_engine::vm::snapshot::PreparedResources::default())
            } else {
                match rax_engine::vm::snapshot::ResourcesSnapshot::decode(raw)
                    .and_then(|snapshot| snapshot.prepare())
                {
                    Ok(prepared) => prepared,
                    Err(error) => {
                        return self.fail(
                            RaxStatus::Format,
                            &format!("invalid x86 resources: {error}"),
                        );
                    }
                }
            }
        } else {
            Arc::new(rax_engine::vm::snapshot::PreparedResources::default())
        };

        let nregion = match r.u64().and_then(|value| usize::try_from(value).ok()) {
            Some(value) if value > 0 && value <= (r.buf.len() - r.pos) / 24 => value,
            Some(_) => return self.fail(RaxStatus::Format, "region count exceeds context bytes"),
            None => return self.fail(RaxStatus::Format, "truncated region count"),
        };
        let mut specs: Vec<(u64, u64, u32, Vec<u8>)> = Vec::new();
        if specs.try_reserve_exact(nregion).is_err() {
            return self.fail(RaxStatus::NoMem, "failed to allocate region table");
        }
        for _ in 0..nregion {
            let base = match r.u64() {
                Some(v) => v,
                None => return self.fail(RaxStatus::Format, "truncated region"),
            };
            let size = match r.u64() {
                Some(v) => v,
                None => return self.fail(RaxStatus::Format, "truncated region"),
            };
            let perms = r.u32().unwrap_or(0);
            let pad = r.u32();
            if version == CTX_VERSION_X86
                && (pad != Some(0) || perms & !crate::mem::RAX_PROT_ALL != 0)
            {
                return self.fail(RaxStatus::Format, "invalid x86 region metadata");
            }
            let bytes = match r.take(size as usize) {
                Some(b) => b.to_vec(),
                None => return self.fail(RaxStatus::Format, "truncated region data"),
            };
            specs.push((base, size, perms, bytes));
        }
        if !r.at_end() {
            return self.fail(RaxStatus::Format, "trailing context data");
        }
        if specs.is_empty() {
            return self.fail(RaxStatus::Format, "context has no memory regions");
        }

        // Rebuild memory: fresh backings for every region, then write bytes.
        let mut regions = Vec::with_capacity(specs.len());
        for (base, size, perms, _) in &specs {
            let backing = match crate::mem::alloc_backing(*base, *size) {
                Ok(b) => b,
                Err(_) => return self.fail(RaxStatus::NoMem, "failed to allocate region"),
            };
            regions.push(crate::mem::Region {
                base: *base,
                size: *size,
                perms: *perms,
                backing,
            });
        }
        regions.sort_by_key(|r| r.base);
        let arcs: Vec<_> = regions.iter().map(|r| r.backing.clone()).collect();
        let new_mem = match rax_engine::vm::memory::vm::GuestMemoryMmap::from_arc_regions(arcs) {
            Ok(m) => std::sync::Arc::new(m),
            Err(_) => return self.fail(RaxStatus::Map, "failed to assemble memory map"),
        };
        {
            use rax_engine::vm::memory::vm::Bytes;
            for (base, _size, _perms, bytes) in &specs {
                if new_mem.write_slice(bytes, GuestAddress(*base)).is_err() {
                    return self.fail(RaxStatus::Map, "failed to restore region contents");
                }
            }
        }

        // Reconstruct the vCPU over the restored memory and load CPU state. A
        // user-mode context restores its address space with its regions.
        let translation = arch::is_user(mode).then(|| {
            Arc::new(RegionTranslation::new(
                regions.iter().map(|r| (r.base, r.size, r.perms)).collect(),
                new_mem.clone(),
            ))
        });
        let mut vcpu = match crate::arch::build_vcpu(
            self.arch,
            mode,
            new_mem.clone(),
            self.riscv_config,
            translation.as_ref(),
        ) {
            Ok(v) => v,
            Err(err) => return self.fail_engine(&err),
        };
        if let Some(saved) = &arm_config
            && let Err(error) = vcpu.set_aarch32_core_profile(saved.profile)
        {
            return self.fail(
                RaxStatus::Format,
                &format!("invalid ARM32 profile: {error}"),
            );
        }
        if let Some(context) = &backend_context {
            let legacy = emu.clone().unwrap_or_default();
            if let Err(err) = vcpu.validate_checkpoint_context(&cpu, &legacy, Some(context)) {
                return self.fail(
                    RaxStatus::Format,
                    &format!("invalid {backend_arch} backend context: {err}"),
                );
            }
            if let Err(err) = vcpu.restore_backend_context(&cpu, &legacy, context, &resources) {
                return self.fail(
                    RaxStatus::Format,
                    &format!("invalid {backend_arch} backend context: {err}"),
                );
            }
        } else {
            if let Err(err) = vcpu.set_state(&cpu) {
                return self.fail_engine(&err);
            }
            if let Some(es) = &emu {
                if let Err(err) = vcpu.set_emulator_state(es) {
                    return self.fail_engine(&err);
                }
            }
        }
        if let Some(state) = arm_user {
            vcpu.set_arm_user_state(state);
            if let Some((jazelle, xscale)) = arm_config.as_ref().and_then(|saved| saved.ext)
                && let Err(error) = vcpu.set_aarch32_prev6_ext(jazelle, xscale)
            {
                return self.fail(
                    RaxStatus::Format,
                    &format!("invalid ARM32 registers: {error}"),
                );
            }
        }

        if version == CTX_VERSION_RISCV {
            let configuration = vcpu.riscv_configuration();
            if !matches!(configuration, Some(config)
                if config.xlen == Xlen::Rv64)
            {
                return self.fail(
                    RaxStatus::Format,
                    "RISC-V context profile differs from Riscv64 architecture",
                );
            }
            self.riscv_config = configuration;
        }
        if self.arch == RaxArch::Arm {
            self.arm32_profile = arm_config.as_ref().map(|saved| saved.profile);
            self.arm32_board = arm_config
                .map_or(crate::arm32_profile::RAX_ARM32_BOARD_NONE, |saved| {
                    saved.board
                });
        }
        self.mode = mode;
        self.vcpu = vcpu;
        self.mem = new_mem;
        self.regions = regions;
        self.translation = translation;
        self.last_exit = crate::run::ExitInfo::none();
        self.last_fault = crate::fault::RaxFaultInfo::default();
        self.last_exception = RaxExceptionInfo::default();
        self.last_syscall = crate::user::RaxSyscallInfo::default();
        self.icount_base = 0;
        self.icount_origin = self.vcpu.instruction_count();
        self.refresh_kick();
        self.clear_stop();
        RaxStatus::Ok
    }
}

// ===========================================================================
// FFI
// ===========================================================================

/// Saves a complete engine context (CPU + extended state + all memory) to a
/// caller buffer. Two-call pattern: pass `buf == NULL` (or too-small `cap`) to
/// learn the required size via `*out_len`, then call again with a buffer of at
/// least that size.
///
/// Returns `RAX_OK` when the context was written (or when only the size was
/// queried with `buf == NULL`), or `RAX_ERR_BOUNDS` if `buf` is non-NULL but
/// `cap` is too small.
#[unsafe(no_mangle)]
pub extern "C" fn rax_context_save(
    engine: *const Engine,
    buf: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> RaxStatus {
    guard(|| {
        let e = match unsafe { crate::engine::engine_ref(engine) } {
            Some(e) => e,
            None => return RaxStatus::Handle,
        };
        let blob = match e.serialize_context() {
            Ok(b) => b,
            Err(s) => return s,
        };
        if !out_len.is_null() {
            unsafe {
                *out_len = blob.len();
            }
        }
        if buf.is_null() {
            return RaxStatus::Ok;
        }
        if cap < blob.len() {
            return RaxStatus::Bounds;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(blob.as_ptr(), buf, blob.len());
        }
        RaxStatus::Ok
    })
}

/// Restores an engine context previously produced by [`rax_context_save`].
#[unsafe(no_mangle)]
pub extern "C" fn rax_context_restore(
    engine: *mut Engine,
    data: *const u8,
    len: usize,
) -> RaxStatus {
    guard(|| {
        let e = match unsafe { engine_mut(engine) } {
            Some(e) => e,
            None => return RaxStatus::Handle,
        };
        if e.is_running() {
            return e.fail(RaxStatus::State, "cannot restore while running");
        }
        e.clear_err();
        if data.is_null() || len == 0 {
            return e.fail(RaxStatus::Arg, "null or empty context");
        }
        let slice = unsafe { std::slice::from_raw_parts(data, len) };
        e.deserialize_context(slice)
    })
}
