//! ARMv6 JIT dispatch. Instructions requiring the architectural executor
//! keep a byte-verified decoded entry, including privileged instructions.

use std::collections::HashMap;
use std::sync::Arc;

use crate::isa::arm::Decoder;
use crate::isa::arm::decoder::DecodedInsn;
use crate::isa::arm::mmu_v6::V6Access;
use crate::smir::lower::Aarch64GuestRegs;
use crate::smir::lower::cross::aarch32_guest_to_x86_64_host::slice::Aarch32NativeSlice;
use crate::smir::lower::runtime::A64LoadRet;
use vm_memory::{Bytes, GuestAddress};

use super::{Armv6Vcpu, S3C_RAM_BASE, S3C_RAM_SIZE, S3cBridge, native};

const CAPACITY: usize = 4096;
const HOT_THRESHOLD: u8 = 16;
const NZCV: u32 = 0xf000_0000;

enum NativeEntry {
    Cold(u8),
    Rejected(Box<[u8]>),
    Compiled(native::Region),
}

struct DecodedEntry {
    raw: u32,
    len: usize,
    insn: Option<Arc<DecodedInsn>>,
}

pub(super) struct Jit {
    pub(super) enabled: bool,
    decoded: HashMap<(u32, bool), DecodedEntry>,
    native: HashMap<(u32, bool), NativeEntry>,
    pub(super) native_retired: u64,
    pub(super) helper_retired: u64,
}

impl Jit {
    pub(super) fn new() -> Self {
        Self {
            enabled: std::env::var_os("RAX_NO_JIT").is_none(),
            decoded: HashMap::new(),
            native: HashMap::new(),
            native_retired: 0,
            helper_retired: 0,
        }
    }

    pub(super) fn clear(&mut self) {
        self.decoded.clear();
        self.native.clear();
    }

    pub(super) fn decode(
        &mut self,
        decoder: &mut Decoder,
        pc: u32,
        thumb: bool,
        raw: u32,
        bytes: &[u8],
    ) -> Option<Arc<DecodedInsn>> {
        let key = (pc, thumb);
        if let Some(entry) = self.decoded.get(&key) {
            if entry.raw == raw && entry.len == bytes.len() {
                return entry.insn.clone();
            }
        } else if self.decoded.len() >= CAPACITY {
            self.decoded.clear();
        }
        let insn = decoder.decode(bytes).ok().map(Arc::new);
        self.decoded.insert(
            key,
            DecodedEntry {
                raw,
                len: bytes.len(),
                insn: insn.clone(),
            },
        );
        insn
    }
}

impl Drop for Jit {
    fn drop(&mut self) {
        if self.native_retired != 0 || self.helper_retired != 0 {
            tracing::debug!(
                native_retired = self.native_retired,
                helper_retired = self.helper_retired,
                "ARMv6 JIT retirement"
            );
        }
    }
}

impl S3cBridge {
    /// Probe ordinary RAM without publishing a fault or reading a device.
    /// The architectural access is performed by the dispatcher on rejection.
    fn jit_ram(&self, va: u32, len: usize, access: V6Access) -> Option<GuestAddress> {
        let mut inner = self.inner.borrow_mut();
        let saved = inner.last_fault;
        let pa = Self::translate(&self.mem, &mut inner, va, access);
        inner.last_fault = saved;
        let pa = pa.ok()?;
        if pa < S3C_RAM_BASE || pa.checked_add(len as u32)? > S3C_RAM_BASE + S3C_RAM_SIZE {
            return None;
        }
        Some(GuestAddress(u64::from(pa)))
    }

    fn jit_fetch(&self, pc: u32, bytes: &mut [u8]) -> bool {
        self.jit_ram(pc, bytes.len(), V6Access::Read)
            .is_some_and(|pa| self.mem.read_slice(bytes, pa).is_ok())
    }
}

extern "C" fn load(ctx: *mut S3cBridge, addr: u64, size: u32, signed: u32) -> A64LoadRet {
    // SAFETY: try_native passes a live bridge, borrowed for the synchronous
    // slice. This callback only uses interior mutability and checked RAM.
    let bridge = unsafe { &*ctx };
    let read = || {
        let va = u32::try_from(addr).ok()?;
        if !matches!(size, 1 | 2 | 4) || va & (size - 1) != 0 {
            return None;
        }
        let pa = bridge.jit_ram(va, size as usize, V6Access::Read)?;
        let mut bytes = [0; 4];
        bridge
            .mem
            .read_slice(&mut bytes[..size as usize], pa)
            .ok()?;
        let word = u32::from_le_bytes(bytes);
        let value = match (size, signed != 0) {
            (1, true) => word as i8 as i64 as u64,
            (2, true) => word as i16 as i64 as u64,
            _ => u64::from(word),
        };
        Some(value)
    };
    match read() {
        Some(value) => A64LoadRet { value, ok: 1 },
        None => A64LoadRet { value: 0, ok: 0 },
    }
}

extern "C" fn store(ctx: *mut S3cBridge, addr: u64, value: u64, size: u32) -> u64 {
    // SAFETY: Same scoped bridge and ABI as the load helper.
    let bridge = unsafe { &*ctx };
    let Ok(va) = u32::try_from(addr) else {
        return 0;
    };
    if !matches!(size, 1 | 2 | 4) || va & (size - 1) != 0 {
        return 0;
    }
    let Some(pa) = bridge.jit_ram(va, size as usize, V6Access::Write) else {
        return 0;
    };
    u64::from(
        crate::vm::memory::reservations::write(
            &bridge.mem,
            pa.0,
            &value.to_le_bytes()[..size as usize],
        )
        .is_ok(),
    )
}

impl Armv6Vcpu {
    /// Run a byte-verified region on the coordinator-owned CPU. A failed
    /// guard leaves the first unretired instruction for the ordinary step.
    pub(super) fn try_native(&mut self, budget: u64) -> u64 {
        if !self.jit.enabled
            || self.cpu.is_halted
            || super::ExceptionType::for_illegal_aarch32_state(&self.cpu).is_some()
            || self.cpu.cpsr.e
            || self.cpu.cpsr.in_it_block()
            || !self.trace_pcs.is_empty()
            || self.bridge.inner.borrow().watch_va.is_some()
        {
            return 0;
        }
        let pc = self.cpu.regs[15];
        let thumb = self.cpu.cpsr.t;
        if pc & if thumb { 1 } else { 3 } != 0 {
            return 0;
        }
        let key = (pc, thumb);
        if self.jit.native.len() == CAPACITY && !self.jit.native.contains_key(&key) {
            self.jit.native.clear();
        }
        let entry = self.jit.native.entry(key).or_insert(NativeEntry::Cold(0));
        if let NativeEntry::Cold(visits) = entry {
            *visits = visits.saturating_add(1);
            if *visits < HOT_THRESHOLD {
                return 0;
            }
        }
        self.sync_mmu();
        // Restrict fetch spans to a single 4 KiB translation and RAM window.
        let available = (4096 - (pc as usize & 4095)).min(native::MAX_BYTES);
        let mut bytes = [0; native::MAX_BYTES];
        let entry = self.jit.native.get_mut(&key).unwrap();
        let expected = match &*entry {
            NativeEntry::Cold(_) => None,
            NativeEntry::Rejected(bytes) => Some(bytes.as_ref()),
            NativeEntry::Compiled(region) => Some(region.bytes.as_ref()),
        };
        if let Some(expected) = expected {
            let actual = &mut bytes[..expected.len()];
            if !self.bridge.jit_fetch(pc, actual) {
                return 0;
            }
            if actual != expected {
                *entry = NativeEntry::Cold(0);
                return 0;
            }
        } else {
            let source = &mut bytes[..available];
            if !self.bridge.jit_fetch(pc, source) {
                return 0;
            }
            *entry = match native::compile(pc, thumb, source) {
                Some(region) => NativeEntry::Compiled(region),
                None => NativeEntry::Rejected(source.into()),
            };
        }
        if !matches!(entry, NativeEntry::Compiled(_)) {
            return 0;
        }
        let limit = budget.min(self.bridge.inner.borrow().pwm.cycles_before_expiry());
        if limit == 0 || self.sync_irqs() {
            return 0;
        }
        let Some(NativeEntry::Compiled(region)) = self.jit.native.get(&key) else {
            return 0;
        };
        let mut state = Aarch32NativeSlice {
            regs: Aarch64GuestRegs::default(),
            remaining: limit.min(u64::from(u32::MAX)) as u32,
            last_size: 0,
        };
        for (dst, src) in state.regs.x.iter_mut().zip(self.cpu.regs) {
            *dst = u64::from(src);
        }
        let cpsr = self.cpu.cpsr.to_u32();
        state.regs.nzcv = u64::from(cpsr & NZCV);
        if region.uses_memory {
            state.regs.ctx = (&raw mut self.bridge) as u64;
            state.regs.load_fn = load as *const () as u64;
            state.regs.store_fn = store as *const () as u64;
        }
        let initial = state.remaining;
        // SAFETY: compile builds this entry and ABI together. The stack state
        // and bridge stay live through the synchronous SysV call. Helpers
        // cannot enter devices, hold locks across callbacks, or unwind.
        unsafe { region.code.run_aarch32_slice(region.entry, &mut state) };
        let retired = u64::from(initial - state.remaining);
        if retired == 0 {
            return 0;
        }
        for (dst, src) in self.cpu.regs[..15].iter_mut().zip(state.regs.x) {
            *dst = src as u32;
        }
        self.cpu.regs[15] = state.regs.pc as u32;
        self.cpu.cpsr.n = state.regs.nzcv & (1 << 31) != 0;
        self.cpu.cpsr.z = state.regs.nzcv & (1 << 30) != 0;
        self.cpu.cpsr.c = state.regs.nzcv & (1 << 29) != 0;
        self.cpu.cpsr.v = state.regs.nzcv & (1 << 28) != 0;
        if state.regs.exit_flags & Aarch64GuestRegs::EXIT_AARCH32_T_VALID != 0 {
            self.cpu.cpsr.t = state.regs.exit_flags & Aarch64GuestRegs::EXIT_AARCH32_T != 0;
        }
        self.cpu.instruction_size = state.last_size as u8;
        self.bridge.inner.borrow_mut().pwm.tick(retired);
        self.insn_count = self.insn_count.wrapping_add(retired);
        self.jit.native_retired = self.jit.native_retired.wrapping_add(retired);
        retired
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vm_memory::{GuestRegionMmap, MmapRegion};

    fn test_cpu(words: &[u32]) -> Armv6Vcpu {
        let ram = GuestRegionMmap::new(
            MmapRegion::new(0x10000).unwrap(),
            GuestAddress(u64::from(S3C_RAM_BASE)),
        )
        .unwrap();
        let memory = Arc::new(vm_memory::GuestMemoryMmap::from_regions(vec![ram]).unwrap());
        for (index, word) in words.iter().enumerate() {
            memory
                .write_obj(
                    word.to_le(),
                    GuestAddress(u64::from(S3C_RAM_BASE) + index as u64 * 4),
                )
                .unwrap();
        }
        let mut cpu = Armv6Vcpu::new(0, memory);
        cpu.jit.enabled = true;
        cpu.cpu.regs[15] = S3C_RAM_BASE;
        cpu.jit
            .native
            .insert((S3C_RAM_BASE, false), NativeEntry::Cold(HOT_THRESHOLD));
        cpu
    }

    #[test]
    fn native_loop_matches_executor_and_rejects_modified_code() {
        let words = [
            0xe250_0001, // subs r0, r0, #1
            0x1281_1001, // addne r1, r1, #1
            0x1aff_fffc, // bne start
        ];
        let mut native = test_cpu(&words);
        let mut direct = test_cpu(&words);
        native.cpu.regs[0] = 10;
        direct.cpu.regs[0] = 10;
        direct.jit.enabled = false;
        assert_eq!(native.try_native(30), 30);
        for _ in 0..30 {
            assert!(matches!(direct.step(), super::super::StepOutcome::Progress));
        }
        assert_eq!(native.cpu.regs, direct.cpu.regs);
        assert_eq!(native.cpu.cpsr.to_u32(), direct.cpu.cpsr.to_u32());
        assert_eq!(native.insn_count, direct.insn_count);
        assert_eq!(native.jit.native_retired, 30);
        assert_eq!(native.cpu.regs[1], 9);
        native.cpu.regs[15] = S3C_RAM_BASE;
        native
            .bridge
            .mem
            .write_obj(
                0xe280_0001u32.to_le(),
                GuestAddress(u64::from(S3C_RAM_BASE)),
            )
            .unwrap();
        assert_eq!(native.try_native(30), 0);
    }

    #[test]
    fn native_memory_bail_leaves_first_unretired_instruction() {
        let mut cpu = test_cpu(&[
            0xe280_0001, // add r0, r0, #1
            0xe591_2000, // ldr r2, [r1]
        ]);
        let uart = Arc::new(std::sync::Mutex::new(super::super::S3cUart::new()));
        uart.lock().unwrap().queue_input(&[0x35, 0x6a]);
        crate::vm::vcpu::VCpu::attach_s3c_uart(&mut cpu, uart.clone());
        cpu.cpu.regs[1] = super::super::UART0_BASE + 0x24;
        assert_eq!(cpu.try_native(2), 1);
        assert_eq!(cpu.cpu.regs[15], S3C_RAM_BASE + 4);
        assert_eq!(cpu.cpu.regs[2], 0);
        assert!(matches!(cpu.step(), super::super::StepOutcome::Progress));
        assert_eq!(cpu.insn_count, 2);
        assert_eq!(cpu.cpu.regs[2], 0x35);
        assert_eq!(uart.lock().unwrap().read(0x24), 0x6a);
    }

    #[test]
    fn native_load_writeback_uses_the_original_index() {
        let base = S3C_RAM_BASE + 0x100;
        for (word, address, updated_base) in [
            (0xe7b2_0100, base + 12, base + 12), // ldr r0, [r2, r0, lsl #2]!
            (0xe692_0100, base, base + 12),      // ldr r0, [r2], r0, lsl #2
            (0xe612_0000, base, base - 3),       // ldr r0, [r2], -r0
        ] {
            let mut cpu = test_cpu(&[word]);
            cpu.cpu.regs[0] = 3;
            cpu.cpu.regs[2] = base;
            cpu.bridge
                .mem
                .write_obj(0x42u32.to_le(), GuestAddress(u64::from(address)))
                .unwrap();
            assert_eq!(cpu.try_native(1), 1, "{word:#010x}");
            assert_eq!(cpu.cpu.regs[0], 0x42);
            assert_eq!(cpu.cpu.regs[2], updated_base);
            assert_eq!(cpu.cpu.regs[15], S3C_RAM_BASE + 4);
        }
    }

    #[test]
    fn native_thumb_loop_resumes_at_the_next_halfword() {
        let mut cpu = test_cpu(&[0xd1fd_3801]); // subs r0, #1; bne start
        cpu.cpu.cpsr.t = true;
        cpu.cpu.regs[0] = 4;
        cpu.jit
            .native
            .insert((S3C_RAM_BASE, true), NativeEntry::Cold(HOT_THRESHOLD));
        assert_eq!(cpu.try_native(8), 8);
        assert_eq!(cpu.cpu.regs[0], 0);
        assert_eq!(cpu.cpu.regs[15], S3C_RAM_BASE + 4);
        assert_eq!(cpu.cpu.instruction_size, 2);
    }

    #[test]
    fn native_umull_keeps_both_halves() {
        let mut cpu = test_cpu(&[0xe083_2190]); // umull r2, r3, r0, r1
        cpu.cpu.regs[0] = u32::MAX;
        cpu.cpu.regs[1] = 2;
        assert_eq!(cpu.try_native(1), 1);
        assert_eq!((cpu.cpu.regs[2], cpu.cpu.regs[3]), (0xffff_fffe, 1));
    }

    #[test]
    fn native_stops_before_timer_irq() {
        let mut cpu = test_cpu(&[0xe280_0001, 0xe280_0001, 0xe280_0001]);
        cpu.cpu.cpsr.i = false;
        {
            let mut inner = cpu.bridge.inner.borrow_mut();
            inner.pwm.write(0x3c, 1); // TCNTB4
            inner.pwm.write(0x08, 1 << 21); // copy buffer to timer 4
            inner.pwm.write(0x08, 1 << 20); // start timer 4
            inner.pwm.write(0x44, 1 << 4); // enable timer 4 IRQ
            inner.vic0.write(0x10, 1 << 28); // enable VIC timer 4 line
        }
        assert_eq!(cpu.try_native(3), 1);
        assert_eq!(cpu.cpu.regs[0], 1);
        assert!(matches!(cpu.step(), super::super::StepOutcome::Progress));
        assert_eq!(cpu.insn_count, 1);
        assert_eq!(cpu.cpu.cpsr.mode, super::super::ProcessorMode::Irq as u8);
    }

    #[test]
    fn native_store_is_terminal_and_uses_live_code_on_next_entry() {
        let mut cpu = test_cpu(&[
            0xe581_0004, // str r0, [r1, #4]
            0xe282_2001, // add r2, r2, #1
        ]);
        cpu.cpu.regs[0] = 0xe282_2002; // add r2, r2, #2
        cpu.cpu.regs[1] = S3C_RAM_BASE;
        cpu.jit
            .native
            .insert((S3C_RAM_BASE + 4, false), NativeEntry::Cold(HOT_THRESHOLD));
        cpu.cpu.regs[15] += 4;
        assert_eq!(cpu.try_native(1), 1);
        assert_eq!(cpu.cpu.regs[2], 1);
        cpu.cpu.regs[15] = S3C_RAM_BASE;
        assert_eq!(cpu.try_native(2), 1);
        assert_eq!(cpu.cpu.regs[15], S3C_RAM_BASE + 4);
        assert_eq!(cpu.try_native(1), 0);
        assert!(matches!(cpu.step(), super::super::StepOutcome::Progress));
        assert_eq!(cpu.cpu.regs[2], 3);
    }

    #[test]
    fn helper_entries_are_byte_verified_and_cache_system_instructions() {
        let mut jit = Jit::new();
        let mut decoder = Decoder::new_aarch32();
        let pc = 0x5000_8000;
        let read_cp15 = 0xee10_0f10u32;
        let add = 0xe280_0001u32;
        let mut decode = |raw: u32| {
            jit.decode(&mut decoder, pc, false, raw, &raw.to_le_bytes())
                .unwrap()
        };
        let system = decode(read_cp15);
        assert!(Arc::ptr_eq(&system, &decode(read_cp15)));
        assert_eq!(decode(add).raw, add);
        assert!(!Arc::ptr_eq(&system, &decode(read_cp15)));
    }
}
