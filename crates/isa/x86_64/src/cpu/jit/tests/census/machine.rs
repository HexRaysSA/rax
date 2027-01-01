//! CPU profiles of the census, one per code size.
//!
//! Every optional instruction set is enabled, the CPU runs at CPL 0 and the
//! operand registers point at mapped data, so that an instruction which exists
//! executes instead of faulting on its operands.

use super::super::*;
use crate::execute::system::x86_real_mode_segment;
use crate::flags;
use rax_state::snapshot::{Registers, SystemRegisters};
use rax_state::x86_64::Segment;
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

const MEMORY_SIZE: usize = 0x40_0000;
const PML4: u64 = 0x1000;
const PDPT: u64 = 0x2000;
const PD: u64 = 0x3000;
/// The TSS of virtual-8086 mode, whose I/O permission bitmap permits all ports.
const TSS: u64 = 0x1_0000;
const IO_BITMAP: u16 = 0x68;
/// Distance between two code slots. It holds one instruction and its frame.
pub(super) const SLOT: u64 = 0x40;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in super::super) enum Mode {
    Long,
    Protected32,
    Real16,
    /// Virtual-8086 mode with an IOPL of 3.
    Virtual8086,
}

impl Mode {
    pub(in super::super) fn name(self) -> &'static str {
        match self {
            Self::Long => "mode64",
            Self::Protected32 => "mode32",
            Self::Real16 => "mode16",
            Self::Virtual8086 => "vm86",
        }
    }

    pub(in super::super) fn is_16_bit(self) -> bool {
        matches!(self, Self::Real16 | Self::Virtual8086)
    }

    /// First and one-past-last address of the code slots.
    fn code_window(self) -> (u64, u64) {
        if self.is_16_bit() {
            (0x4000, 0x8000)
        } else {
            (0x10_0000, 0x20_0000)
        }
    }

    pub(in super::super) fn data(self) -> u64 {
        if self.is_16_bit() { 0x9000 } else { 0x20_0000 }
    }

    pub(super) fn stack(self) -> u64 {
        if self.is_16_bit() { 0xF000 } else { 0x30_0000 }
    }

    /// RFLAGS with clear status flags.
    pub(super) fn flags(self) -> u64 {
        const ENABLED: u64 = 0x202;
        match self {
            Self::Virtual8086 => ENABLED | flags::bits::VM | flags::bits::IOPL_MASK,
            Self::Long | Self::Protected32 | Self::Real16 => ENABLED,
        }
    }
}

/// What the interpreter does with one encoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in super::super) enum Direct {
    /// The instruction retired; the value is the distance to the new RIP.
    Retired(i64),
    /// A fault other than #UD, or an exit to the VMM.
    Stops(String),
    /// #UD.
    Undefined,
    /// The interpreter cannot deliver a fault, because the machine has no
    /// descriptor tables, or it has no implementation.
    Missing(String),
}

pub(in super::super) struct Machine {
    pub(in super::super) mode: Mode,
    pub(in super::super) memory: Arc<GuestMemoryMmap>,
    pub(in super::super) cpu: X86_64Vcpu,
    next: u64,
}

fn segment(selector: u16, base: u64, limit: u32, code: bool, mode: Mode) -> Segment {
    Segment {
        base,
        limit,
        selector,
        type_: if code { 0xB } else { 0x3 },
        present: true,
        dpl: 0,
        db: mode == Mode::Protected32,
        s: true,
        l: code && mode == Mode::Long,
        g: limit > 0xF_FFFF,
        avl: false,
        unusable: false,
    }
}

fn system_registers(mode: Mode) -> SystemRegisters {
    let limit = if mode.is_16_bit() { 0xFFFF } else { u32::MAX };
    let (code, data) = if mode == Mode::Virtual8086 {
        let segment = x86_real_mode_segment(0, true);
        (segment.clone(), segment)
    } else {
        let data = segment(0x10, 0, limit, false, mode);
        (segment(0x08, 0, limit, true, mode), data)
    };
    let mut sregs = SystemRegisters {
        cs: code,
        ds: data.clone(),
        es: data.clone(),
        fs: data.clone(),
        gs: data.clone(),
        ss: data,
        // OSFXSR, OSXMMEXCPT, FSGSBASE and OSXSAVE.
        cr4: (1 << 9) | (1 << 10) | (1 << 16) | (1 << 18) | (1 << 8),
        ..SystemRegisters::default()
    };
    sregs.tr.type_ = 0xB;
    sregs.tr.present = true;
    match mode {
        Mode::Long => {
            sregs.cr0 = 0x8000_0033;
            sregs.cr3 = PML4;
            sregs.cr4 |= 1 << 5;
            sregs.efer = (1 << 0) | (1 << 8) | (1 << 10) | (1 << 11);
        }
        Mode::Protected32 => {
            sregs.cr0 = 0x33;
            sregs.efer = 1;
        }
        Mode::Real16 => sregs.cr0 = 0x32,
        Mode::Virtual8086 => {
            sregs.cr0 = 0x33;
            sregs.tr.base = TSS;
            sregs.tr.limit = u32::from(IO_BITMAP) + 0x2000;
        }
    }
    sregs
}

/// Operand registers: RBX is the memory operand, RSI and RDI are string
/// operands, RDX is zero for divisions, and every other register is distinct.
fn registers(mode: Mode) -> Registers {
    let data = mode.data();
    let mut regs = Registers {
        rax: 0x0000_0112,
        rbx: data,
        rcx: 2,
        rdx: 0,
        rsi: data + 0x100,
        rdi: data + 0x400,
        rsp: mode.stack(),
        rbp: mode.stack() + 0x80,
        rflags: mode.flags(),
        ..Registers::default()
    };
    if mode == Mode::Long {
        regs.r8 = data + 0x500;
        regs.r9 = 0x0909_0909_0909_0909;
        regs.r10 = 0x1010_1010;
        regs.r11 = 0x11;
        regs.r12 = data + 0x600;
        regs.r13 = data + 0x700;
        regs.r14 = 0x1414_1414_1414_1414;
        regs.r15 = 3;
        regs.r16 = data + 0x800;
        regs.r17 = 17;
        regs.r18 = 0x1818_1818_1818_1818;
        regs.r31 = 31;
    }
    for index in 0..16 {
        // Small dword lanes keep scatter and gather indices inside the data.
        let lane = |n: u64| (index as u64 + n) | ((index as u64 + n + 1) << 32);
        regs.xmm[index] = [lane(0), lane(2)];
        regs.ymm_high[index] = [lane(4), lane(6)];
        regs.zmm_high[index] = [lane(8), lane(10), lane(12), lane(14)];
        regs.zmm_ext[index] = std::array::from_fn(|word| lane(word as u64 * 2));
    }
    regs.k = [u64::MAX, 0x5, 0x3333, 0xFF, 0x1, 0xF0F0, 0x8001, 0x7FFF];
    regs.mm = std::array::from_fn(|index| 0x0102_0304_0506_0708 + index as u64);
    regs
}

/// Give APX and its component of XCR0 to the CPU, or take both. Native code of an
/// x86-64 host keeps registers of the program in the words of R16 to R31 only if the CPU
/// has neither.
pub(in super::super) fn set_apx(cpu: &mut X86_64Vcpu, enabled: bool) {
    const APX_STATE: u64 = 1 << 19;
    cpu.set_apx_enabled(enabled);
    if enabled {
        cpu.xcr0 |= APX_STATE;
    } else {
        cpu.xcr0 &= !APX_STATE;
    }
}

/// Memory of [`MEMORY_SIZE`] bytes with host pages without access behind it. The
/// mapping lasts until the program ends.
#[cfg(unix)]
fn guarded_memory() -> GuestMemoryMmap {
    use vm_memory::{GuestRegionMmap, MmapRegion};

    /// A multiple of the page size of every host.
    const GUARD: usize = 0x1_0000;
    const PROTECTION: i32 = libc::PROT_READ | libc::PROT_WRITE;
    const FLAGS: i32 = libc::MAP_ANON | libc::MAP_PRIVATE;

    let length = MEMORY_SIZE + GUARD;
    // SAFETY: this is a new anonymous mapping at an address that the system
    // selects, so it replaces no other one.
    let start = unsafe { libc::mmap(std::ptr::null_mut(), length, PROTECTION, FLAGS, -1, 0) };
    assert_ne!(start, libc::MAP_FAILED);
    let start = start.cast::<u8>();
    // SAFETY: the pages are the end of the mapping above. Nothing uses them, and
    // `MEMORY_SIZE` is a multiple of the page size.
    let status = unsafe { libc::mprotect(start.add(MEMORY_SIZE).cast(), GUARD, libc::PROT_NONE) };
    assert_eq!(status, 0);
    // SAFETY: the first `MEMORY_SIZE` bytes of the mapping are readable and
    // writable, belong to this region alone and are never unmapped.
    let region = unsafe { MmapRegion::build_raw(start, MEMORY_SIZE, PROTECTION, FLAGS) }.unwrap();
    let region = GuestRegionMmap::new(region, GuestAddress(0)).unwrap();
    GuestMemoryMmap::from_regions(vec![region]).unwrap()
}

impl Machine {
    pub(in super::super) fn new(mode: Mode) -> Self {
        let memory = Arc::new(
            GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), MEMORY_SIZE)]).unwrap(),
        );
        Self::fill_memory(mode, &memory);
        Self::with_memory(mode, memory)
    }

    /// A machine whose memory ends in front of a host page without access. Code
    /// that reads behind the last operand ends the test program there.
    pub(in super::super) fn in_front_of_a_guard_page(mode: Mode) -> Self {
        #[cfg(unix)]
        let memory = Arc::new(guarded_memory());
        #[cfg(not(unix))]
        let memory = Arc::new(
            GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), MEMORY_SIZE)]).unwrap(),
        );
        Self::fill_memory(mode, &memory);
        Self::with_memory(mode, memory)
    }

    /// Address behind the last byte of the memory.
    pub(in super::super) fn memory_end(&self) -> u64 {
        MEMORY_SIZE as u64
    }

    /// Addresses and values of the page table entries of 64-bit code. The third
    /// one maps the code.
    fn page_tables() -> impl Iterator<Item = (u64, u64)> {
        let large_pages = 0..MEMORY_SIZE as u64 / 0x20_0000;
        let directory = large_pages.map(|page| (PD + page * 8, (page * 0x20_0000) | 0x87));
        [(PML4, PDPT | 0x7), (PDPT, PD | 0x7)]
            .into_iter()
            .chain(directory)
    }

    /// Write the entries of 64-bit code that map the code again. Returns whether
    /// they were intact: a store with a random address can hit one.
    pub(in super::super) fn restore_code_mapping(&self) -> bool {
        const ACCESSED_AND_DIRTY: u64 = 0x60;
        let mut is_intact = true;
        for (address, entry) in Self::page_tables().take(3) {
            let address = GuestAddress(address);
            let found: u64 = self.memory.read_obj(address).unwrap();
            is_intact &= found & !ACCESSED_AND_DIRTY == entry;
            self.memory.write_obj(entry, address).unwrap();
        }
        is_intact
    }

    /// Write the page tables and the data of the operands.
    fn fill_memory(mode: Mode, memory: &GuestMemoryMmap) {
        if mode == Mode::Long {
            for (address, entry) in Self::page_tables() {
                memory.write_obj(entry, GuestAddress(address)).unwrap();
            }
        }
        if mode == Mode::Virtual8086 {
            const BITMAP_OFFSET: u64 = 0x66;
            memory
                .write_obj(IO_BITMAP, GuestAddress(TSS + BITMAP_OFFSET))
                .unwrap();
        }
        let data: Vec<u8> = (0..0x1000u32).map(|n| (n * 7 + 1) as u8).collect();
        memory
            .write_slice(&data, GuestAddress(mode.data()))
            .unwrap();
    }

    /// Another machine at the memory of one from [`Self::new`].
    pub(in super::super) fn with_memory(mode: Mode, memory: Arc<GuestMemoryMmap>) -> Self {
        let mut machine = Self {
            mode,
            cpu: X86_64Vcpu::new(0, memory.clone()),
            memory,
            next: mode.code_window().0,
        };
        machine.reset_cpu();
        machine
    }

    /// Restore the architectural profile. Caches keyed by code addresses stay
    /// valid because every slot is written once.
    pub(in super::super) fn reset_cpu(&mut self) {
        let cpu = &mut self.cpu;
        cpu.regs = registers(self.mode);
        let paging_root = cpu.sregs.cr3;
        cpu.sregs = system_registers(self.mode);
        if cpu.sregs.cr3 != paging_root {
            // Otherwise the first instruction that the interpreter runs drops
            // the old translations, and native code stops behind it.
            let root = cpu.sregs.cr3;
            cpu.mmu.flush_tlb_after_control_write(3, root);
        }
        cpu.fpu = Default::default();
        cpu.lazy_flags = Default::default();
        cpu.mxcsr = 0x1F80;
        cpu.xcr0 = 0x2E7;
        cpu.pkru = 0;
        cpu.halted = false;
        cpu.interrupt_inhibit = false;
        cpu.nmi_blocked = false;
        cpu.io_pending = None;
        cpu.misc_enable = crate::execute::system::IA32_MISC_ENABLE_RESET;
        cpu.set_vector_enable_checks(true);
        cpu.set_xeon_phi_avx512_enabled(true);
        cpu.set_vp2intersect_enabled(true);
        cpu.set_sse4a_enabled(true);
        cpu.set_tbm_enabled(true);
        cpu.set_xop_enabled(true);
        cpu.set_avx10_media_enabled(true);
        cpu.set_avx10_vminmax_enabled(true);
        cpu.set_avx10_sat_convert_enabled(true);
        set_apx(cpu, self.mode == Mode::Long);
        cpu.set_jit_call(true);
    }

    /// Write `code` into an unused slot and point RIP at it.
    pub(in super::super) fn load(&mut self, code: &[u8]) -> u64 {
        assert!(code.len() <= SLOT as usize);
        let (start, end) = self.mode.code_window();
        if self.next >= end {
            self.next = start;
            self.cpu = X86_64Vcpu::new(0, self.memory.clone());
        }
        let pc = self.next;
        self.next += SLOT;
        let mut slot = [0x90u8; SLOT as usize];
        slot[..code.len()].copy_from_slice(code);
        self.memory.write_slice(&slot, GuestAddress(pc)).unwrap();
        self.reset_cpu();
        self.cpu.regs.rip = pc;
        pc
    }

    /// First `len` bytes of the operand data.
    pub(in super::super) fn data(&self, len: usize) -> Vec<u8> {
        let mut data = vec![0; len];
        self.memory
            .read_slice(&mut data, GuestAddress(self.mode.data()))
            .unwrap();
        data
    }

    /// Execute one instruction in the interpreter.
    pub(in super::super) fn step(&mut self, code: &[u8]) -> Direct {
        let pc = self.load(code);
        self.step_at(pc)
    }

    /// Execute the instruction at `pc` in the interpreter.
    pub(in super::super) fn step_at(&mut self, pc: u64) -> Direct {
        use rax_core::error::Error;

        self.cpu.regs.rip = pc;
        let result = self.cpu.step();
        self.cpu.drain_smc();
        match result {
            Ok(None) => Direct::Retired(self.cpu.regs.rip.wrapping_sub(pc) as i64),
            Ok(Some(exit)) => Direct::Stops(format!("{exit:?}")),
            Err(Error::InvalidInstruction { .. }) => Direct::Undefined,
            Err(Error::Emulator(text)) => Direct::Missing(text),
            Err(error) => Direct::Stops(format!("{error:?}")),
        }
    }
}
