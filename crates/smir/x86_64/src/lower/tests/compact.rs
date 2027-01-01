//! Memory accesses and calls that use the shared sequences of a region.

use super::*;
use crate::SmirLowerer;
use crate::lower::test_support::host_c_helper_reference;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{BlockId, MemWidth, SignExtend};
use rax_smir::ir::{CallTarget, SmirBlock, X86InstructionBytes};
use std::collections::HashMap;

/// Above 4 GiB, so that both halves of an exit address matter.
pub(super) const PC: u64 = 0x7_0000_1000;

/// How the code of an access is put together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Form {
    /// Everything at the place of the access.
    Inline,
    /// The probe at the place of the access, and the helper call shared.
    Shared,
    /// The probe shared as well.
    Compact,
}

const FORMS: [Form; 3] = [Form::Inline, Form::Shared, Form::Compact];

pub(super) fn gpr(index: u8) -> VReg {
    VReg::Arch(ArchReg::X86(X86Reg::gpr(index)))
}

fn lowerer(form: Form) -> X86_64Lowerer {
    let mut lowerer = X86_64Lowerer::new();
    lowerer.set_inline_shared_code(form == Form::Inline);
    lowerer.set_compact_code(form == Form::Compact);
    lowerer.set_host_operands(false);
    lowerer.set_mem_helpers(true);
    lowerer.set_jit_fault_deopt_guards(true);
    lowerer
}

pub(super) fn load(dst: u8, addr: Address, width: MemWidth, sign: SignExtend) -> OpKind {
    OpKind::Load {
        dst: gpr(dst),
        addr,
        width,
        sign,
    }
}

fn store(src: u8, addr: Address, width: MemWidth) -> OpKind {
    OpKind::Store {
        src: gpr(src),
        addr,
        width,
    }
}

pub(super) fn at(base: u8, offset: i64) -> Address {
    Address::BaseOffset {
        base: gpr(base),
        offset,
        disp_size: DispSize::Auto,
    }
}

fn indexed(base: Option<u8>, index: u8, scale: u8, disp: i32) -> Address {
    Address::BaseIndexScale {
        base: base.map(gpr),
        index: gpr(index),
        scale,
        disp,
        disp_size: DispSize::Auto,
    }
}

fn segmented(
    segment: X86Reg,
    base: Option<u8>,
    index: Option<u8>,
    scale: u8,
    disp: i64,
) -> Address {
    Address::SegmentRel {
        segment: VReg::Arch(ArchReg::X86(segment)),
        base: base.map(gpr),
        index: index.map(gpr),
        scale,
        disp,
    }
}

/// One block per instruction, each with one byte of code, that count what they
/// complete and leave the region behind the last. A block goes to the next one
/// or to `backedge`, as the target of its number.
pub(super) fn counted(
    instructions: &[Vec<OpKind>],
    backedge: Option<(usize, usize)>,
) -> SmirFunction {
    let mut function = SmirFunction::new(FunctionId(0), BlockId(0), PC);
    function.attrs.x86_instruction_retirement = true;
    for (index, kinds) in instructions.iter().enumerate() {
        let id = BlockId(index as u32);
        let pc = PC + index as u64;
        let mut block = SmirBlock::new(id, pc);
        for kind in kinds {
            block.push_op(rax_smir::ir::ops::SmirOp::new(
                rax_smir::ir::types::OpId(block.ops.len() as u16),
                pc,
                kind.clone(),
            ));
        }
        let next = BlockId(index as u32 + 1);
        block.set_terminator(match backedge {
            Some((from, to)) if from == index => Terminator::CondBranch {
                cond: VReg::Imm(1),
                true_target: BlockId(to as u32),
                false_target: next,
            },
            _ => Terminator::Branch { target: next },
        });
        function.add_block(block);
        let byte = X86InstructionBytes::new(&[0x90]).expect("one byte");
        function.x86_instruction_bytes.insert((id, pc), byte);
    }
    let end = BlockId(instructions.len() as u32);
    let mut exit = SmirBlock::new(end, PC + instructions.len() as u64);
    exit.set_terminator(Terminator::Return { values: vec![] });
    function.add_block(exit);
    function
}

pub(super) fn lower(form: Form, function: &SmirFunction) -> (Vec<u8>, usize) {
    let mut lowerer = lowerer(form);
    if function.attrs.x86_instruction_retirement {
        let exit = function.blocks.last().expect("an exit block");
        lowerer.set_native_exits(HashMap::from([(exit.id, exit.guest_pc)]));
    }
    let result = lowerer
        .lower_function(function)
        .unwrap_or_else(|error| panic!("{form:?}: {error:?}"));
    assert!(result.relocations.is_empty());
    (lowerer.finalize().expect("finalize"), result.entry_offset)
}

pub(super) fn count(code: &[u8], sequence: &[u8]) -> usize {
    code.windows(sequence.len())
        .filter(|window| *window == sequence)
        .count()
}

/// `add rdi, [rax + jit_read_tlb]`, which every probe of a load contains.
const READ_PROBE: [u8; 7] = [0x48, 0x03, 0xB8, 0x88, 0x0D, 0x00, 0x00];
/// The reference to `[rax + load_fn]` in the call of the load helper.
fn load_call() -> Vec<u8> {
    host_c_helper_reference(0x118)
}

/// Loads to R8 and the registers behind it. Two neighbors have different base
/// registers, so that no two of them can share a probe.
fn loads(number: u8) -> Vec<Vec<OpKind>> {
    (0..number)
        .map(|index| {
            let base = if index % 2 == 0 { 3 } else { 1 };
            let addr = at(base, 8 * i64::from(index));
            vec![load(8 + index, addr, MemWidth::B8, SignExtend::Zero)]
        })
        .collect()
}

#[test]
fn straight_code_shares_the_probe_and_a_loop_contains_its_own() {
    // The first load saves the flags, the last one restores them, and those in
    // between do neither. The shared probe has one form for each.
    let compact = if cfg!(target_arch = "x86_64") { 3 } else { 1 };
    for (form, probes, calls) in [
        (Form::Inline, 6, 6),
        (Form::Shared, 6, 1),
        (Form::Compact, compact, 1),
    ] {
        let (code, _) = lower(form, &counted(&loads(6), None));
        assert_eq!(count(&code, &READ_PROBE), probes, "{form:?}");
        assert_eq!(count(&code, &load_call()), calls, "{form:?}");
    }

    // The second and third load repeat. Both probes of the others are one.
    let mut loads = loads(4);
    loads[2].push(OpKind::Cmp {
        src1: gpr(0),
        src2: SrcOperand::Imm(0),
        width: OpWidth::W64,
    });
    let (code, _) = lower(Form::Compact, &counted(&loads, Some((2, 1))));
    assert_eq!(count(&code, &READ_PROBE), 3);
    assert_eq!(count(&code, &load_call()), 1);
}

#[test]
fn a_guest_call_takes_few_bytes_at_its_site() {
    let calls = |form, count: u64| {
        let mut function = SmirFunction::new(FunctionId(0), BlockId(0), PC);
        for index in 0..count {
            let pc = PC + 5 * index;
            let id = BlockId(index as u32);
            let mut block = SmirBlock::new(id, pc);
            block.set_terminator(Terminator::Call {
                target: CallTarget::GuestAddr(PC + 0x1234),
                args: vec![],
                continuation: BlockId(index as u32 + 1),
            });
            function.add_block(block);
            let bytes = X86InstructionBytes::new(&[0xE8, 0, 0, 0, 0]).expect("a call");
            function.x86_instruction_bytes.insert((id, pc), bytes);
        }
        let mut end = SmirBlock::new(BlockId(count as u32), PC + 5 * count);
        end.set_terminator(Terminator::Return { values: vec![] });
        function.add_block(end);
        let mut lowerer = lowerer(form);
        lowerer.set_call_helpers(true);
        lowerer.lower_function(&function).expect("lower the calls");
        lowerer.finalize().expect("finalize").len()
    };
    let site = |form| (calls(form, 9) - calls(form, 1)) / 8;
    assert_eq!(site(Form::Compact), 26);
    assert_eq!(site(Form::Shared), 26);
    assert!(site(Form::Inline) > 100, "{}", site(Form::Inline));
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
pub(super) mod native {
    use super::*;
    use crate::admission::{ExecMem, GuestRegs};
    use std::arch::asm;

    /// Guest address of the memory. Below 64 KiB, so that every address size
    /// can reach it.
    pub(in crate::lower::tests) const BASE: u64 = 0x5000;
    const SIZE: usize = 0x3000;
    pub(in crate::lower::tests) const STATUS: u64 = 0x8D5;

    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    pub(in crate::lower::tests) struct Entry {
        tag: u64,
        addend: u64,
    }

    const INVALID: Entry = Entry {
        tag: u64::MAX,
        addend: 0,
    };

    pub(in crate::lower::tests) struct Memory {
        pub(in crate::lower::tests) bytes: Vec<u8>,
        /// Calls of the helpers.
        pub(in crate::lower::tests) accesses: usize,
        /// Number of the call that a helper refuses, from 1.
        pub(in crate::lower::tests) refused: usize,
        /// MXCSR of the host in the last call.
        pub(in crate::lower::tests) mxcsr: u32,
        /// The second page has the bytes of the third one, so that its distance to
        /// the host is not that of the first one.
        pub(in crate::lower::tests) is_moved: bool,
    }

    impl Memory {
        pub(in crate::lower::tests) fn new() -> Self {
            Self {
                bytes: (0..SIZE)
                    .map(|index| (index * 37 + index / 256) as u8 ^ 0x80)
                    .collect(),
                accesses: 0,
                refused: 0,
                mxcsr: 0,
                is_moved: false,
            }
        }

        /// Place of the byte at a guest address.
        fn place(&self, addr: u64) -> usize {
            let offset = (addr - BASE) as usize;
            let is_moved = self.is_moved && offset >> 12 == 1;
            offset + if is_moved { 0x1000 } else { 0 }
        }

        pub(in crate::lower::tests) fn read(&self, addr: u64, size: usize) -> u64 {
            let mut value = [0; 8];
            for (byte, addr) in value[..size].iter_mut().zip(addr..) {
                *byte = self.bytes[self.place(addr)];
            }
            u64::from_le_bytes(value)
        }

        pub(in crate::lower::tests) fn write(&mut self, addr: u64, value: u64, size: usize) {
            for (byte, addr) in value.to_le_bytes()[..size].iter().zip(addr..) {
                let place = self.place(addr);
                self.bytes[place] = *byte;
            }
        }

        /// Table with the first two pages. An access to the third one and one
        /// that crosses a page miss.
        pub(in crate::lower::tests) fn table(&self) -> Vec<Entry> {
            let mut table = vec![INVALID; 1024];
            for page in [BASE, BASE + 0x1000] {
                let host = self.bytes.as_ptr() as u64 + self.place(page) as u64;
                table[(page >> 12) as usize & 0x3FF] = Entry {
                    tag: page,
                    addend: host.wrapping_sub(page),
                };
            }
            table
        }
    }

    /// MXCSR of the host.
    pub(in crate::lower::tests) fn host_mxcsr() -> u32 {
        let mut value = 0u32;
        // SAFETY: the instruction writes 32 bits to the variable.
        unsafe { asm!("stmxcsr [{}]", in(reg) &raw mut value, options(nostack, preserves_flags)) };
        value
    }

    /// Change what a call does not have to preserve.
    fn clobber() {
        // SAFETY: the registers are outputs, and the flags are clobbered by
        // default.
        unsafe {
            asm!(
                "mov rcx, -1",
                "mov rdx, rcx",
                "mov rsi, rcx",
                "mov rdi, rcx",
                "mov r8, rcx",
                "mov r9, rcx",
                "mov r10, rcx",
                "mov r11, rcx",
                "add r11, 1",
                out("rcx") _, out("rdx") _, out("rsi") _, out("rdi") _,
                out("r8") _, out("r9") _, out("r10") _, out("r11") _,
            );
        }
    }

    #[repr(C)]
    struct Loaded {
        value: u64,
        ok: u64,
    }

    extern "C" fn load_helper(memory: *mut Memory, addr: u64, size: u32, signed: u32) -> Loaded {
        clobber();
        // SAFETY: the state holds a pointer to a live `Memory`, and nothing
        // else uses it while the region runs.
        let memory = unsafe { &mut *memory };
        memory.accesses += 1;
        memory.mxcsr = host_mxcsr();
        if memory.accesses == memory.refused {
            return Loaded { value: 0x5A, ok: 0 };
        }
        let value = memory.read(addr, size as usize);
        let shift = 64 - 8 * size;
        let value = if signed != 0 {
            ((value << shift) as i64 >> shift) as u64
        } else {
            value
        };
        Loaded { value, ok: 1 }
    }

    extern "C" fn store_helper(memory: *mut Memory, addr: u64, value: u64, size: u32) -> u64 {
        clobber();
        // SAFETY: as in `load_helper`.
        let memory = unsafe { &mut *memory };
        memory.accesses += 1;
        memory.mxcsr = host_mxcsr();
        if memory.accesses == memory.refused {
            return 0;
        }
        memory.write(addr, value, size as usize);
        1
    }

    pub(in crate::lower::tests) fn state() -> GuestRegs {
        let mut state = GuestRegs::default();
        state.gpr = std::array::from_fn(|index| 0xF00D_0000_8000_0100 + 0x11 * index as u64);
        state.rflags = 2 | STATUS;
        state.exit_pc = 0x55;
        state.fs_base = 0x1111_2222_3333_4444;
        state.gs_base = 0x7777_0000_0000_0010;
        state.load_fn = load_helper as usize as u64;
        state.store_fn = store_helper as usize as u64;
        state
    }

    fn index_of(register: VReg) -> usize {
        match register {
            VReg::Arch(ArchReg::X86(register)) => usize::from(register.gpr_index().expect("a GPR")),
            _ => unreachable!("an architectural register"),
        }
    }

    /// Linear address that the state gives to `addr`.
    fn linear(addr: &Address, state: &GuestRegs) -> u64 {
        let value = |register: VReg| state.gpr[index_of(register)];
        match addr {
            Address::X86Addr32(inner) => match inner.as_ref() {
                Address::SegmentRel { segment, .. } => {
                    let base = segment_base(*segment, state);
                    let offset = linear(inner, state).wrapping_sub(base);
                    base.wrapping_add(offset & 0xFFFF_FFFF)
                }
                inner => linear(inner, state) & 0xFFFF_FFFF,
            },
            Address::X86Addr16(inner) => linear(inner, state) & 0xFFFF,
            Address::Direct(base) => value(*base),
            Address::BaseOffset { base, offset, .. } => value(*base).wrapping_add(*offset as u64),
            Address::BaseIndexScale {
                base,
                index,
                scale,
                disp,
                ..
            } => base
                .map_or(0, value)
                .wrapping_add(value(*index).wrapping_mul(u64::from(*scale)))
                .wrapping_add(*disp as i64 as u64),
            Address::Absolute(address) => *address,
            Address::SegmentRel {
                segment,
                base,
                index,
                scale,
                disp,
            } => segment_base(*segment, state)
                .wrapping_add(base.map_or(0, value))
                .wrapping_add(index.map_or(0, value).wrapping_mul(u64::from(*scale)))
                .wrapping_add(*disp as u64),
            other => unreachable!("{other:?}"),
        }
    }

    fn segment_base(segment: VReg, state: &GuestRegs) -> u64 {
        match segment {
            VReg::Arch(ArchReg::X86(X86Reg::FsBase)) => state.fs_base,
            VReg::Arch(ArchReg::X86(X86Reg::GsBase)) => state.gs_base,
            _ => unreachable!("FS or GS"),
        }
    }

    /// Change one operand of `addr` so that its linear address is `target`, or
    /// one a few bytes below it.
    fn aim(addr: &Address, state: &mut GuestRegs, target: u64) {
        let (base, index, scale, segment) = match addr {
            Address::X86Addr32(inner) | Address::X86Addr16(inner) => {
                // The bits above the address size stay as they are.
                let mask = match addr {
                    Address::X86Addr32(_) => 0xFFFF_FFFF,
                    _ => 0xFFFF,
                };
                let before = state.gpr;
                aim(inner, state, target);
                for (register, before) in state.gpr.iter_mut().zip(before) {
                    *register = (*register & mask) | (before & !mask);
                }
                // The offset wraps in front of the segment base.
                if let Address::SegmentRel { .. } = inner.as_ref() {
                    let distance = target.wrapping_sub(linear(addr, state));
                    state.fs_base = state.fs_base.wrapping_add(distance);
                }
                return;
            }
            Address::Absolute(_) => return,
            Address::Direct(base) | Address::BaseOffset { base, .. } => {
                (Some(*base), None, 1, None)
            }
            Address::BaseIndexScale {
                base, index, scale, ..
            } => (*base, Some(*index), *scale, None),
            Address::SegmentRel { segment, .. } => (None, None, 1, Some(*segment)),
            other => unreachable!("{other:?}"),
        };
        let distance = target.wrapping_sub(linear(addr, state));
        if let Some(segment) = segment {
            match segment {
                VReg::Arch(ArchReg::X86(X86Reg::FsBase)) => {
                    state.fs_base = state.fs_base.wrapping_add(distance);
                }
                _ => state.gs_base = state.gs_base.wrapping_add(distance),
            }
        } else if let Some(base) = base {
            let register = &mut state.gpr[index_of(base)];
            *register = register.wrapping_add(distance);
        } else if let Some(index) = index {
            let register = &mut state.gpr[index_of(index)];
            *register = register.wrapping_add((distance as i64 >> scale.trailing_zeros()) as u64);
        }
    }

    fn addresses() -> Vec<Address> {
        let narrow = |addr| Address::X86Addr32(Box::new(addr));
        let mut addresses = vec![Address::Absolute(BASE + 0x18)];
        addresses.extend([0, 3, 4, 5, 6, 7, 12, 13, 16].map(|base| Address::Direct(gpr(base))));
        for (base, offset) in [
            (0, 0x40),
            (1, 0),
            (4, 8),
            (5, -0x200),
            (6, -8),
            (7, 0x1000),
            (13, 1),
            (31, 0x7FFF_FFF0),
        ] {
            addresses.push(at(base, offset));
        }
        for (base, index, scale, disp) in [
            (Some(3), 6, 8, 0x10),
            (Some(6), 7, 1, 0),
            (Some(7), 6, 2, -4),
            (Some(4), 6, 4, 0x20),
            (Some(4), 7, 1, 0),
            (Some(6), 5, 2, 0),
            (Some(7), 5, 8, -0x1000),
            (Some(12), 5, 1, 0),
            (Some(5), 16, 1, -8),
            (Some(17), 13, 4, 0),
            (None, 7, 8, 0x30),
            (None, 5, 4, 0),
            (None, 6, 1, -0x40),
        ] {
            addresses.push(indexed(base, index, scale, disp));
        }
        for (base, index, scale, disp) in [
            (None, None, 1, 0x28),
            (Some(6), None, 1, 0),
            (Some(4), None, 1, -8),
            (None, Some(7), 4, 0),
            (Some(7), Some(6), 2, 0x10),
            (Some(5), Some(18), 8, 0x7FFF_0000),
        ] {
            addresses.push(segmented(X86Reg::FsBase, base, index, scale, disp));
        }
        addresses.push(segmented(X86Reg::GsBase, Some(6), Some(7), 1, 0));
        addresses.push(segmented(X86Reg::GsBase, None, None, 1, i64::MAX - 5));
        addresses.extend([
            narrow(at(6, 0x20)),
            narrow(at(4, -0x20)),
            narrow(indexed(Some(7), 6, 4, 8)),
            narrow(indexed(Some(5), 7, 1, 0)),
            narrow(segmented(X86Reg::FsBase, Some(6), None, 1, -0x10)),
            Address::X86Addr16(Box::new(indexed(Some(3), 6, 1, 0x10))),
            Address::X86Addr16(Box::new(at(5, -0x10))),
        ]);
        addresses
    }

    /// Condition under which an access executes.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Condition {
        /// The table has the page.
        Hit,
        /// There is no table.
        NoTable,
        /// The page has no entry.
        OtherPage,
        /// The last byte is in another page.
        Crossing,
        /// The helper refuses the access.
        Refused,
    }

    const CONDITIONS: [Condition; 5] = [
        Condition::Hit,
        Condition::NoTable,
        Condition::OtherPage,
        Condition::Crossing,
        Condition::Refused,
    ];

    fn check(form: Form, kind: &OpKind, exec: &ExecMem, entry: usize, condition: Condition) {
        let (addr, size) = match kind {
            OpKind::Load { addr, width, .. } | OpKind::Store { addr, width, .. } => {
                (addr, width.bytes() as usize)
            }
            _ => unreachable!("one access"),
        };
        let context = format!("{form:?} {condition:?} {kind:?}");
        let mut memory = Memory::new();
        let mut state = state();
        let target = match condition {
            Condition::OtherPage => BASE + 0x2340,
            Condition::Crossing => BASE + 0x0FFF,
            _ => BASE + 0x1230,
        };
        aim(addr, &mut state, target);
        let address = linear(addr, &state);
        if !(BASE..BASE + SIZE as u64 - 8).contains(&address) {
            panic!("{context}: address {address:#x}");
        }
        let table = memory.table();
        if condition != Condition::NoTable && condition != Condition::Refused {
            state.jit_read_tlb = table.as_ptr() as u64;
            state.jit_write_tlb = table.as_ptr() as u64;
        }
        memory.refused = usize::from(condition == Condition::Refused);

        let mut gpr = state.gpr;
        let mut bytes = memory.bytes.clone();
        let mut exit_pc = state.exit_pc;
        if condition == Condition::Refused {
            exit_pc = PC;
        } else {
            match kind {
                OpKind::Load {
                    dst, width, sign, ..
                } => {
                    let value = memory.read(address, size);
                    let bits = 8 * size as u32;
                    let old = &mut gpr[index_of(*dst)];
                    *old = match (width, sign) {
                        (_, SignExtend::Sign) => {
                            ((value << (64 - bits)) as i64 >> (64 - bits)) as u64
                        }
                        // MOV to a byte or word register keeps the rest of it.
                        (MemWidth::B1 | MemWidth::B2, _) => (*old >> bits << bits) | value,
                        _ => value,
                    };
                }
                OpKind::Store { src, .. } => {
                    let mut written = Memory::new();
                    written.write(address, gpr[index_of(*src)], size);
                    bytes = written.bytes;
                }
                _ => unreachable!("one access"),
            }
        }
        // A probe without a hit calls the helper once. Not every address can
        // take the exact value that the condition aims for.
        let hit = state.has_read_tlb()
            && address < BASE + 0x2000
            && (address as usize & 0xFFF) + size <= 0x1000;
        if !matches!(addr, Address::Absolute(_)) && condition != Condition::Crossing {
            assert_eq!(hit, condition == Condition::Hit, "{context}");
        }

        state.ctx = (&mut memory as *mut Memory) as u64;
        exec.run(entry, &mut state);

        assert_eq!(state.gpr, gpr, "{context}");
        assert!(memory.bytes == bytes, "{context}: memory differs");
        assert_eq!(state.rflags & STATUS, STATUS, "{context}");
        assert_eq!(state.exit_pc, exit_pc, "{context}");
        assert_eq!(memory.accesses, usize::from(!hit), "{context}");
    }

    fn check_all(kinds: impl Iterator<Item = OpKind>, forms: &[Form]) {
        for kind in kinds {
            let mut builder = FunctionBuilder::new(FunctionId(0), PC);
            builder.push_op(PC, kind.clone());
            builder.set_terminator(Terminator::Return { values: vec![] });
            let function = builder.finish();
            for &form in forms {
                let (code, entry) = lower(form, &function);
                let exec = ExecMem::new(&code).expect("executable memory");
                for condition in CONDITIONS {
                    check(form, &kind, &exec, entry, condition);
                }
            }
        }
    }

    const WIDTHS: [MemWidth; 4] = [MemWidth::B1, MemWidth::B2, MemWidth::B4, MemWidth::B8];

    #[test]
    fn loads_deliver_the_value_in_every_form() {
        let kinds = addresses().into_iter().flat_map(|addr| {
            WIDTHS.into_iter().flat_map(move |width| {
                let addr = addr.clone();
                [SignExtend::Zero, SignExtend::Sign]
                    .into_iter()
                    .filter(move |&sign| width != MemWidth::B8 || sign == SignExtend::Zero)
                    .flat_map(move |sign| {
                        let addr = addr.clone();
                        [0, 1, 3, 4, 5, 6, 7, 9, 13, 16]
                            .map(move |dst| load(dst, addr.clone(), width, sign))
                    })
            })
        });
        check_all(kinds, &FORMS);
    }

    #[test]
    fn stores_write_the_source_in_every_form() {
        let kinds = addresses().into_iter().flat_map(|addr| {
            WIDTHS.into_iter().flat_map(move |width| {
                let addr = addr.clone();
                [0, 2, 3, 4, 5, 6, 7, 9, 13, 16].map(move |src| store(src, addr.clone(), width))
            })
        });
        check_all(kinds, &FORMS);
    }

    /// A refused access leaves with the instructions in front of it counted, and
    /// a complete run counts all of them.
    #[test]
    fn an_exit_counts_the_completed_instructions() {
        let word = |index: u8| at(3, 8 * i64::from(index));
        let mut instructions = vec![vec![OpKind::Mov {
            dst: gpr(8),
            src: SrcOperand::Reg(gpr(9)),
            width: OpWidth::W64,
        }]];
        for index in 0..6 {
            instructions.push(vec![if index % 2 == 0 {
                load(10 + index, word(index), MemWidth::B8, SignExtend::Zero)
            } else {
                store(9 + index, word(index), MemWidth::B8)
            }]);
        }
        let function = counted(&instructions, None);
        for form in FORMS {
            let (code, entry) = lower(form, &function);
            let exec = ExecMem::new(&code).expect("executable memory");
            for refused in 0..=6u64 {
                let mut memory = Memory::new();
                memory.refused = refused as usize;
                let mut state = state();
                state.gpr[3] = BASE;
                state.retired_count = 1000;
                state.ctx = (&mut memory as *mut Memory) as u64;
                exec.run(entry, &mut state);
                let completed = if refused == 0 { 7 } else { refused };
                assert_eq!(state.retired_count, 1000 + completed, "{form:?} {refused}");
                assert_eq!(state.exit_pc, PC + completed, "{form:?} {refused}");
                assert_eq!(state.rflags & STATUS, STATUS, "{form:?} {refused}");
            }
        }
    }

    #[test]
    fn a_run_of_instructions_is_counted_once() {
        // `lea rcx, [rcx + disp8]` between a load and a store of the count, in the
        // code of the exit
        let (code, _) = lower(Form::Shared, &counted(&loads(4), None));
        assert_eq!(count(&code, &[0x48, 0x8D, 0x49]), 1);
        assert_eq!(count(&code, &[0x48, 0x8D, 0x49, 0x04]), 1);
    }

    /// `lahf; seto al`
    const SAVE_FLAGS: [u8; 4] = [0x9F, 0x0F, 0x90, 0xC0];
    /// `pop rax; add al, 0x7F; sahf`
    const RESTORE_FLAGS: [u8; 4] = [0x58, 0x04, 0x7F, 0x9E];

    #[test]
    fn a_run_of_accesses_saves_and_restores_the_flags_once() {
        // Saves and restores at the places of the accesses. The code of the
        // misses behind them restores the flags once more.
        let transfers = |instructions: &[Vec<OpKind>]| {
            let (code, _) = lower(Form::Shared, &counted(instructions, None));
            let restores = count(&code, &RESTORE_FLAGS);
            (count(&code, &SAVE_FLAGS), restores)
        };
        let (saves, restores) = transfers(&loads(1));
        if saves == 0 {
            // A processor without LAHF in 64-bit mode saves them with PUSHFQ.
            return;
        }
        assert_eq!(saves, 1);
        assert_eq!(transfers(&loads(5)), (1, restores));

        // CMP replaces the flags of the loads in front of it.
        let compare = vec![OpKind::Cmp {
            src1: gpr(8),
            src2: SrcOperand::Imm(1),
            width: OpWidth::W64,
        }];
        let mut replaced = loads(2);
        replaced.push(compare);
        assert_eq!(transfers(&replaced), (1, restores - 1));

        // SETcc reads them.
        let set = vec![set_below(12)];
        let mut read = loads(2);
        read.insert(1, set);
        assert_eq!(transfers(&read), (2, restores + 1));
    }

    fn set_below(dst: u8) -> OpKind {
        OpKind::SetCC {
            dst: gpr(dst),
            cond: rax_smir::ir::types::Condition::Ult,
            width: OpWidth::W8,
        }
    }

    /// A reader and every exit find the flags of the guest, whether the accesses
    /// in front of them hit or miss.
    #[test]
    fn flags_in_the_stack_slot_reach_readers_and_exits() {
        const COMPARED_EQUAL: u64 = 0x44;
        /// Completed instructions in front of each access.
        const IN_FRONT: [u64; 6] = [0, 2, 3, 4, 5, 7];
        let instructions = |misses: usize| {
            let word = |index: usize| {
                let page = if misses >> index & 1 != 0 { 0x2000 } else { 0 };
                at(3, page + 8 * index as i64)
            };
            let load_word = |dst, index| load(dst, word(index), MemWidth::B8, SignExtend::Zero);
            [
                vec![load_word(8, 0)],
                vec![OpKind::Mov {
                    dst: gpr(9),
                    src: SrcOperand::Reg(gpr(8)),
                    width: OpWidth::W64,
                }],
                vec![store(9, word(1), MemWidth::B8)],
                vec![
                    load_word(10, 2),
                    OpKind::Cmp {
                        src1: gpr(10),
                        src2: SrcOperand::Reg(gpr(10)),
                        width: OpWidth::W64,
                    },
                ],
                vec![store(10, word(3), MemWidth::B8)],
                vec![load_word(12, 4)],
                vec![set_below(13)],
                vec![load_word(14, 5)],
            ]
        };
        for form in FORMS {
            for misses in 0..1usize << IN_FRONT.len() {
                let function = counted(&instructions(misses), None);
                let (code, entry) = lower(form, &function);
                let exec = ExecMem::new(&code).expect("executable memory");
                let missing: Vec<usize> = (0..IN_FRONT.len())
                    .filter(|index| misses >> index & 1 != 0)
                    .collect();
                for refused in 0..=missing.len() {
                    let context = format!("{form:?} misses={misses:#b} refused={refused}");
                    let mut memory = Memory::new();
                    memory.refused = refused;
                    let table = memory.table();
                    let mut state = state();
                    state.gpr[3] = BASE;
                    state.jit_read_tlb = table.as_ptr() as u64;
                    state.jit_write_tlb = table.as_ptr() as u64;
                    state.ctx = (&mut memory as *mut Memory) as u64;
                    let before = state.gpr;
                    exec.run(entry, &mut state);

                    let completed = match refused {
                        0 => 8,
                        _ => IN_FRONT[missing[refused - 1]],
                    };
                    assert_eq!(state.exit_pc, PC + completed, "{context}");
                    assert_eq!(state.retired_count, completed, "{context}");
                    let flags = if completed > 3 {
                        COMPARED_EQUAL
                    } else {
                        STATUS
                    };
                    assert_eq!(state.rflags & STATUS, flags, "{context}");
                    let below = if completed > 6 { 0 } else { before[13] as u8 };
                    assert_eq!(state.gpr[13] as u8, below, "{context}");
                    let accesses = if refused == 0 { missing.len() } else { refused };
                    assert_eq!(memory.accesses, accesses, "{context}");
                }
            }
        }
    }

    /// What the call helper has seen, and what it does.
    struct Callee {
        target: u64,
        return_pc: u64,
        call_pc: u64,
        gpr: [u64; 32],
        rflags: u64,
        retired: u64,
        returns: bool,
    }

    extern "C" fn call_helper(
        state: *mut GuestRegs,
        target: u64,
        return_pc: u64,
        call_pc: u64,
    ) -> u64 {
        clobber();
        // SAFETY: the region passes its own state, whose `ctx` is a live
        // `Callee`, and nothing else uses either during the call.
        let (state, callee) = unsafe { (&mut *state, &mut *((*state).ctx as *mut Callee)) };
        callee.target = target;
        callee.return_pc = return_pc;
        callee.call_pc = call_pc;
        callee.gpr = state.gpr;
        callee.rflags = state.rflags;
        callee.retired = state.retired_count;
        for (index, register) in state.gpr.iter_mut().enumerate() {
            *register = !*register ^ index as u64;
        }
        state.rflags = 2 | 0x401;
        if !callee.returns {
            state.exit_pc = 0x1234_5678_9ABC;
        }
        u64::from(callee.returns)
    }

    #[test]
    fn a_guest_call_passes_and_reloads_the_complete_state() {
        const TARGET: u64 = PC + 0x4567;
        // INC of R8 in front of the call and of R9 behind it.
        let increment = |register| OpKind::Inc {
            dst: gpr(register),
            src: gpr(register),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        };
        let targets = [
            CallTarget::GuestAddr(TARGET),
            CallTarget::GuestAddr(0x40_0000),
            CallTarget::Indirect(gpr(0)),
            CallTarget::Indirect(gpr(4)),
            CallTarget::Indirect(gpr(6)),
            CallTarget::Indirect(gpr(16)),
        ];
        for target in targets {
            for form in FORMS {
                let mut function = counted(
                    &[
                        vec![increment(8)],
                        vec![],
                        vec![],
                        vec![],
                        vec![increment(9)],
                    ],
                    None,
                );
                // The second block is a CALL of 2 bytes, and the third and
                // fourth one do not exist.
                let continuation = BlockId(3);
                function.blocks.remove(2);
                function.x86_instruction_bytes.remove(&(BlockId(2), PC + 2));
                function.blocks[1].set_terminator(Terminator::Call {
                    target: target.clone(),
                    args: vec![],
                    continuation,
                });
                function.x86_instruction_bytes.insert(
                    (BlockId(1), PC + 1),
                    X86InstructionBytes::new(&[0xFF, 0xD0]).expect("a call"),
                );
                let mut lowerer = lowerer(form);
                lowerer.set_call_helpers(true);
                let exit = function.blocks.last().expect("an exit block");
                lowerer.set_native_exits(HashMap::from([(exit.id, exit.guest_pc)]));
                let result = lowerer
                    .lower_function(&function)
                    .unwrap_or_else(|error| panic!("{form:?} {target:?}: {error:?}"));
                let code = lowerer.finalize().expect("finalize");
                let exec = ExecMem::new(&code).expect("executable memory");
                for returns in [true, false] {
                    let context = format!("{form:?} {target:?} returns={returns}");
                    let mut callee = Callee {
                        target: 0,
                        return_pc: 0,
                        call_pc: 0,
                        gpr: [0; 32],
                        rflags: 0,
                        retired: 0,
                        returns,
                    };
                    let mut state = state();
                    state.call_fn = call_helper as usize as u64;
                    state.ctx = (&mut callee as *mut Callee) as u64;
                    let mut before = state.gpr;
                    before[8] = before[8].wrapping_add(1);
                    let expected_target = match &target {
                        CallTarget::GuestAddr(address) => *address,
                        CallTarget::Indirect(register) => before[index_of(*register)],
                        _ => unreachable!("a direct or register call"),
                    };
                    exec.run(result.entry_offset, &mut state);

                    assert_eq!(callee.gpr, before, "{context}");
                    assert_eq!(callee.target, expected_target, "{context}");
                    assert_eq!(
                        (callee.call_pc, callee.return_pc),
                        (PC + 1, PC + 3),
                        "{context}"
                    );
                    assert_eq!(callee.rflags & STATUS, STATUS, "{context}");
                    // The helper counts the CALL itself.
                    assert_eq!(callee.retired, 1, "{context}");

                    let mut after: [u64; 32] =
                        std::array::from_fn(|index| !before[index] ^ index as u64);
                    let (exit_pc, retired) = if returns {
                        after[9] = after[9].wrapping_add(1);
                        (PC + 5, 3)
                    } else {
                        (0x1234_5678_9ABC, 1)
                    };
                    assert_eq!(state.gpr, after, "{context}");
                    assert_eq!(state.exit_pc, exit_pc, "{context}");
                    assert_eq!(state.retired_count, retired, "{context}");
                    assert_eq!(state.rflags & (STATUS | 0x400), 0x401, "{context}");
                }
            }
        }
    }
}
