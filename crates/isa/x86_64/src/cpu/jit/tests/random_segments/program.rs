//! The random programs of [`super`]: which code segments they have and how the
//! code of one segment enters another one.

use super::super::census::differential::Random;
use super::super::census::machine::{Machine, Mode};
use super::super::random_programs::{Item, Pool, below, pick};
use crate::flags;
use vm_memory::{Bytes, GuestAddress};

/// Code segments of a program. The first one holds the main loop. Code of a
/// segment enters only segments with a higher number, so that programs end.
pub(super) const NODES: usize = 8;

/// What a code segment contains and at which privilege level it runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Level {
    Kernel,
    /// Conforming code, which runs at the level of its caller.
    Conforming,
    User,
    Virtual,
    /// Real-mode code. In a protected-mode program, a call enters it through
    /// 16-bit code that clears CR0.PE.
    Real,
}

/// What a caller has pushed, with 32-bit slots or with 16-bit ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Frame {
    /// CS and IP.
    Far(bool),
    /// FLAGS, CS and IP.
    Interrupt(bool),
    /// Nothing. The code ends with a software interrupt.
    Leave,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Way {
    /// CALL with an immediate far pointer.
    Call,
    /// CALL with a far pointer in memory.
    CallMemory,
    /// PUSH CS, PUSH of the return address and a far JMP.
    PushJump,
    /// CALL of a call gate.
    Gate,
    /// INT n.
    Interrupt,
    /// PUSHF and a far CALL.
    FlagsCall,
    /// PUSHF, PUSH CS, PUSH of the return address and a far JMP.
    FlagsPushJump,
    /// IRETD or RETF to an outer level or to virtual-8086 mode.
    Launch(bool),
}

/// What precedes a transfer, so that it runs in an interrupt shadow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Shadow {
    None,
    /// STI. A shadow starts if IF is clear.
    Interrupts,
    /// PUSH SS; POP SS
    Stack,
}

#[derive(Clone, Debug)]
pub(super) enum Part {
    Item(Item),
    /// Instructions of the system, which leave no flag undefined.
    Bytes(Vec<u8>),
    /// The part only runs in passes with one of these bits in their number, or
    /// in the other ones.
    Skip(u8, bool, Box<Part>),
    Loop(u8, Vec<Part>),
    /// A near CALL of a function that follows, through a register or directly,
    /// and with 32-bit or 16-bit operands.
    Local(Vec<Part>, bool, bool),
    /// Store AL or AX to the immediate operand with this number.
    Patch(bool, usize),
    /// SYSENTER with a return frame at ECX, which the handler uses.
    FastCall(Shadow),
    /// Enter another segment. `alias` selects the CS with another base.
    Transfer {
        callee: usize,
        way: Way,
        alias: bool,
        shadow: Shadow,
    },
}

impl Part {
    /// Whether the part contains an offset in its segment as a number, so that
    /// it works with one base only.
    fn has_offset(&self) -> bool {
        match self {
            Self::Skip(.., part) => part.has_offset(),
            Self::Loop(_, parts) => parts.iter().any(Self::has_offset),
            Self::Local(parts, is_indirect, _) => {
                *is_indirect || parts.iter().any(Self::has_offset)
            }
            Self::Transfer { way, .. } => {
                matches!(way, Way::PushJump | Way::FlagsPushJump | Way::Launch(_))
            }
            Self::FastCall(_) => true,
            Self::Item(_) | Self::Bytes(_) | Self::Patch(..) => false,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Node {
    pub(super) level: Level,
    /// Whether the segment holds 32-bit code.
    pub(super) wide: bool,
    pub(super) frame: Frame,
    /// Distance between the base of the segment and the code.
    pub(super) offset: u64,
    /// Bytes behind the start of the code that belong to the segment, or all.
    pub(super) limit: Option<u32>,
    /// Slots of parameters that the return releases.
    pub(super) parameters: u16,
    /// Selector of the data segment, and the one of the stack at CPL 0.
    pub(super) data: u16,
    pub(super) stack: Option<u16>,
    /// Whether the gates are trap gates.
    pub(super) is_trap: bool,
    /// In front of the return.
    pub(super) shadow: Shadow,
    pub(super) parts: Vec<Part>,
}

#[derive(Clone, Debug)]
pub(super) struct Program {
    /// Whether the program never leaves real mode.
    pub(super) is_real: bool,
    pub(super) nodes: Vec<Node>,
    pub(super) passes: u32,
    pub(super) flags: u32,
    /// EFLAGS and stack selector of code at an outer level.
    pub(super) outer_flags: u32,
    pub(super) outer_stack: u16,
    pub(super) state: u64,
}

// Linear addresses. The low 64 KiB hold everything that 16-bit code can reach.
pub(super) const VECTORS: u64 = 0x2000;
pub(super) const HANDLERS: u64 = 0x4000;
pub(super) const GDT: u64 = 0x5000;
pub(super) const IDT: u64 = 0x5800;
pub(super) const TSS: u64 = 0x6000;
pub(super) const POINTERS: u64 = 0x8800;
pub(super) const COUNTER: u64 = 0x8C00;
pub(super) const FAULTS: u64 = 0x8C04;
pub(super) const INTERRUPTS: u64 = 0x8C08;
pub(super) const MXCSR: u64 = 0x8C0C;
pub(super) const PROTECTED_IDTR: u64 = 0x8C10;
pub(super) const REAL_IDTR: u64 = 0x8C18;
/// Pointer operands of LSS and LDS.
const SCRATCH: u64 = 0x8C20;
const LOOPS: u64 = 0x8D00;
pub(super) const DATA: u64 = 0x9000;
pub(super) const WIDE_DATA: u64 = 0x20_0000;
const CODE: u64 = 0xB000;
const CODE_SIZE: u64 = 0x400;
pub(super) const STACK: u64 = 0xF000;
/// End of the outer stack of the segment with number 0.
const OUTER_STACK: u64 = 0x7000;
const OUTER_STACK_SIZE: u64 = 0x200;

pub(super) const FLAT_CODE: u16 = 0x08;
pub(super) const FLAT_DATA: u16 = 0x10;
const NARROW_STACK: u16 = 0x18;
const USER_DATA: u16 = 0x23;
const USER_NARROW_STACK: u16 = 0x2B;
pub(super) const TASK: u16 = 0x30;
const READ_ONLY: u16 = 0x3B;
const BASED: u16 = 0x43;
const EXPAND_DOWN: u16 = 0x4B;
const ABSENT: u16 = 0x50;
/// First descriptors of the segments, of their call gates and of the segments
/// with another base.
const SEGMENTS: u64 = 16;
const GATES: u64 = 32;
const ALIASES: u64 = 48;
pub(super) const GDT_LIMIT: u16 = 8 * 64 - 1;
/// Interrupt vectors that the code of an outer level uses at its end.
pub(super) const LEAVE_VIRTUAL: u8 = 0x2E;
pub(super) const LEAVE_USER: u8 = 0x2F;
pub(super) const FIRST_VECTOR: u8 = 0x30;
pub(super) const INTERRUPT: u8 = 0x40;

const PORT: u32 = 0x3F8;
const SS: u8 = 0x36;

/// Linear address of the code of a segment.
pub(super) fn address(node: usize) -> u64 {
    // The main loop has twice the space.
    CODE + if node == 0 {
        0
    } else {
        (node as u64 + 1) * CODE_SIZE
    }
}

fn descriptor(base: u64, limit: u32, access: u8, wide: bool) -> u64 {
    let (limit, granular) = if limit > 0xF_FFFF {
        (limit >> 12, 1)
    } else {
        (limit, 0)
    };
    u64::from(limit & 0xFFFF)
        | (base & 0xFF_FFFF) << 16
        | u64::from(access) << 40
        | u64::from(limit >> 16) << 48
        | u64::from(wide) << 54
        | granular << 55
        | (base >> 24 & 0xFF) << 56
}

/// Descriptor of a gate of `kind` without its DPL.
pub(super) fn gate(selector: u64, offset: u64, kind: u64, dpl: u64, count: u64) -> u64 {
    offset & 0xFFFF
        | selector << 16
        | count << 32
        | kind << 40
        | dpl << 45
        | 1 << 47
        | (offset >> 16) << 48
}

impl Node {
    pub(super) fn base(&self, index: usize) -> u64 {
        address(index) - self.offset
    }

    fn alias_base(&self, index: usize) -> u64 {
        self.base(index) - 0x10
    }

    /// CS and IP of the first instruction.
    fn entry(&self, program: &Program, index: usize, alias: bool) -> (u16, u64) {
        let (first, base) = if alias {
            (ALIASES, self.alias_base(index))
        } else {
            (SEGMENTS, self.base(index))
        };
        let selector = if program.is_real || self.level == Level::Virtual {
            (base >> 4) as u16
        } else {
            let level = if self.level == Level::User { 3 } else { 0 };
            (first + index as u64) as u16 * 8 | level
        };
        (selector, address(index) - base)
    }
}

/// Machine code of a program.
#[derive(Default)]
pub(super) struct Image {
    /// Linear addresses and bytes.
    pub(super) parts: Vec<(u64, Vec<u8>)>,
    pub(super) descriptors: Vec<(u64, u64)>,
    /// Addresses behind instructions that leave flags undefined.
    pub(super) undefined: Vec<u64>,
    /// Addresses of the immediate operands that stores replace.
    patched: Vec<u64>,
    /// CS and IP of the end of the main loop.
    pub(super) next: (u16, u64),
    /// CS, IP and vector of the segments that INT n enters in real mode.
    pub(super) vectors: Vec<(u8, u16, u64)>,
}

struct Writer<'a> {
    program: &'a Program,
    image: &'a mut Image,
    index: usize,
    code: Vec<u8>,
    /// Immediate operands of all segments, from the pass before.
    targets: &'a [u64],
    loops: u64,
}

impl Writer<'_> {
    fn node(&self) -> &Node {
        &self.program.nodes[self.index]
    }

    fn wide(&self) -> bool {
        self.node().wide
    }

    fn linear(&self) -> u64 {
        address(self.index) + self.code.len() as u64
    }

    /// Offset of the next byte in its segment.
    fn offset(&self) -> u64 {
        self.linear() - self.node().base(self.index)
    }

    fn raw(&mut self, bytes: &[u8]) {
        self.code.extend(bytes);
    }

    /// An instruction with operands of 32 bits or of 16 bits.
    fn sized(&mut self, wide: bool, bytes: &[u8]) {
        if wide != self.wide() {
            self.raw(&[0x66]);
        }
        self.raw(bytes);
    }

    fn number(&mut self, wide: bool, value: u64) {
        let len = if wide { 4 } else { 2 };
        self.raw(&value.to_le_bytes()[..len]);
    }

    /// An instruction with the operand `SS:[address]`.
    fn absolute(&mut self, wide: bool, opcode: &[u8], field: u8, address: u64) {
        self.raw(&[SS]);
        self.sized(wide, opcode);
        let form = if self.wide() { 5 } else { 6 };
        self.raw(&[field << 3 | form]);
        self.number(self.wide(), address);
    }

    fn push(&mut self, wide: bool, value: u64) {
        self.sized(wide, &[0x68]);
        self.number(wide, value);
    }

    /// Append `opcode` and an empty relative target. Returns its place.
    fn branch(&mut self, opcode: &[u8]) -> usize {
        self.raw(opcode);
        self.number(self.wide(), 0);
        self.code.len()
    }

    /// Let the branch with its end at `place` lead here.
    fn resolve(&mut self, place: usize) {
        self.lead(place, self.code.len());
    }

    fn lead(&mut self, place: usize, target: usize) {
        let len = if self.wide() { 4 } else { 2 };
        let distance = target as i64 - place as i64;
        self.code[place - len..place].copy_from_slice(&distance.to_le_bytes()[..len]);
    }

    /// PUSH of an offset that [`Self::resolve_offset`] replaces.
    fn push_offset(&mut self, wide: bool) -> (usize, bool) {
        self.push(wide, 0);
        (self.code.len(), wide)
    }

    fn resolve_offset(&mut self, (place, wide): (usize, bool)) {
        let len = if wide { 4 } else { 2 };
        let offset = self.offset().to_le_bytes();
        self.code[place - len..place].copy_from_slice(&offset[..len]);
    }

    /// Load the data segments and the pointers.
    fn load_pointers(&mut self) {
        let is_flat = matches!(self.node().level, Level::Real | Level::Virtual);
        let selector = if is_flat { 0 } else { self.node().data };
        for pop in [0x1F, 0x07] {
            self.push(self.wide(), selector.into());
            self.raw(&[pop]);
        }
        let data = if self.wide() { WIDE_DATA } else { DATA };
        for (register, offset) in [(3, 0), (6, 0x100), (7, 0x400)] {
            self.sized(true, &[0xB8 | register]);
            self.number(true, data + offset);
        }
        self.raw(&[0xFC]); // CLD
    }

    fn load_stack(&mut self, selector: u16) {
        self.sized(false, &[0xB8]);
        self.number(false, selector.into());
        self.raw(&[0x8E, 0xD0, 0x90]);
    }

    /// Change CR0.PE and go on behind a far JMP to `selector`.
    fn switch_mode(&mut self, idtr: u64, operation: [u8; 2], selector: u16) {
        self.raw(&[0xFA]); // CLI
        self.absolute(self.wide(), &[0x0F, 0x01], 3, idtr); // LIDT
        self.raw(&[0x0F, 0x20, 0xC0]); // MOV EAX, CR0
        self.raw(&operation);
        self.raw(&[0x0F, 0x22, 0xC0]); // MOV CR0, EAX
        self.raw(&[0xEA]);
        let target = self.offset() + 4;
        self.number(false, target);
        self.number(false, selector.into());
    }

    fn enter(&mut self) {
        let node = self.node();
        let (level, stack, base) = (node.level, node.stack, node.base(self.index));
        if level == Level::Real && !self.program.is_real {
            self.switch_mode(REAL_IDTR, [0x24, 0xFE], (base >> 4) as u16);
            self.load_stack(0);
            self.raw(&[0xFB]); // STI
        }
        if let (Level::Kernel, Some(selector)) = (level, stack) {
            self.load_stack(selector);
        }
        self.load_pointers();
    }

    fn leave(&mut self) {
        let node = self.node();
        let released = node.parameters;
        let (level, frame) = (node.level, node.frame);
        if level == Level::Real && !self.program.is_real {
            let selector = (SEGMENTS as u16 + self.index as u16) * 8;
            self.switch_mode(PROTECTED_IDTR, [0x0C, 1], selector);
            self.load_stack(FLAT_DATA);
            self.raw(&[0xFB]); // STI
        }
        self.shadow(self.node().shadow);
        match frame {
            Frame::Far(wide) if released == 0 => self.sized(wide, &[0xCB]),
            Frame::Far(wide) => {
                self.sized(wide, &[0xCA]);
                let size = if wide { 4 } else { 2 };
                self.number(false, u64::from(released) * size);
            }
            Frame::Interrupt(wide) => self.sized(wide, &[0xCF]),
            Frame::Leave if level == Level::Virtual => self.raw(&[0xCD, LEAVE_VIRTUAL]),
            Frame::Leave => self.raw(&[0xCD, LEAVE_USER]),
        }
        self.raw(&[0x0F, 0x0B]); // UD2
    }

    fn part(&mut self, part: &Part) {
        match part {
            Part::Item(Item::Instruction(bytes, has_undefined)) => {
                self.raw(bytes);
                if *has_undefined {
                    self.image.undefined.push(self.linear());
                    self.raw(&[0x39, 0xD1]); // CMP ECX, EDX
                }
            }
            Part::Item(Item::Patched(value)) => {
                self.raw(&[0x05]); // ADD EAX, immediate
                self.image.patched.push(self.linear());
                self.number(self.wide(), (*value).into());
            }
            Part::Item(Item::Call | Item::Patch(_)) => unreachable!("not part of these programs"),
            Part::Bytes(bytes) => self.raw(bytes),
            Part::Skip(mask, is_inverse, part) => {
                self.absolute(self.wide(), &[0xF6], 0, COUNTER); // TEST
                self.raw(&[*mask]);
                let over = self.branch(&[0x0F, 0x84 | u8::from(*is_inverse)]);
                self.part(part);
                self.resolve(over);
            }
            Part::Loop(count, parts) => {
                let counter = LOOPS + 0x20 * self.index as u64 + self.loops % 0x20;
                self.loops += 1;
                self.absolute(self.wide(), &[0xC6], 0, counter); // MOV
                self.raw(&[*count]);
                let start = self.code.len();
                for part in parts {
                    self.part(part);
                }
                self.absolute(self.wide(), &[0xFE], 1, counter); // DEC
                let back = self.branch(&[0x0F, 0x85]);
                self.lead(back, start);
            }
            Part::Local(parts, is_indirect, wide) => self.local_call(parts, *is_indirect, *wide),
            Part::Patch(is_byte, number) => {
                let target = match self.targets.len() {
                    0 => DATA,
                    count => self.targets[number % count],
                };
                self.absolute(false, &[0x89 - u8::from(*is_byte)], 0, target);
            }
            Part::FastCall(shadow) => {
                self.sized(true, &[0x0E]); // PUSH CS
                let back = self.push_offset(true);
                self.sized(true, &[0x89, 0xE1]); // MOV ECX, ESP
                self.shadow(*shadow);
                self.raw(&[0x0F, 0x34]);
                self.resolve_offset(back);
            }
            Part::Transfer {
                callee,
                way,
                alias,
                shadow,
            } => {
                self.transfer(*callee, *way, *alias, *shadow);
                self.load_pointers();
            }
        }
    }

    fn shadow(&mut self, shadow: Shadow) {
        match shadow {
            Shadow::None => {}
            Shadow::Interrupts => self.raw(&[0xFB]),
            Shadow::Stack => self.raw(&[0x16, 0x17]),
        }
    }

    fn local_call(&mut self, parts: &[Part], is_indirect: bool, wide: bool) {
        let wide = if is_indirect { wide } else { self.wide() };
        let call = if is_indirect {
            // MOV EAX, function; CALL EAX
            self.sized(wide, &[0xB8]);
            self.number(wide, 0);
            let place = self.code.len();
            self.sized(wide, &[0xFF, 0xD0]);
            Err((place, wide))
        } else {
            Ok(self.branch(&[0xE8]))
        };
        let over = self.branch(&[0xE9]);
        match call {
            Ok(place) => self.resolve(place),
            Err(place) => self.resolve_offset(place),
        }
        for part in parts {
            self.part(part);
        }
        self.sized(wide, &[0xC3]);
        self.resolve(over);
    }

    fn far(&mut self, opcode: u8, wide: bool, (selector, offset): (u16, u64)) {
        self.sized(wide, &[opcode]);
        self.number(wide, offset);
        self.number(false, selector.into());
    }

    fn transfer(&mut self, callee: usize, way: Way, alias: bool, shadow: Shadow) {
        let program = self.program;
        let node = &program.nodes[callee];
        let entry = node.entry(program, callee, alias);
        let wide = match node.frame {
            Frame::Far(wide) | Frame::Interrupt(wide) => wide,
            Frame::Leave => true,
        };
        for value in 0..node.parameters {
            self.push(wide, 0x1234 + u64::from(value));
        }
        match way {
            Way::Call => {
                self.shadow(shadow);
                self.far(0x9A, wide, entry);
            }
            Way::CallMemory => {
                let pointer = POINTERS + 8 * (self.index * NODES + callee) as u64;
                let mut bytes = entry.1.to_le_bytes()[..if wide { 4 } else { 2 }].to_vec();
                bytes.extend(entry.0.to_le_bytes());
                self.image.parts.push((pointer, bytes));
                self.shadow(shadow);
                self.absolute(wide, &[0xFF], 3, pointer);
            }
            Way::PushJump | Way::FlagsPushJump => {
                if way == Way::FlagsPushJump {
                    self.sized(wide, &[0x9C]);
                }
                self.sized(wide, &[0x0E]);
                let back = self.push_offset(wide);
                self.shadow(shadow);
                self.far(0xEA, wide, entry);
                self.resolve_offset(back);
            }
            Way::Gate => {
                let selector = (GATES as u16 + callee as u16) * 8 | 3;
                self.shadow(shadow);
                self.far(0x9A, self.wide(), (selector, 0x7777));
            }
            Way::Interrupt => {
                self.shadow(shadow);
                self.raw(&[0xCD, FIRST_VECTOR + callee as u8]);
            }
            Way::FlagsCall => {
                self.sized(wide, &[0x9C]);
                self.shadow(shadow);
                self.far(0x9A, wide, entry);
            }
            Way::Launch(has_flags) => self.launch(callee, entry, has_flags, shadow),
        }
    }

    /// Enter code of an outer level. It comes back through the stack of the TSS,
    /// where the handler finds CS and EIP.
    fn launch(
        &mut self,
        callee: usize,
        (selector, offset): (u16, u64),
        has_flags: bool,
        shadow: Shadow,
    ) {
        const KERNEL_STACK: u64 = TSS + 4;
        let program = self.program;
        let is_virtual = program.nodes[callee].level == Level::Virtual;
        self.absolute(true, &[0xFF], 6, KERNEL_STACK); // PUSH
        self.sized(true, &[0x0E]); // PUSH CS
        let back = self.push_offset(true);
        self.absolute(true, &[0x89], 4, KERNEL_STACK); // MOV [], ESP
        if is_virtual {
            // GS, FS, DS and ES.
            for data in [0x900, 0x10, 0, 0] {
                self.push(true, data);
            }
        }
        let stack = if is_virtual { 0 } else { program.outer_stack };
        self.push(true, stack.into());
        self.push(true, OUTER_STACK + OUTER_STACK_SIZE * (callee as u64 + 1));
        if has_flags {
            let mode = if is_virtual { flags::bits::VM } else { 0 };
            self.push(true, u64::from(program.outer_flags) | mode);
        }
        self.push(true, selector.into());
        self.push(true, offset);
        self.shadow(shadow);
        self.sized(true, &[if has_flags { 0xCF } else { 0xCB }]);
        self.resolve_offset(back);
        self.absolute(true, &[0x8F], 0, KERNEL_STACK); // POP
    }
}

impl Program {
    pub(super) fn assemble(&self) -> Image {
        let first = self.emit(&[]);
        self.emit(&first.patched)
    }

    fn emit(&self, targets: &[u64]) -> Image {
        let mut image = Image::default();
        for index in 0..self.nodes.len() {
            let mut writer = Writer {
                program: self,
                image: &mut image,
                index,
                code: Vec::new(),
                targets,
                loops: 0,
            };
            writer.enter();
            for part in &self.nodes[index].parts {
                writer.part(part);
            }
            if index == 0 {
                let selector = self.nodes[0].entry(self, 0, false).0;
                writer.image.next = (selector, writer.offset());
                writer.absolute(true, &[0xFF], 1, COUNTER); // DEC
                let back = writer.branch(&[0x0F, 0x85]);
                writer.lead(back, 0);
                writer.raw(&[0xF4]);
            } else {
                writer.leave();
            }
            let code = writer.code;
            let space = CODE_SIZE * if index == 0 { 2 } else { 1 };
            assert!(code.len() < space as usize, "{index}: {}", code.len());
            image.parts.push((address(index), code));
        }
        self.describe(&mut image);
        image
    }

    fn describe(&self, image: &mut Image) {
        if self.is_real {
            for (index, node) in self.nodes.iter().enumerate() {
                let (selector, offset) = node.entry(self, index, false);
                let vector = FIRST_VECTOR + index as u8;
                image.vectors.push((vector, selector, offset));
            }
            return;
        }
        let data = [
            (FLAT_CODE, descriptor(0, u32::MAX, 0x9B, true)),
            (FLAT_DATA, descriptor(0, u32::MAX, 0x93, true)),
            (NARROW_STACK, descriptor(0, 0xF_FFFF, 0x92, false)),
            (USER_DATA, descriptor(0, u32::MAX, 0xF2, true)),
            (USER_NARROW_STACK, descriptor(0, 0xF_FFFF, 0xF3, false)),
            (TASK, descriptor(TSS, 0x67, 0x8B, false)),
            (READ_ONLY, descriptor(0, u32::MAX, 0xF0, true)),
            (BASED, descriptor(DATA, 0xFFE, 0xF2, true)),
            (EXPAND_DOWN, descriptor(DATA, 0x1FF, 0xF6, false)),
            (ABSENT, descriptor(0, u32::MAX, 0x13, true)),
        ];
        for (selector, value) in data {
            image
                .descriptors
                .push((GDT + u64::from(selector & !7), value));
        }
        for (index, node) in self.nodes.iter().enumerate() {
            let number = index as u64;
            let level: u8 = match node.level {
                Level::User => 0x60,
                Level::Conforming => 0x04,
                Level::Kernel | Level::Virtual | Level::Real => 0,
            };
            // The first load sets the accessed bit of every other descriptor.
            let access = 0x9A | level | index as u8 & 1;
            for (first, base) in [
                (SEGMENTS, node.base(index)),
                (ALIASES, node.alias_base(index)),
            ] {
                let start = (address(index) - base) as u32;
                let limit = node.limit.map_or(0xFFFF, |limit| start + limit);
                let value = descriptor(base, limit, access, node.wide);
                image.descriptors.push((GDT + (first + number) * 8, value));
            }
            let (selector, offset) = node.entry(self, index, false);
            let selector = u64::from(selector);
            let (wide, is_far) = match node.frame {
                Frame::Far(wide) => (wide, true),
                Frame::Interrupt(wide) => (wide, false),
                Frame::Leave => continue,
            };
            let size = u64::from(wide) << 3;
            let (place, kind) = if is_far {
                (GDT + (GATES + number) * 8, 4 | size)
            } else {
                let vector = u64::from(FIRST_VECTOR) + number;
                (IDT + vector * 8, 6 | size | u64::from(node.is_trap))
            };
            let count = if is_far { node.parameters.into() } else { 0 };
            let value = gate(selector, offset, kind, 3, count);
            image.descriptors.push((place, value));
        }
    }
}

/// Instructions of one execution mode that keep the stack.
struct Source {
    pool: Pool,
    scout: Machine,
}

impl Source {
    fn new(mode: Mode) -> Self {
        Self {
            pool: Pool::of_mode(mode, 0),
            scout: Machine::new(mode),
        }
    }

    fn instruction(&mut self) -> Part {
        loop {
            let item = self.pool.instruction();
            if let Item::Instruction(bytes, _) = &item
                && self.is_contained(bytes)
            {
                return Part::Item(item);
            }
        }
    }

    /// Whether the instructions keep ESP and store to the operand data only, also
    /// if the other registers do not contain addresses.
    fn is_contained(&mut self, bytes: &[u8]) -> bool {
        // LAR and LSL change ESP only with a valid selector.
        let queries_to_stack = bytes
            .windows(3)
            .any(|code| matches!(code, [0x0F, 2 | 3, modrm] if modrm >> 3 & 7 == 4));
        // CMOVcc depends on the flags, and AND and OR on the bits of ESP.
        !queries_to_stack
            && [(0, 0x18), (0x8D5, 0x1EC)]
                .into_iter()
                .all(|(flags, depth)| self.is_contained_with(bytes, flags, depth))
    }

    fn is_contained_with(&mut self, bytes: &[u8], flags: u64, depth: u64) -> bool {
        const OTHERS: [u8; 4] = [0, 1, 2, 5];
        let scout = &mut self.scout;
        let pc = scout.load(bytes);
        scout.cpu.regs.rflags |= flags;
        scout.cpu.regs.rsp -= depth;
        let stack = scout.cpu.regs.rsp;
        // POP ESP of a zero could leave it unchanged.
        let words = [0x1357_2469u32; 4].map(u32::to_le_bytes);
        let address = GuestAddress(stack);
        scout
            .memory
            .write_slice(words.as_flattened(), address)
            .unwrap();
        for register in OTHERS {
            scout.cpu.set_reg(register, 0xFF01_F7F8, 8);
        }
        let windows: &[(u64, usize)] = if scout.mode.is_16_bit() {
            // Up to the operand data without the code, and behind it.
            &[(0, 0x4000), (0x8000, 0x1000), (0xA000, 0x6000)]
        } else {
            &[(0x2F_FE00, 0x400)]
        };
        let read = |scout: &Machine| {
            let mut content = Vec::new();
            for &(address, len) in windows {
                let start = content.len();
                content.resize(start + len, 0);
                let address = GuestAddress(address);
                let part = &mut content[start..];
                scout.memory.read_slice(part, address).unwrap();
            }
            content
        };
        let before = read(scout);
        let end = pc + bytes.len() as u64;
        for _ in 0..bytes.len() {
            if scout.cpu.regs.rip >= end {
                break;
            }
            let result = scout.cpu.step();
            scout.cpu.drain_smc();
            if !matches!(result, Ok(None)) {
                return false;
            }
        }
        scout.cpu.regs.rip == end && scout.cpu.regs.rsp == stack && read(scout) == before
    }
}

pub(super) struct Generator {
    /// 32-bit code, 16-bit code and code of virtual-8086 mode.
    sources: [Source; 3],
    random: Random,
}

impl Generator {
    pub(super) fn new() -> Self {
        let modes = [Mode::Protected32, Mode::Real16, Mode::Virtual8086];
        Self {
            sources: modes.map(Source::new),
            random: Random(0),
        }
    }

    fn chance(&mut self, count: usize) -> bool {
        below(&mut self.random, count) == 0
    }

    fn pick<T: Copy>(&mut self, choices: &[T]) -> T {
        pick(&mut self.random, choices)
    }

    pub(super) fn program(&mut self, is_real: bool, seed: u64) -> Program {
        self.random = Random(seed);
        let is_common = self.chance(2);
        for source in &mut self.sources {
            source.pool.restart(self.random.next());
            source.pool.common = is_common;
        }
        let mut program = Program {
            is_real,
            nodes: (0..NODES).map(|index| self.node(is_real, index)).collect(),
            passes: self.pick(&[20, 300, 1200]),
            flags: self.pick(&[0x202, 0x202, 2, 0x3202, 0x3002]),
            outer_flags: self.pick(&[0x3202, 0x3202, 0x3002, 0x202, 0x3646]),
            outer_stack: self.pick(&[USER_DATA, USER_NARROW_STACK]),
            state: self.random.next(),
        };
        for index in (0..NODES).rev() {
            let count = 2 + below(&mut self.random, if index == 0 { 9 } else { 6 });
            let mut parts = self.parts(&program, index, 0, count);
            if index == 0 {
                // The main loop enters most segments.
                for callee in 1..NODES {
                    let transfer = self.transfer_to(&program, index, callee);
                    if let Some(transfer) = transfer.filter(|_| !self.chance(3)) {
                        parts.push(transfer);
                    }
                }
            }
            program.nodes[index].parts = parts;
        }
        program
    }

    /// A segment without its code.
    fn node(&mut self, is_real: bool, index: usize) -> Node {
        let level = match below(&mut self.random, 12) {
            _ if is_real => Level::Real,
            _ if index == 0 => Level::Kernel,
            0..=4 => Level::Kernel,
            5 => Level::Conforming,
            6..=8 => Level::User,
            9 | 10 => Level::Virtual,
            _ => Level::Real,
        };
        let is_narrow = matches!(level, Level::Real | Level::Virtual);
        let wide = !is_narrow && self.chance(2);
        let size = self.chance(2);
        let frame = match level {
            Level::Virtual => Frame::Leave,
            Level::User if !self.chance(3) => Frame::Leave,
            Level::Real if !is_real => Frame::Far(size),
            _ if self.chance(2) => Frame::Interrupt(size),
            _ => Frame::Far(size),
        };
        let offset = if self.chance(4) && !is_narrow {
            // A flat segment.
            address(index) - 0x10
        } else {
            self.pick(&[0, 0, 0x10, 0x100, 0x1230])
        };
        let has_parameters = matches!(frame, Frame::Far(_)) && self.chance(4);
        let limit = if self.chance(24) && index != 0 && !is_narrow {
            Some(0x20 + below(&mut self.random, 0x80) as u32)
        } else {
            None
        };
        Node {
            level,
            wide,
            frame,
            offset,
            limit,
            parameters: u16::from(has_parameters) * self.pick(&[1, 2, 5]),
            data: self.pick(&[USER_DATA, USER_DATA, USER_NARROW_STACK]),
            stack: self.pick(&[None, Some(FLAT_DATA), Some(NARROW_STACK)]),
            is_trap: self.chance(2),
            shadow: self.shadow(level),
            parts: Vec::new(),
        }
    }

    /// Code of a user seldom has the right to change IF.
    fn shadow(&mut self, level: Level) -> Shadow {
        let is_kernel = matches!(level, Level::Kernel | Level::Real);
        match below(&mut self.random, 8) {
            0 => Shadow::Stack,
            1 | 2 if is_kernel => Shadow::Interrupts,
            3 if self.chance(8) => Shadow::Interrupts,
            _ => Shadow::None,
        }
    }

    fn parts(&mut self, program: &Program, index: usize, depth: usize, count: usize) -> Vec<Part> {
        (0..count)
            .map(|_| self.part(program, index, depth))
            .collect()
    }

    fn part(&mut self, program: &Program, index: usize, depth: usize) -> Part {
        let node = &program.nodes[index];
        let is_protected = !matches!(node.level, Level::Real | Level::Virtual);
        match below(&mut self.random, 24) {
            0 | 1 => Part::Bytes(self.stack_item(node)),
            22 => Part::Bytes(self.port_item(node)),
            23 if node.level == Level::Kernel => Part::FastCall(self.shadow(node.level)),
            // Many of these fault, which ends the pass.
            2 => {
                let part = Box::new(Part::Bytes(self.segment_item(node)));
                Part::Skip(self.pick(&[1, 2, 4]), self.chance(2), part)
            }
            3 => Part::Bytes(self.segment_item(node)),
            4 => Part::Bytes(self.flags_item(node)),
            5 if self.chance(3) => Part::Bytes(self.mxcsr_item(node)),
            5 if is_protected => Part::Bytes(self.query_item(node)),
            6 if depth == 0 => {
                let count = 1 + below(&mut self.random, 3);
                let parts = self.parts(program, index, 1, count);
                Part::Loop(self.pick(&[2, 3, 9]), parts)
            }
            7 if depth == 0 => {
                let count = 1 + below(&mut self.random, 2);
                let parts = self.parts(program, index, 1, count);
                Part::Local(parts, self.chance(2), self.chance(2))
            }
            8 | 9 if depth < 2 => {
                let part = self.part(program, index, depth + 1);
                let mask = self.pick(&[1, 2, 4, 6]);
                Part::Skip(mask, self.chance(2), Box::new(part))
            }
            10 => Part::Item(Item::Patched(self.random.next() as u32)),
            11 => Part::Patch(self.chance(2), below(&mut self.random, 8)),
            12 => {
                let event = self.rare_item(node, program.is_real);
                Part::Skip(0x1F, true, Box::new(Part::Bytes(event)))
            }
            13..=16 if index + 1 < NODES => {
                let callee = index + 1 + below(&mut self.random, NODES - index - 1);
                let transfer = self.transfer_to(program, index, callee);
                transfer.unwrap_or_else(|| self.instruction(node))
            }
            _ => self.instruction(node),
        }
    }

    fn instruction(&mut self, node: &Node) -> Part {
        let source = match node.level {
            Level::Virtual => 2,
            _ if node.wide => 0,
            _ => 1,
        };
        self.sources[source].instruction()
    }

    fn transfer_to(&mut self, program: &Program, index: usize, callee: usize) -> Option<Part> {
        let (from, to) = (&program.nodes[index], &program.nodes[callee]);
        let is_far = matches!(to.frame, Frame::Far(_));
        // Whether the caller can use the selector of the segment itself.
        let is_direct = match to.level {
            _ if program.is_real => true,
            Level::Kernel | Level::Real => from.level == Level::Kernel,
            Level::Conforming => !matches!(from.level, Level::Virtual | Level::Real),
            Level::User => from.level == Level::User && to.frame != Frame::Leave,
            Level::Virtual => false,
        };
        let has_gate = match from.level {
            Level::Virtual => to.level == Level::Kernel && to.frame == Frame::Interrupt(true),
            Level::Real => program.is_real && to.frame == Frame::Interrupt(false),
            _ => to.level != Level::User || from.level == Level::User,
        };
        let mut ways = Vec::new();
        if to.frame == Frame::Leave {
            if from.level == Level::Kernel {
                ways.push(Way::Launch(true));
                if to.level == Level::User {
                    ways.push(Way::Launch(false));
                }
            }
        } else if is_direct && is_far {
            ways.extend([Way::Call, Way::CallMemory, Way::PushJump]);
        } else if is_direct {
            ways.extend([Way::FlagsCall, Way::FlagsPushJump]);
        }
        if has_gate && to.frame != Frame::Leave {
            if !is_far {
                ways.push(Way::Interrupt);
            } else if !program.is_real {
                ways.push(Way::Gate);
            }
        }
        if ways.is_empty() {
            return None;
        }
        let way = self.pick(&ways);
        let has_alias = !matches!(way, Way::Gate | Way::Interrupt)
            && to.limit.is_none()
            // The mode switch of these contains offsets.
            && (to.level != Level::Real || program.is_real)
            && !to.parts.iter().any(Part::has_offset);
        Some(Part::Transfer {
            callee,
            way,
            alias: has_alias && self.chance(2),
            shadow: self.shadow(from.level),
        })
    }

    /// The transfer of an element through a port, some of them in the shadow of
    /// another instruction.
    fn port_item(&mut self, node: &Node) -> Vec<u8> {
        let mut code = Self::prefix(node, true).to_vec();
        code.push(0xBA); // MOV EDX, port
        code.extend(PORT.to_le_bytes());
        match self.shadow(node.level) {
            Shadow::None => {}
            Shadow::Interrupts => code.push(0xFB),
            Shadow::Stack => code.extend([0x16, 0x17]),
        }
        if self.chance(3) {
            code.push(0x66);
        }
        // INS, OUTS, IN and OUT
        code.push(self.pick(&[0x6C, 0x6D, 0x6E, 0x6F, 0xEC, 0xED, 0xEE, 0xEF]));
        code
    }

    /// Prefix of an instruction with operands of 32 bits or of 16 bits.
    fn prefix(node: &Node, wide: bool) -> &'static [u8] {
        if node.wide == wide { &[] } else { &[0x66] }
    }

    fn stack_item(&mut self, node: &Node) -> Vec<u8> {
        let wide = if self.chance(4) {
            !node.wide
        } else {
            node.wide
        };
        let prefix = Self::prefix(node, wide);
        let mut code = Vec::new();
        let random = &mut self.random;
        let emit = |code: &mut Vec<u8>, bytes: &[u8]| {
            code.extend(prefix);
            code.extend(bytes);
        };
        // An instruction with the operand SS:[slot].
        let slot = |code: &mut Vec<u8>, opcode: u8, field: u8| {
            let (form, len) = if node.wide { (0x05, 4) } else { (0x06, 2) };
            code.push(SS);
            emit(code, &[opcode, field << 3 | form]);
            code.extend(&SCRATCH.to_le_bytes()[..len]);
        };
        match below(random, 7) {
            0 => {
                // PUSH of all kinds of registers and POP to some of them.
                let count = 1 + below(random, 5);
                for _ in 0..count {
                    emit(&mut code, &[0x50 | below(random, 8) as u8]);
                }
                for _ in 0..count {
                    emit(&mut code, &[0x58 | pick(random, &[0, 1, 2, 5])]);
                }
            }
            1 => {
                // PUSHA; POP EDI; POP ESI; PUSH EDI; PUSH ESI; POPA
                for opcode in [0x60, 0x5F, 0x5E, 0x57, 0x56, 0x61] {
                    emit(&mut code, &[opcode]);
                }
                // The pointers have changed places.
                emit(&mut code, &[0x87, 0xFE]);
            }
            2 => {
                // ENTER; LEAVE with the operand size of the code
                let size = pick(random, &[0, 2, 0x10, 0x44]);
                code.extend([0xC8, size, 0, below(random, 2) as u8]);
                code.push(0x50 | below(random, 3) as u8);
                code.push(0xC9);
            }
            3 => {
                // PUSH immediate; POP SS:[slot]; PUSH SS:[slot]; POP ECX
                emit(&mut code, &[0x6A, random.next() as u8]);
                slot(&mut code, 0x8F, 0);
                slot(&mut code, 0xFF, 6);
                emit(&mut code, &[0x59]);
            }
            4 => {
                // PUSH of a segment register and POP to a general register
                let push: &[u8] = pick(
                    random,
                    &[
                        &[0x06],
                        &[0x0E],
                        &[0x16],
                        &[0x1E],
                        &[0x0F, 0xA0],
                        &[0x0F, 0xA8],
                    ],
                );
                emit(&mut code, push);
                emit(&mut code, &[0x58 | below(random, 3) as u8]);
            }
            5 => {
                // MOV ECX, count; ADD EDX, ECX; LOOP or LOOPNE
                code.push(0xB9);
                let count = below(random, 20) as u64;
                let len = if node.wide { 4 } else { 2 };
                code.extend(&(count + 1).to_le_bytes()[..len]);
                code.extend([0x01, 0xCA, pick(random, &[0xE2, 0xE0, 0xE1]), 0xFC]);
            }
            _ => {
                // SUB and ADD of the stack pointer around a store
                code.extend([0x83, 0xEC, 0x10]);
                emit(&mut code, &[0x50]);
                emit(&mut code, &[0x5A]);
                code.extend([0x83, 0xC4, 0x10]);
            }
        }
        code
    }

    /// Selectors of data that code of `level` can load.
    fn selector(&mut self, level: Level) -> u16 {
        match level {
            Level::Real | Level::Virtual => self.pick(&[0, 1, 0x10, 0x900, 0x8FF]),
            Level::Kernel if self.chance(3) => {
                let code = 8 * (SEGMENTS as u16 + below(&mut self.random, NODES) as u16);
                self.pick(&[FLAT_DATA, NARROW_STACK, code, code, 0])
            }
            _ if self.chance(16) => self.pick(&[ABSENT, FLAT_DATA, 0, 3, 0x1FB, 0xFFF8]),
            _ => self.pick(&[
                USER_DATA,
                USER_NARROW_STACK,
                BASED,
                BASED,
                EXPAND_DOWN,
                READ_ONLY,
            ]),
        }
    }

    /// Load a segment register, use it, and load DS and ES again.
    fn segment_item(&mut self, node: &Node) -> Vec<u8> {
        let selector = self.selector(node.level);
        // Number of the register, its prefix and PUSH and POP of it.
        let registers: [(u8, u8, &[u8]); 4] = [
            (0, 0x26, &[0x07]),
            (3, 0x3E, &[0x1F]),
            (4, 0x64, &[0x0F, 0xA1]),
            (5, 0x65, &[0x0F, 0xA9]),
        ];
        let (register, segment, pop) = self.pick(&registers);
        let len = if node.wide { 4 } else { 2 };
        let push = |code: &mut Vec<u8>, selector: u16| {
            code.push(0x68);
            code.extend(&u64::from(selector).to_le_bytes()[..len]);
            code.extend(pop);
        };
        let mut code = Vec::new();
        match below(&mut self.random, 3) {
            0 => push(&mut code, selector),
            1 => {
                code.extend(Self::prefix(node, false));
                code.push(0xB8);
                code.extend(selector.to_le_bytes());
                code.extend([0x8E, 0xC0 | register << 3]);
            }
            _ => {
                // MOV WORD SS:[slot + size], selector; LxS EDX, SS:[slot]
                code.push(SS);
                code.extend(Self::prefix(node, false));
                code.extend([0xC7, if node.wide { 0x05 } else { 0x06 }]);
                code.extend(&(SCRATCH + len as u64).to_le_bytes()[..len]);
                code.extend(selector.to_le_bytes());
                code.push(SS);
                match register {
                    0 => code.push(0xC4),
                    3 => code.push(0xC5),
                    _ => code.extend([0x0F, 0xB0 | register]),
                }
                code.push(2 << 3 | if node.wide { 0x05 } else { 0x06 });
                code.extend(&SCRATCH.to_le_bytes()[..len]);
            }
        }
        for _ in 0..1 + below(&mut self.random, 3) {
            let offset = self.pick(&[
                0x100, 0x1FC, 0x200, 0x208, 0x333, 0x7F8, 0x900, 0xFF8, 0xFFB, 0xFFC,
            ]);
            let opcode: &[u8] = self.pick(&[
                &[0x01],       // ADD to memory
                &[0x03],       // ADD from memory
                &[0x89],       // MOV to memory
                &[0x8B],       // MOV from memory
                &[0x8A],       // MOV of a byte
                &[0x0F, 0xB7], // MOVZX
                &[0x3B],       // CMP
                &[0x11],       // ADC to memory
            ]);
            let field = below(&mut self.random, 3) as u8;
            code.push(segment);
            code.extend(opcode);
            code.push(field << 3 | if node.wide { 0x05 } else { 0x06 });
            code.extend(&u64::from(offset as u16).to_le_bytes()[..len]);
        }
        if register < 4 {
            let is_flat = matches!(node.level, Level::Real | Level::Virtual);
            push(&mut code, if is_flat { 0 } else { node.data });
        }
        code
    }

    /// PUSHF, a change of the flags and POPF, or CLI and STI.
    fn flags_item(&mut self, node: &Node) -> Vec<u8> {
        if self.chance(3) {
            let sequences: [&[u8]; 6] = [
                &[0xFA],
                &[0xFB],
                &[0xFA, 0xFB],
                &[0xFB, 0xFA],
                &[0xFB, 0x90],
                &[0x9C, 0xFA, 0x90, 0x9D],
            ];
            return self.pick(&sequences).to_vec();
        }
        let wide = if self.chance(3) {
            !node.wide
        } else {
            node.wide
        };
        let prefix = Self::prefix(node, wide);
        let changes = [
            0,
            flags::bits::IF,
            flags::bits::IF | flags::bits::CF,
            flags::bits::DF | flags::bits::SF | flags::bits::OF,
            flags::bits::ZF | flags::bits::PF | flags::bits::AF,
            flags::bits::IOPL_MASK,
            flags::bits::AC | flags::bits::ID,
            flags::bits::RF | flags::bits::VM | 1 << 15,
        ];
        let change = self.pick(&changes) as u32;
        let mut code = prefix.to_vec();
        code.push(0x9C);
        if !node.wide {
            code.push(0x67);
        }
        code.extend(prefix);
        code.extend([0x81, 0x34, 0x24]); // XOR [ESP], immediate
        code.extend(&change.to_le_bytes()[..if wide { 4 } else { 2 }]);
        code.extend(prefix);
        code.push(0x9D);
        if change & flags::bits::DF as u32 != 0 {
            // The string instructions of the pool stay in their buffers.
            code.push(0xFC);
        }
        code
    }

    /// LDMXCSR with another rounding mode, flush modes and sometimes an exception
    /// that is not masked, and STMXCSR.
    fn mxcsr_item(&mut self, node: &Node) -> Vec<u8> {
        let mut value = self.pick(&[0x1F80, 0x3F80, 0x5FA0, 0x7F80, 0x9FC0, 0x1FBF]);
        if self.chance(6) {
            value &= !self.pick(&[0x80, 0x200, 0x1000, 0x1F80]);
        }
        let (form, len) = if node.wide { (0x05, 4) } else { (0x06, 2) };
        let slot = &SCRATCH.to_le_bytes()[..len];
        let mut code = vec![SS];
        code.extend(Self::prefix(node, true));
        code.extend([0xC7, form]); // MOV
        code.extend(slot);
        code.extend(u32::to_le_bytes(value));
        code.extend([SS, 0x0F, 0xAE, 2 << 3 | form]);
        code.extend(slot);
        if self.chance(2) {
            code.extend([SS, 0x0F, 0xAE, 3 << 3 | form]);
            code.extend(slot);
        }
        code
    }

    /// Look at descriptors and system registers. The kernel also changes
    /// descriptors.
    fn query_item(&mut self, node: &Node) -> Vec<u8> {
        let mut code = Vec::new();
        if node.level == Level::Kernel && self.chance(2) {
            let number = 1 + below(&mut self.random, NODES - 1) as u64;
            let (address, change) = self.pick(&[
                // The present bit, the accessed bit and the limit.
                (GDT + (SEGMENTS + number) * 8 + 5, 0x80),
                (GDT + (SEGMENTS + number) * 8 + 5, 1),
                (GDT + (SEGMENTS + number) * 8 + 6, 1),
                // Trap or interrupt gate.
                (IDT + (u64::from(FIRST_VECTOR) + number) * 8 + 5, 1),
            ]);
            // XOR BYTE SS:[address], change
            code.extend([SS, 0x80, 6 << 3 | if node.wide { 0x05 } else { 0x06 }]);
            code.extend(&address.to_le_bytes()[..if node.wide { 4 } else { 2 }]);
            code.push(change);
            return code;
        }
        if node.level == Level::Kernel && self.chance(3) {
            // LSS ESP, SS:[slot] with the current stack pointer
            let selector = self.pick(&[FLAT_DATA, NARROW_STACK]);
            let (form, len) = if node.wide { (0x05, 4) } else { (0x06, 2) };
            code.extend([SS, 0x89, 4 << 3 | form]);
            code.extend(&SCRATCH.to_le_bytes()[..len]);
            code.push(SS);
            code.extend(Self::prefix(node, false));
            code.extend([0xC7, form]);
            code.extend(&(SCRATCH + len as u64).to_le_bytes()[..len]);
            code.extend(selector.to_le_bytes());
            code.extend([SS, 0x0F, 0xB2, 4 << 3 | form]);
            code.extend(&SCRATCH.to_le_bytes()[..len]);
            return code;
        }
        let segment = 8 * (SEGMENTS as u16 + below(&mut self.random, NODES) as u16);
        let gate = segment + 8 * (GATES - SEGMENTS) as u16;
        let selector = self.pick(&[segment, segment | 3, gate, USER_DATA, TASK, 0, 0xFFF8]);
        // MOV AX, selector
        code.extend(Self::prefix(node, false));
        code.push(0xB8);
        code.extend(selector.to_le_bytes());
        for _ in 0..1 + below(&mut self.random, 3) {
            let query: &[u8] = self.pick(&[
                &[0x0F, 0x02, 0xC8],       // LAR ECX, EAX
                &[0x0F, 0x03, 0xD0],       // LSL EDX, EAX
                &[0x66, 0x0F, 0x03, 0xD0], // LSL with the other size
                &[0x0F, 0x00, 0xE0],       // VERR AX
                &[0x0F, 0x00, 0xE8],       // VERW AX
                &[0x0F, 0x00, 0xC9],       // STR ECX
                &[0x0F, 0x00, 0xC2],       // SLDT EDX
                &[0x0F, 0x01, 0xE1],       // SMSW ECX
                &[0x63, 0xC2],             // ARPL DX, AX
            ]);
            code.extend(query);
        }
        code
    }

    /// Instructions that fault or raise an event.
    fn rare_item(&mut self, node: &Node, is_real: bool) -> Vec<u8> {
        let len = if node.wide { 4 } else { 2 };
        let selector = self.pick(&[0, FLAT_DATA, ABSENT, 0x1FB, 0xFFF8, TASK | 3]);
        let mut code = Vec::new();
        // A far transfer in real mode with one of these would run anything.
        let has_transfers = !is_real && !matches!(node.level, Level::Real | Level::Virtual);
        match below(&mut self.random, if has_transfers { 9 } else { 5 }) {
            0 => code.push(0xCC),
            1 => code.extend([0x0F, 0x0B]),
            // STC; PUSHF; OR [ESP], TF or NT; POPF; NOP
            2 => {
                code.extend([0xF9, 0x9C]);
                if !node.wide {
                    code.push(0x67);
                }
                code.extend([0x81, 0x0C, 0x24]);
                let flag = self.pick(&[flags::bits::TF, flags::bits::NT]);
                code.extend(&flag.to_le_bytes()[..len]);
                code.extend([0x9D, 0x90, 0x90]);
            }
            // MOV AL, 7Fh; ADD AL, AL; INTO
            3 => code.extend([0xB0, 0x7F, 0x00, 0xC0, 0xCE]),
            // XOR ECX, ECX; DIV ECX
            4 => code.extend([0x31, 0xC9, 0xF7, 0xF1]),
            choice @ (5 | 6) => {
                code.push(if choice == 5 { 0x9A } else { 0xEA });
                code.extend(&0x100u32.to_le_bytes()[..len]);
                code.extend(selector.to_le_bytes());
            }
            7 => code.extend([0xCD, self.pick(&[0x41, 0x60, 0xFF, 13])]),
            _ => {
                // PUSH selector; PUSH 100h; RETF
                code.push(0x68);
                code.extend(&u64::from(selector).to_le_bytes()[..len]);
                code.push(0x68);
                code.extend(&0x100u32.to_le_bytes()[..len]);
                code.push(0xCB);
            }
        }
        code
    }
}
