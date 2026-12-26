//! x87 data instructions on the FPU of the host.
//!
//! The x87 state of the guest stays in `GuestRegs`. An instruction loads its
//! operands from there, runs on the host with the control word of the guest and
//! stores the result, the flags of the status word, the tags and the pointers.
//! Between two instructions the host stack is empty.
//!
//! This holds while the guest masks every exception. A helper runs an
//! instruction with an empty operand, a full stack, an unmasked or a pending
//! exception, and one whose memory operand misses the inline TLB. It also runs
//! the instructions whose result depends on the processor, such as `FSIN` and
//! `FPREM`, and those that are rare.
//!
//! `FNSTCW`, `FNSTSW` and `FLDCW` with a memory operand copy a word of the state
//! under the same conditions.
//!
//! All sites of a region with the same instruction call one copy of its code.

use super::super::{X86_64Lowerer, X86Cond, X86Emitter};
use super::fast_tlb::{FastTlbAddr, host_supports_lahf_lm};
use super::shared::SharedCode;
use crate::regalloc::PhysReg;
use crate::{
    LowerError, X86_GUEST_CR0_OFFSET, X86_GUEST_READ_TLB_OFFSET, X86_GUEST_WRITE_TLB_OFFSET,
    X86_GUEST_X87_CONTROL_WORD_OFFSET, X86_GUEST_X87_DATA_PTR_OFFSET,
    X86_GUEST_X87_INSTR_PTR_OFFSET, X86_GUEST_X87_LAST_OPCODE_OFFSET,
    X86_GUEST_X87_PAYLOAD_HIGH_OFFSET, X86_GUEST_X87_PAYLOAD_OFFSET,
    X86_GUEST_X87_STATUS_WORD_OFFSET, X86_GUEST_X87_TAG_WORD_OFFSET,
};
use rax_smir::ir::ops::{
    OpKind, SmirOp, X86X87ArithmeticDestination, X86X87ArithmeticSource, X86X87CompareSource,
    X86X87Constant, X86X87ControlKind, X86X87DataKind, X86X87FloatWidth, X86X87IntWidth,
};
use rax_smir::ir::types::{DispSize, OpWidth};

/// `CR0.EM` and `CR0.TS`, which make every x87 instruction raise `#NM`.
const CR0_UNAVAILABLE: u8 = 0x0C;
/// Summary of the unmasked exceptions in the status word.
const STATUS_ES: u8 = 0x80;
/// Exception flags of the status word, and their masks in the control word.
const EXCEPTIONS: u16 = 0x003F;
const C1: u16 = 0x0200;
const CONDITION_CODES: u16 = 0x4700;
const TOP: i32 = 0x3800;
/// Logical register that a push makes ST(0).
const PUSHED: u8 = 7;

// Frame of the code, below the saved registers.
/// A binary80 value.
const VALUE: i32 = 0;
const HOST_CONTROL: i32 = 16;
const HOST_STATUS: i32 = 20;
/// Linear address of the memory operand.
const LINEAR: i32 = 24;
const FRAME_BYTES: i32 = 40;
/// Status flags of the guest, behind three registers and the return address.
const SAVED_FLAGS: i32 = FRAME_BYTES + 4 * 8;

/// Memory operand of `size` bytes. The host instruction has the opcode and the
/// digit in its ModRM byte, except for a binary80 value, which is only copied.
#[derive(Clone, Copy)]
struct MemoryOperand {
    size: i32,
    is_store: bool,
    opcode: u8,
    digit: u8,
}

/// What an instruction does with its operands.
#[derive(Clone, Copy)]
enum Action {
    /// Copy a register with its tag.
    Copy { source: u8 },
    /// Copy a register with its tag if the condition holds.
    CopyIf { source: u8, condition: X86Cond },
    /// Exchange ST(0) with a register.
    Exchange { with: u8 },
    /// Copy a binary80 value from or to memory.
    Transfer,
    /// Run the host instruction with these registers on its stack, the last one
    /// in ST(0). It has the two bytes or the memory operand. Behind it, the
    /// stack holds the result, or `leftover` values.
    Host {
        operands: [Option<u8>; 2],
        instruction: Option<[u8; 2]>,
        leftover: u8,
        /// Bits of the status word that come from the host. Without any, the
        /// instruction clears C1.
        status: u16,
        /// It sets the flags of the CPU.
        sets_flags: bool,
    },
}

/// An x87 instruction that needs no helper. Registers are logical ones in front
/// of the instruction.
#[derive(Clone, Copy)]
struct HostX87 {
    action: Action,
    memory: Option<MemoryOperand>,
    result: Option<u8>,
    pops: u8,
}

impl HostX87 {
    fn new(kind: X86X87DataKind, st: u8) -> Option<Self> {
        let arithmetic = EXCEPTIONS | C1;
        let host = |operands, instruction| Action::Host {
            operands,
            instruction,
            leftover: 0,
            status: arithmetic,
            sets_flags: false,
        };
        let load = |size, opcode, digit| Self {
            action: host([None, None], None),
            memory: Some(MemoryOperand {
                size,
                is_store: false,
                opcode,
                digit,
            }),
            result: Some(PUSHED),
            pops: 0,
        };
        // The significand holds each integer, so the instruction raises nothing
        // and clears C1. Rosetta leaves the C1 of the previous instruction.
        let load_integer = |size, opcode, digit| Self {
            action: Action::Host {
                operands: [None, None],
                instruction: None,
                leftover: 0,
                status: 0,
                sets_flags: false,
            },
            ..load(size, opcode, digit)
        };
        let store = |size, opcode, digit, pop| Self {
            action: host([Some(0), None], None),
            memory: Some(MemoryOperand {
                size,
                is_store: true,
                opcode,
                digit,
            }),
            result: None,
            pops: u8::from(pop),
        };
        let unary = |second_byte| Self {
            action: host([Some(0), None], Some([0xD9, second_byte])),
            memory: None,
            result: Some(0),
            pops: 0,
        };
        let examine = |second_byte, status| Self {
            action: Action::Host {
                operands: [Some(0), None],
                instruction: Some([0xD9, second_byte]),
                leftover: 1,
                status,
                sets_flags: false,
            },
            memory: None,
            result: None,
            pops: 0,
        };

        Some(match kind {
            X86X87DataKind::LoadRegister => Self {
                action: Action::Copy { source: st },
                memory: None,
                result: Some(PUSHED),
                pops: 0,
            },
            X86X87DataKind::LoadSingle => load(4, 0xD9, 0),
            X86X87DataKind::LoadDouble => load(8, 0xDD, 0),
            X86X87DataKind::LoadInt16 => load_integer(2, 0xDF, 0),
            X86X87DataKind::LoadInt32 => load_integer(4, 0xDB, 0),
            X86X87DataKind::LoadInt64 => load_integer(8, 0xDF, 5),
            X86X87DataKind::LoadExtended => Self {
                action: Action::Transfer,
                ..load(10, 0xDB, 5)
            },
            X86X87DataKind::StorePopExtended => Self {
                action: Action::Transfer,
                ..store(10, 0xDB, 7, true)
            },
            X86X87DataKind::LoadConstant(constant) => {
                let second_byte = match constant {
                    X86X87Constant::One => 0xE8,
                    X86X87Constant::Log2Ten => 0xE9,
                    X86X87Constant::Log2E => 0xEA,
                    X86X87Constant::Pi => 0xEB,
                    X86X87Constant::Log10Two => 0xEC,
                    X86X87Constant::LnTwo => 0xED,
                    X86X87Constant::Zero => 0xEE,
                };
                Self {
                    action: host([None, None], Some([0xD9, second_byte])),
                    memory: None,
                    result: Some(PUSHED),
                    pops: 0,
                }
            }
            X86X87DataKind::StoreFloat { width, pop } => match width {
                X86X87FloatWidth::F32 => store(4, 0xD9, 3, pop),
                X86X87FloatWidth::F64 => store(8, 0xDD, 3, pop),
            },
            // The host instruction always pops, because its stack has to be
            // empty behind it.
            X86X87DataKind::StoreInteger {
                width,
                pop,
                truncate,
            } => match (width, truncate) {
                (X86X87IntWidth::I16, false) => store(2, 0xDF, 3, pop),
                (X86X87IntWidth::I32, false) => store(4, 0xDB, 3, pop),
                (X86X87IntWidth::I64, false) => store(8, 0xDF, 7, pop),
                (X86X87IntWidth::I16, true) => store(2, 0xDF, 1, pop),
                (X86X87IntWidth::I32, true) => store(4, 0xDB, 1, pop),
                (X86X87IntWidth::I64, true) => store(8, 0xDD, 1, pop),
            },
            X86X87DataKind::Exchange => Self {
                action: Action::Exchange { with: st },
                memory: None,
                result: None,
                pops: 0,
            },
            X86X87DataKind::ConditionalMove(condition) => Self {
                action: Action::CopyIf {
                    source: st,
                    condition: X86Cond::from_condition(condition),
                },
                memory: None,
                result: Some(0),
                pops: 0,
            },
            X86X87DataKind::Examine => examine(0xE5, CONDITION_CODES),
            X86X87DataKind::TestZero => examine(0xE4, EXCEPTIONS | CONDITION_CODES),
            X86X87DataKind::RoundInteger => unary(0xFC),
            X86X87DataKind::SquareRoot => unary(0xFA),
            X86X87DataKind::AddSubtract {
                source,
                destination,
                pop,
                subtract,
                reverse,
            } => {
                // ADDP, SUBP and SUBRP with ST(1) as the destination.
                let (digit, second_byte) = match (subtract, reverse) {
                    (false, _) => (0, 0xC1),
                    (true, false) => (4, 0xE9),
                    (true, true) => (5, 0xE1),
                };
                Self::arithmetic(source, destination, st, pop, digit, second_byte)
            }
            X86X87DataKind::Multiply {
                source,
                destination,
                pop,
            } => Self::arithmetic(source, destination, st, pop, 1, 0xC9),
            X86X87DataKind::Divide {
                source,
                destination,
                pop,
                reverse,
            } => {
                let (digit, second_byte) = if reverse { (7, 0xF1) } else { (6, 0xF9) };
                Self::arithmetic(source, destination, st, pop, digit, second_byte)
            }
            X86X87DataKind::Compare {
                source,
                unordered,
                pop,
                eflags,
            } => Self::compare(source, st, unordered, pop, eflags)?,
            X86X87DataKind::StoreRegister
            | X86X87DataKind::StorePopRegister
            | X86X87DataKind::Free
            | X86X87DataKind::FreePop
            | X86X87DataKind::ChangeSign
            | X86X87DataKind::Absolute
            | X86X87DataKind::DecrementTop
            | X86X87DataKind::IncrementTop
            | X86X87DataKind::LoadBcd
            | X86X87DataKind::StoreBcd
            | X86X87DataKind::Extract
            | X86X87DataKind::Scale
            | X86X87DataKind::Transcendental(_)
            | X86X87DataKind::Remainder { .. } => return None,
        })
    }

    /// `digit` selects the operation with a memory operand, and `second_byte`
    /// follows DEh in the one that leaves its result in ST(1) and pops.
    fn arithmetic(
        source: X86X87ArithmeticSource,
        destination: X86X87ArithmeticDestination,
        st: u8,
        pop: bool,
        digit: u8,
        second_byte: u8,
    ) -> Self {
        let (destination, other) = match destination {
            X86X87ArithmeticDestination::St0 => (0, st),
            X86X87ArithmeticDestination::StI => (st, 0),
        };
        let memory = match source {
            X86X87ArithmeticSource::Register => None,
            X86X87ArithmeticSource::Single => Some((4, 0xD8)),
            X86X87ArithmeticSource::Double => Some((8, 0xDC)),
            X86X87ArithmeticSource::Int16 => Some((2, 0xDE)),
            X86X87ArithmeticSource::Int32 => Some((4, 0xDA)),
        };
        let (second_operand, instruction) = match memory {
            Some(_) => (None, None),
            None => (Some(other), Some([0xDE, second_byte])),
        };
        Self {
            action: Action::Host {
                operands: [Some(destination), second_operand],
                instruction,
                leftover: 0,
                status: EXCEPTIONS | C1,
                sets_flags: false,
            },
            memory: memory.map(|(size, opcode)| MemoryOperand {
                size,
                is_store: false,
                opcode,
                digit,
            }),
            result: Some(destination),
            pops: u8::from(pop),
        }
    }

    fn compare(
        source: X86X87CompareSource,
        st: u8,
        unordered: bool,
        pops: u8,
        eflags: bool,
    ) -> Option<Self> {
        let memory = match source {
            X86X87CompareSource::Register => None,
            X86X87CompareSource::Single => Some((4, 0xD8)),
            X86X87CompareSource::Double => Some((8, 0xDC)),
            X86X87CompareSource::Int16 => Some((2, 0xDE)),
            X86X87CompareSource::Int32 => Some((4, 0xDA)),
        };
        if memory.is_some() && (unordered || eflags) {
            return None;
        }
        let instruction = match (unordered, eflags) {
            (false, false) => [0xDE, 0xD9], // fcompp
            (true, false) => [0xDA, 0xE9],  // fucompp
            (false, true) => [0xDF, 0xF1],  // fcomip st, st(1)
            (true, true) => [0xDF, 0xE9],   // fucomip st, st(1)
        };
        let operands = match memory {
            Some(_) => [Some(0), None],
            None => [Some(st), Some(0)],
        };
        Some(Self {
            action: Action::Host {
                operands,
                instruction: memory.is_none().then_some(instruction),
                leftover: u8::from(eflags),
                status: if eflags {
                    EXCEPTIONS | C1
                } else {
                    EXCEPTIONS | CONDITION_CODES
                },
                sets_flags: eflags,
            },
            // FCOMP with a memory operand.
            memory: memory.map(|(size, opcode)| MemoryOperand {
                size,
                is_store: false,
                opcode,
                digit: 3,
            }),
            result: None,
            pops,
        })
    }
}

/// Helper call of an x87 instruction, emitted behind the hot code of the
/// function.
pub(in super::super) struct DeferredX87 {
    /// Position of the instruction that refers to the helper call.
    reference: usize,
    resume: usize,
    /// Completed instructions in front of the instruction that no code has
    /// counted.
    retired: i32,
    op: SmirOp,
}

impl X86_64Lowerer {
    /// Lower `OpKind::X86X87Data` with a form for the FPU of the host. The MMX
    /// registers of a region occupy this FPU.
    pub(in super::super) fn emit_x87_data(&mut self, op: &SmirOp) -> Result<(), LowerError> {
        let OpKind::X86X87Data {
            kind,
            ref addr,
            st,
            fop,
        } = op.kind
        else {
            return self.emit_x86_x87_helper(op);
        };
        let address = addr
            .as_ref()
            .map(|addr| self.classify_fast_tlb_addr(addr))
            .map_or(Some(None), |address| address.map(Some));
        let is_available = !self.preserve_mmx_helpers && self.can_refuse_x87(op);
        let (Some(host), Some(address)) = (HostX87::new(kind, st), address) else {
            return self.emit_x86_x87_helper(op);
        };
        if !is_available || host.memory.is_some() != address.is_some() {
            return self.emit_x86_x87_helper(op);
        }
        self.emit_x87_site(op, address, SharedCode::X87 { kind, st }, Some(fop));
        Ok(())
    }

    /// Lower `OpKind::X86X87Control` with a word of the environment in memory.
    /// Other operations call the helper.
    pub(in super::super) fn emit_x87_control(&mut self, op: &SmirOp) -> Result<(), LowerError> {
        let OpKind::X86X87Control {
            kind,
            addr: Some(ref addr),
        } = op.kind
        else {
            return self.emit_x86_x87_helper(op);
        };
        let has_code = matches!(
            kind,
            X86X87ControlKind::LoadControlWord
                | X86X87ControlKind::StoreControlWord
                | X86X87ControlKind::StoreStatusWord
        );
        let address = self.classify_fast_tlb_addr(addr);
        if !has_code || address.is_none() || !self.can_refuse_x87(op) {
            return self.emit_x86_x87_helper(op);
        }
        self.emit_x87_site(op, address, SharedCode::X87Control { kind }, None);
        Ok(())
    }

    /// Whether shared code can leave `op` to a helper call behind the region.
    fn can_refuse_x87(&self, op: &SmirOp) -> bool {
        self.shared_code.is_some()
            && self.jit_fault_deopt_guards
            && super::super::helper_ops::x86_x87_helper_shape_valid(op)
    }

    /// Run `code` with the address of the memory operand. `fop` is the opcode of
    /// an instruction that sets the pointers of the environment.
    fn emit_x87_site(
        &mut self,
        op: &SmirOp,
        address: Option<FastTlbAddr>,
        code: SharedCode,
        fop: Option<u16>,
    ) {
        let use_lahf = host_supports_lahf_lm();
        self.emit_fast_tlb_frame(use_lahf);
        self.emit_load_state_ptr_rax();
        if let Some(address) = address {
            self.emit_fast_tlb_address(address, 0);
        }
        self.emit_shared_call(code);
        // The code returns to the helper call instead if it refuses the
        // instruction. It finds the distance in this instruction.
        let reference = self.code.position();
        self.code.emit_bytes(&[0x0F, 0x1F, 0x80]); // nop dword [rax + disp32]
        self.code.emit_u32(0);

        if let Some(fop) = fop {
            self.emit_movabs(PhysReg::Rdi.encoding(), op.guest_pc);
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_mr(
                PhysReg::Rax,
                X86_GUEST_X87_INSTR_PTR_OFFSET,
                PhysReg::Rdi,
                OpWidth::W64,
            );
            // The upper half of the word is always zero.
            emitter.emit_mov_mi_disp(
                PhysReg::Rax,
                X86_GUEST_X87_LAST_OPCODE_OFFSET,
                DispSize::Auto,
                i64::from(fop & 0x07FF),
                OpWidth::W32,
            );
        }
        self.emit_fast_tlb_slow_restore(use_lahf);
        self.deferred_x87.push(DeferredX87 {
            reference,
            resume: self.code.position(),
            retired: self.unpublished_retirement,
            op: op.clone(),
        });
    }

    /// Emit the helper calls of all x87 instructions at the tail of the
    /// function.
    pub(in super::super) fn emit_deferred_x87(&mut self) -> Result<(), LowerError> {
        for deferred in std::mem::take(&mut self.deferred_x87) {
            let distance = self.code.position() - deferred.reference;
            self.code.patch_i32(deferred.reference + 3, distance as i32);
            self.unpublished_retirement = deferred.retired;
            self.emit_fast_tlb_slow_restore(host_supports_lahf_lm());
            self.emit_x86_x87_helper(&deferred.op)?;
            self.emit_jump_back(&[0xE9], deferred.resume)?; // jmp
        }
        self.unpublished_retirement = 0;
        Ok(())
    }

    /// Body of [`SharedCode::X87`]. RAX holds the state pointer, before and
    /// behind it, and RSI the linear address of a memory operand.
    pub(super) fn emit_x87_body(&mut self, kind: X86X87DataKind, st: u8) {
        let (rax, rcx, rdx, rsp) = (PhysReg::Rax, PhysReg::Rcx, PhysReg::Rdx, PhysReg::Rsp);
        let (rsi, rdi) = (PhysReg::Rsi, PhysReg::Rdi);
        let Some(host) = HostX87::new(kind, st) else {
            unreachable!("only an instruction with a host form refers to this code");
        };
        let mut refusals = Vec::new();

        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_push(rcx);
        emitter.emit_push(rdx);
        emitter.emit_push(PhysReg::R8);
        emitter.emit_lea(rsp, rsp, -FRAME_BYTES);
        if let Action::CopyIf { condition, .. } = host.action {
            // The flags are still those of the guest. setcc r8b
            self.code
                .emit_bytes(&[0x41, 0x0F, 0x90 | condition as u8, 0xC0]);
        }
        self.emit_test_state_byte(X86_GUEST_CR0_OFFSET, CR0_UNAVAILABLE);
        refusals.push(self.emit_jcc_placeholder(X86Cond::Ne));
        self.emit_test_state_byte(X86_GUEST_X87_STATUS_WORD_OFFSET, STATUS_ES);
        refusals.push(self.emit_jcc_placeholder(X86Cond::Ne));

        if let Some(memory) = host.memory {
            let table = if memory.is_store {
                X86_GUEST_WRITE_TLB_OFFSET
            } else {
                X86_GUEST_READ_TLB_OFFSET
            };
            X86Emitter::new(&mut self.code).emit_mov_mr(rsp, LINEAR, rsi, OpWidth::W64);
            refusals.push(self.emit_tlb_lookup(table, memory.size, 1));
            self.emit_load_state_ptr_rax();
        }

        // RCX is twice the number of the physical register that is ST(0). In
        // DX, the tag of ST(i) is at bit 2 * i.
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rm(rcx, rax, X86_GUEST_X87_STATUS_WORD_OFFSET, OpWidth::W32);
        emitter.emit_shr_ri(rcx, 10, OpWidth::W32);
        emitter.emit_and_ri(rcx, 0xE, OpWidth::W32);
        emitter.emit_mov_rm(rdx, rax, X86_GUEST_X87_TAG_WORD_OFFSET, OpWidth::W32);
        self.code.emit_bytes(&[0x66, 0xD3, 0xCA]); // ror dx, cl
        if host.result == Some(PUSHED) {
            X86Emitter::new(&mut self.code).emit_cmp_ri(rdx, 0xC000, OpWidth::W32);
            refusals.push(self.emit_jcc_placeholder(X86Cond::B));
        }

        let mut skip = None;
        match host.action {
            Action::Copy { source } => {
                refusals.push(self.emit_x87_empty_check(source));
                self.emit_x87_register_copy(source, host.result);
                self.emit_x87_status(None, &host);
            }
            Action::CopyIf { source, .. } => {
                self.code.emit_bytes(&[0x41, 0xF6, 0xC0, 0x01]); // test r8b, 1
                skip = Some(self.emit_jcc_placeholder(X86Cond::E));
                refusals.push(self.emit_x87_empty_check(source));
                self.emit_x87_register_copy(source, host.result);
            }
            Action::Exchange { with } => {
                refusals.push(self.emit_x87_empty_check(0));
                refusals.push(self.emit_x87_empty_check(with));
                self.emit_x87_exchange(with);
                self.emit_x87_status(None, &host);
            }
            Action::Transfer => {
                if host.result.is_none() {
                    refusals.push(self.emit_x87_empty_check(0));
                    self.emit_x87_load_registers(0);
                    let mut emitter = X86Emitter::new(&mut self.code);
                    emitter.emit_mov_rm(rdi, rsp, VALUE + 8, OpWidth::W64);
                    emitter.emit_mov_mr(rsi, 0, PhysReg::R8, OpWidth::W64);
                    emitter.emit_mov_mr(rsi, 8, rdi, OpWidth::W16);
                } else {
                    let mut emitter = X86Emitter::new(&mut self.code);
                    emitter.emit_mov_rm(PhysReg::R8, rsi, 0, OpWidth::W64);
                    emitter.emit_movzx_rm_disp(
                        rsi,
                        rsi,
                        8,
                        DispSize::Auto,
                        OpWidth::W16,
                        OpWidth::W32,
                    );
                }
                self.emit_x87_status(None, &host);
            }
            Action::Host { operands, .. } => {
                for operand in operands.into_iter().flatten() {
                    refusals.push(self.emit_x87_empty_check(operand));
                }
                refusals.push(self.emit_x87_host_instruction(&host));
            }
        }
        let copies_tag = matches!(host.action, Action::Copy { .. } | Action::CopyIf { .. });
        if let Some(result) = host.result.filter(|_| !copies_tag) {
            self.emit_x87_result(result);
        }
        if let Some(skip) = skip {
            self.patch_jump_to_current(skip);
        }

        if host.pops != 0 {
            let popped = if host.pops == 1 { 0x3 } else { 0xF };
            X86Emitter::new(&mut self.code).emit_or_ri(rdx, popped, OpWidth::W32);
        }
        if host.pops != 0 || host.result.is_some() || matches!(host.action, Action::Exchange { .. })
        {
            self.code.emit_bytes(&[0x66, 0xD3, 0xC2]); // rol dx, cl
            X86Emitter::new(&mut self.code).emit_mov_mr(
                rax,
                X86_GUEST_X87_TAG_WORD_OFFSET,
                rdx,
                OpWidth::W64,
            );
        }
        if host.memory.is_some() {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(rdi, rsp, LINEAR, OpWidth::W64);
            emitter.emit_mov_mr(rax, X86_GUEST_X87_DATA_PTR_OFFSET, rdi, OpWidth::W64);
        }
        if matches!(host.action, Action::Host { .. }) {
            self.emit_x87_compare_control();
            let same = self.emit_short_jump(0x74); // je
            self.emit_x87_memory_instruction(0xD9, 5, rsp, HOST_CONTROL); // fldcw
            self.patch_short_jump(same);
        }
        self.emit_x87_release();
        self.code.emit_u8(0xC3); // ret

        for jump in refusals {
            self.patch_jump_to_current(jump);
        }
        self.emit_x87_release();
        self.emit_x87_refusal();
    }

    /// Body of [`SharedCode::X87Control`], with the same registers. The host
    /// takes over the control word at the next data instruction.
    pub(super) fn emit_x87_control_body(&mut self, kind: X86X87ControlKind) {
        let (rax, rsi, rdi) = (PhysReg::Rax, PhysReg::Rsi, PhysReg::Rdi);
        let (table, word) = match kind {
            X86X87ControlKind::StoreControlWord => (
                X86_GUEST_WRITE_TLB_OFFSET,
                X86_GUEST_X87_CONTROL_WORD_OFFSET,
            ),
            X86X87ControlKind::StoreStatusWord => {
                (X86_GUEST_WRITE_TLB_OFFSET, X86_GUEST_X87_STATUS_WORD_OFFSET)
            }
            X86X87ControlKind::LoadControlWord => {
                (X86_GUEST_READ_TLB_OFFSET, X86_GUEST_X87_CONTROL_WORD_OFFSET)
            }
            _ => unreachable!("only a word in memory refers to this code"),
        };
        let is_load = kind == X86X87ControlKind::LoadControlWord;

        self.emit_test_state_byte(X86_GUEST_CR0_OFFSET, CR0_UNAVAILABLE);
        let mut refusals = vec![self.emit_jcc_placeholder(X86Cond::Ne)];
        if is_load {
            self.emit_test_state_byte(X86_GUEST_X87_STATUS_WORD_OFFSET, STATUS_ES);
            refusals.push(self.emit_jcc_placeholder(X86Cond::Ne));
        }
        refusals.push(self.emit_tlb_lookup(table, 2, 1));
        self.emit_load_state_ptr_rax();
        let mut emitter = X86Emitter::new(&mut self.code);
        if is_load {
            emitter.emit_movzx_rm_disp(rdi, rsi, 0, DispSize::Auto, OpWidth::W16, OpWidth::W32);
            // A flag that the new word does not mask is pending from here on.
            emitter.emit_mov_rr(rsi, rdi, OpWidth::W32);
            emitter.emit_not(rsi, OpWidth::W32);
            emitter.emit_and_ri(rsi, i64::from(EXCEPTIONS), OpWidth::W32);
            let status = X86_GUEST_X87_STATUS_WORD_OFFSET;
            emitter.emit_test_mr_disp(rax, status, DispSize::Auto, rsi, OpWidth::W32);
            refusals.push(self.emit_jcc_placeholder(X86Cond::Ne));
            X86Emitter::new(&mut self.code).emit_mov_mr(rax, word, rdi, OpWidth::W64);
        } else {
            emitter.emit_mov_rm(rdi, rax, word, OpWidth::W32);
            emitter.emit_mov_mr(rsi, 0, rdi, OpWidth::W16);
        }
        self.code.emit_u8(0xC3); // ret

        for jump in refusals {
            self.patch_jump_to_current(jump);
        }
        self.emit_x87_refusal();
    }

    /// Continue at the helper call. The instruction at the return address holds
    /// the distance to it.
    fn emit_x87_refusal(&mut self) {
        self.code.emit_bytes(&[0x48, 0x8B, 0x3C, 0x24]); // mov rdi, [rsp]
        self.code.emit_bytes(&[0x48, 0x63, 0x77, 0x03]); // movsxd rsi, dword [rdi + 3]
        self.code.emit_bytes(&[0x48, 0x01, 0x34, 0x24]); // add [rsp], rsi
    }

    /// Release the frame of the code and the saved registers.
    fn emit_x87_release(&mut self) {
        let rsp = PhysReg::Rsp;
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_lea(rsp, rsp, FRAME_BYTES);
        emitter.emit_pop(PhysReg::R8);
        emitter.emit_pop(PhysReg::Rdx);
        emitter.emit_pop(PhysReg::Rcx);
    }

    /// `test byte [rax + offset], mask`
    fn emit_test_state_byte(&mut self, offset: i32, mask: u8) {
        self.code.emit_bytes(&[0xF6, 0x80]);
        self.code.emit_i32(offset);
        self.code.emit_u8(mask);
    }

    /// Point the `rel32` at `field` to the current position, which is behind it.
    pub(super) fn patch_jump_to_current(&mut self, field: usize) {
        let distance = self.code.position() - (field + 4);
        self.code.patch_i32(field, distance as i32);
    }

    /// Instruction with the operand `[base + displacement]`.
    fn emit_x87_memory_instruction(
        &mut self,
        opcode: u8,
        digit: u8,
        base: PhysReg,
        displacement: i32,
    ) {
        debug_assert!((0..128).contains(&displacement));
        self.code
            .emit_bytes(&[opcode, 0x40 | digit << 3 | base.encoding()]);
        if base == PhysReg::Rsp {
            self.code.emit_u8(0x24);
        }
        self.code.emit_u8(displacement as u8);
    }

    /// Jump if logical register `register` is empty. Changes RDI.
    fn emit_x87_empty_check(&mut self, register: u8) -> usize {
        let (rdx, rdi) = (PhysReg::Rdx, PhysReg::Rdi);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rr(rdi, rdx, OpWidth::W32);
        if register != 0 {
            emitter.emit_shr_ri(rdi, 2 * register, OpWidth::W32);
        }
        emitter.emit_and_ri(rdi, 3, OpWidth::W32);
        emitter.emit_cmp_ri(rdi, 3, OpWidth::W32);
        self.emit_jcc_placeholder(X86Cond::E)
    }

    /// Host register that holds twice the physical number of logical register
    /// `register`, which is RDI except for ST(0).
    fn emit_x87_index(&mut self, register: u8) -> PhysReg {
        let (rcx, rdi) = (PhysReg::Rcx, PhysReg::Rdi);
        if register == 0 {
            return rcx;
        }
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_lea(rdi, rcx, 2 * i32::from(register));
        emitter.emit_and_ri(rdi, 0xE, OpWidth::W32);
        rdi
    }

    /// Move between `register` and a word of the physical register that `index`
    /// selects.
    fn emit_x87_word(&mut self, index: PhysReg, offset: i32, register: PhysReg, is_store: bool) {
        let mut emitter = X86Emitter::new(&mut self.code);
        if is_store {
            emitter.emit_mov_mr_sib(Some(PhysReg::Rax), index, 4, offset, register, OpWidth::W64);
        } else {
            emitter.emit_mov_rm_sib(register, Some(PhysReg::Rax), index, 4, offset, OpWidth::W64);
        }
    }

    /// Load logical register `register` to R8 and to the value in the frame.
    /// Changes RDI.
    fn emit_x87_load_registers(&mut self, register: u8) {
        let (rsp, r8) = (PhysReg::Rsp, PhysReg::R8);
        let index = self.emit_x87_index(register);
        self.emit_x87_word(index, X86_GUEST_X87_PAYLOAD_HIGH_OFFSET, r8, false);
        X86Emitter::new(&mut self.code).emit_mov_mr(rsp, VALUE + 8, r8, OpWidth::W64);
        self.emit_x87_word(index, X86_GUEST_X87_PAYLOAD_OFFSET, r8, false);
        X86Emitter::new(&mut self.code).emit_mov_mr(rsp, VALUE, r8, OpWidth::W64);
    }

    /// Copy logical register `source` with its tag to logical register
    /// `destination`. Changes RSI, RDI and R8.
    fn emit_x87_register_copy(&mut self, source: u8, destination: Option<u8>) {
        let (rdx, rsi, rdi, r8) = (PhysReg::Rdx, PhysReg::Rsi, PhysReg::Rdi, PhysReg::R8);
        let Some(destination) = destination else {
            unreachable!("a copy has a destination");
        };
        let index = self.emit_x87_index(source);
        self.emit_x87_word(index, X86_GUEST_X87_PAYLOAD_OFFSET, r8, false);
        self.emit_x87_word(index, X86_GUEST_X87_PAYLOAD_HIGH_OFFSET, rsi, false);
        let index = self.emit_x87_index(destination);
        self.emit_x87_word(index, X86_GUEST_X87_PAYLOAD_OFFSET, r8, true);
        self.emit_x87_word(index, X86_GUEST_X87_PAYLOAD_HIGH_OFFSET, rsi, true);

        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rr(rdi, rdx, OpWidth::W32);
        if source != 0 {
            emitter.emit_shr_ri(rdi, 2 * source, OpWidth::W32);
        }
        emitter.emit_and_ri(rdi, 3, OpWidth::W32);
        emitter.emit_and_ri(rdx, !(3 << (2 * destination)), OpWidth::W32);
        if destination != 0 {
            emitter.emit_shl_ri(rdi, 2 * destination, OpWidth::W32);
        }
        emitter.emit_or_rr(rdx, rdi, OpWidth::W32);
    }

    /// Exchange ST(0) and logical register `with`, with their tags. Changes RSI,
    /// RDI and R8.
    fn emit_x87_exchange(&mut self, with: u8) {
        let (rcx, rdx, rsi, rdi) = (PhysReg::Rcx, PhysReg::Rdx, PhysReg::Rsi, PhysReg::Rdi);
        let index = self.emit_x87_index(with);
        for offset in [
            X86_GUEST_X87_PAYLOAD_OFFSET,
            X86_GUEST_X87_PAYLOAD_HIGH_OFFSET,
        ] {
            self.emit_x87_word(rcx, offset, rsi, false);
            self.emit_x87_word(index, offset, PhysReg::R8, false);
            self.emit_x87_word(index, offset, rsi, true);
            self.emit_x87_word(rcx, offset, PhysReg::R8, true);
        }
        if with == 0 {
            return;
        }
        // XOR both tags with their difference.
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rr(rdi, rdx, OpWidth::W32);
        emitter.emit_shr_ri(rdi, 2 * with, OpWidth::W32);
        emitter.emit_xor_rr(rdi, rdx, OpWidth::W32);
        emitter.emit_and_ri(rdi, 3, OpWidth::W32);
        emitter.emit_xor_rr(rdx, rdi, OpWidth::W32);
        emitter.emit_shl_ri(rdi, 2 * with, OpWidth::W32);
        emitter.emit_xor_rr(rdx, rdi, OpWidth::W32);
    }

    /// Compare the control words of the guest and the host. Changes RDI.
    fn emit_x87_compare_control(&mut self) {
        X86Emitter::new(&mut self.code).emit_mov_rm(
            PhysReg::Rdi,
            PhysReg::Rax,
            X86_GUEST_X87_CONTROL_WORD_OFFSET,
            OpWidth::W32,
        );
        // cmp di, [rsp + HOST_CONTROL]
        self.code
            .emit_bytes(&[0x66, 0x3B, 0x7C, 0x24, HOST_CONTROL as u8]);
    }

    /// Run the instruction on the host. A result is in R8 and RSI behind it.
    /// Returns the jump of a guest that does not mask every exception.
    fn emit_x87_host_instruction(&mut self, host: &HostX87) -> usize {
        let (rax, rsp, rdi, r8) = (PhysReg::Rax, PhysReg::Rsp, PhysReg::Rdi, PhysReg::R8);
        let Action::Host {
            operands,
            instruction,
            leftover,
            status,
            sets_flags,
        } = host.action
        else {
            unreachable!("the instruction runs on the host");
        };

        // Take over the rounding and the precision of the guest. The host masks
        // every exception, as each ABI requires at the start of a process.
        self.emit_x87_memory_instruction(0xD9, 7, rsp, HOST_CONTROL); // fnstcw
        self.emit_x87_compare_control();
        let same_control = self.emit_short_jump(0x74); // je
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_and_ri(rdi, i64::from(EXCEPTIONS), OpWidth::W32);
        emitter.emit_cmp_ri(rdi, i64::from(EXCEPTIONS), OpWidth::W32);
        let unmasked = self.emit_jcc_placeholder(X86Cond::Ne);
        self.code.emit_bytes(&[0xD9, 0xA8]); // fldcw [rax + disp32]
        self.code.emit_i32(X86_GUEST_X87_CONTROL_WORD_OFFSET);
        self.patch_short_jump(same_control);

        // The flags of the host collect those of several instructions. They
        // must not contain one that the guest has cleared.
        self.emit_x87_memory_instruction(0xDD, 7, rsp, HOST_STATUS); // fnstsw
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rm(rdi, rax, X86_GUEST_X87_STATUS_WORD_OFFSET, OpWidth::W32);
        emitter.emit_not(rdi, OpWidth::W32);
        emitter.emit_and_ri(rdi, i64::from(EXCEPTIONS), OpWidth::W32);
        // test [rsp + HOST_STATUS], di
        self.code
            .emit_bytes(&[0x66, 0x85, 0x7C, 0x24, HOST_STATUS as u8]);
        let known_flags = self.emit_short_jump(0x74); // je
        self.code.emit_bytes(&[0xDB, 0xE2]); // fnclex
        self.patch_short_jump(known_flags);

        for operand in operands.into_iter().flatten() {
            self.emit_x87_load_registers(operand);
            self.emit_x87_memory_instruction(0xDB, 5, rsp, VALUE); // fld tbyte
        }
        if let Some(bytes) = instruction {
            self.code.emit_bytes(&bytes);
        }
        if let Some(memory) = host.memory {
            self.emit_x87_memory_instruction(memory.opcode, memory.digit, PhysReg::Rsi, 0);
        }
        self.emit_x87_memory_instruction(0xDD, 7, rsp, HOST_STATUS); // fnstsw
        if sets_flags {
            self.emit_save_status_flags_at(SAVED_FLAGS);
            self.emit_load_state_ptr_rax();
        }
        for _ in 0..leftover {
            self.code.emit_bytes(&[0xDD, 0xD8]); // fstp st(0)
        }
        self.emit_x87_status((status != 0).then_some(status), host);
        if host.result.is_some() {
            self.emit_x87_memory_instruction(0xDB, 7, rsp, VALUE); // fstp tbyte
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(r8, rsp, VALUE, OpWidth::W64);
            emitter.emit_movzx_rm_disp(
                PhysReg::Rsi,
                rsp,
                VALUE + 8,
                DispSize::Auto,
                OpWidth::W16,
                OpWidth::W32,
            );
        }
        unmasked
    }

    /// Store the current status flags to the word at `offset` in the form of
    /// [`Self::emit_save_status_flags`]. Changes RAX.
    fn emit_save_status_flags_at(&mut self, offset: i32) {
        if host_supports_lahf_lm() {
            self.code.emit_u8(0x9F); // lahf
            self.code.emit_bytes(&[0x0F, 0x90, 0xC0]); // seto al
        } else {
            self.code.emit_bytes(&[0x9C, 0x58]); // pushfq; pop rax
        }
        X86Emitter::new(&mut self.code).emit_mov_mr(
            PhysReg::Rsp,
            offset,
            PhysReg::Rax,
            OpWidth::W64,
        );
    }

    /// Update the status word. `determined` are the bits that come from the
    /// host. Without it, only C1 is cleared. Changes RDI, and R8 with
    /// `determined`.
    fn emit_x87_status(&mut self, determined: Option<u16>, host: &HostX87) {
        let (rax, rsp, rdi, r8) = (PhysReg::Rax, PhysReg::Rsp, PhysReg::Rdi, PhysReg::R8);
        let status = X86_GUEST_X87_STATUS_WORD_OFFSET;
        // TOP moves by this number of registers.
        let distance = if host.result == Some(PUSHED) {
            7
        } else {
            i32::from(host.pops)
        };
        let mut emitter = X86Emitter::new(&mut self.code);
        if let Some(determined) = determined {
            emitter.emit_movzx_rm_disp(
                rdi,
                rsp,
                HOST_STATUS,
                DispSize::Auto,
                OpWidth::W16,
                OpWidth::W32,
            );
            emitter.emit_and_ri(rdi, i64::from(determined), OpWidth::W32);
            emitter.emit_mov_rm(r8, rax, status, OpWidth::W32);
            let replaced = i64::from(determined & CONDITION_CODES);
            emitter.emit_and_ri(r8, !replaced, OpWidth::W32);
            emitter.emit_or_rr(rdi, r8, OpWidth::W32);
        } else {
            emitter.emit_mov_rm(rdi, rax, status, OpWidth::W32);
            emitter.emit_and_ri(rdi, !i64::from(C1), OpWidth::W32);
        }
        if distance != 0 {
            // TOP is the only field that changes, without a carry out of it.
            emitter.emit_push(rdi);
            emitter.emit_add_ri(rdi, i64::from(distance) << 11, OpWidth::W32);
            self.code.emit_bytes(&[0x33, 0x3C, 0x24]); // xor edi, [rsp]
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_and_ri(rdi, i64::from(TOP), OpWidth::W32);
            self.code.emit_bytes(&[0x33, 0x3C, 0x24]); // xor edi, [rsp]
            X86Emitter::new(&mut self.code).emit_lea(rsp, rsp, 8);
        }
        X86Emitter::new(&mut self.code).emit_mov_mr(rax, status, rdi, OpWidth::W64);
    }

    /// Store the value in R8 and RSI to logical register `register` and set its
    /// tag. Changes RSI, RDI and R8.
    fn emit_x87_result(&mut self, register: u8) {
        let (rdx, rsi, rdi, r8) = (PhysReg::Rdx, PhysReg::Rsi, PhysReg::Rdi, PhysReg::R8);
        let index = self.emit_x87_index(register);
        self.emit_x87_word(index, X86_GUEST_X87_PAYLOAD_OFFSET, r8, true);
        self.emit_x87_word(index, X86_GUEST_X87_PAYLOAD_HIGH_OFFSET, rsi, true);

        // A normal number is valid. It has its integer bit, and an exponent
        // between 1 and 7FFEh.
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_and_ri(rdx, !(3 << (2 * register)), OpWidth::W32);
        emitter.emit_and_ri(rsi, 0x7FFF, OpWidth::W32);
        emitter.emit_lea(rdi, rsi, -1);
        emitter.emit_cmp_ri(rdi, 0x7FFE, OpWidth::W32);
        let special = self.emit_short_jump(0x73); // jae
        self.code.emit_bytes(&[0x4D, 0x85, 0xC0]); // test r8, r8
        let valid = self.emit_short_jump(0x78); // js
        self.patch_short_jump(special);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_or_ri(rdx, 2 << (2 * register), OpWidth::W32);
        emitter.emit_or_rr(r8, rsi, OpWidth::W64);
        let not_zero = self.emit_short_jump(0x75); // jne
        // Zero has the tag 1 instead of 2.
        X86Emitter::new(&mut self.code).emit_xor_ri(rdx, 3 << (2 * register), OpWidth::W32);
        self.patch_short_jump(not_zero);
        self.patch_short_jump(valid);
    }
}
