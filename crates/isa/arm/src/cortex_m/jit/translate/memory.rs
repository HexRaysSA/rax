//! Loads, stores, register lists, and writes of the PC.
//!
//! An access that must be aligned uses a poisoned address when it is not:
//! bits 63 and 62 become set, which matches no page of the inline TLB and
//! makes the slow path raise the fault.
//!
//! No access of an instruction may follow one that a device has seen if native
//! code can still leave the instruction to the runtime, which repeats it.

use rax_smir::ir::Terminator;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{Address, MemWidth, ShiftOp, SignExtend};

use super::super::emit::{Emitter, LR, SP, W32, W64, imm, shifted, src, x};
use super::super::kind::{Addr, Writeback};
use super::super::plan::flag;

pub(super) fn width(size: u8) -> MemWidth {
    match size {
        1 => MemWidth::B1,
        2 => MemWidth::B2,
        _ => MemWidth::B4,
    }
}

pub(super) fn base_offset(n: u8, offset: i32) -> Address {
    Address::base_off(x(n), i64::from(offset))
}

impl Emitter<'_> {
    /// Poisons the address in `address` if it is not a multiple of `size`.
    /// The address has to be below 2^32.
    pub(super) fn require_alignment(&mut self, address: u8, size: u8) {
        let shift = match size {
            1 => return,
            2 => 63,
            _ => 62,
        };
        self.or(address, address, shifted(address, ShiftOp::Lsl, shift), W64);
    }

    /// The address of an access of `size` bytes. An address that may exceed
    /// 32 bits wraps in the memory helpers.
    fn address(&mut self, addr: Addr, size: u8, aligned: bool) -> Address {
        let mask = i32::from(size) - 1;
        match addr {
            Addr::Const(address) => {
                let register = self.temp();
                self.constant(register, address);
                Address::Direct(x(register))
            }
            Addr::Offset { n, offset } => {
                if !aligned || size == 1 || (n == SP && offset & mask & 3 == 0) {
                    return base_offset(n, offset);
                }
                let address = self.temp();
                self.add_offset(address, n, offset);
                self.require_alignment(address, size);
                Address::Direct(x(address))
            }
            Addr::Index { n, m, shift } => {
                let address = self.temp();
                let width = if aligned { W32 } else { W64 };
                if shift == 0 {
                    self.add(address, n, src(m), width);
                } else {
                    self.add(address, n, shifted(m, ShiftOp::Lsl, shift), width);
                }
                if aligned {
                    self.require_alignment(address, size);
                }
                Address::Direct(x(address))
            }
        }
    }

    fn define_base(&mut self, writeback: Option<Writeback>) {
        if let Some(Writeback { n, .. }) = writeback {
            self.define(n);
        }
    }

    fn write_back(&mut self, writeback: Option<Writeback>) {
        if let Some(Writeback { n, delta }) = writeback {
            self.add_offset(n, n, delta);
            if delta & 3 != 0 {
                self.defined(n);
            }
        }
    }

    fn load_op(&mut self, t: u8, addr: Address, size: u8) {
        self.op(OpKind::Load {
            dst: x(t),
            addr,
            width: width(size),
            sign: SignExtend::Zero,
        });
    }

    /// Loads from plain memory, for an instruction that may execute again. The
    /// operation is a signed load, which the slow path refuses if the memory
    /// can have side effects. The runtime then executes the instruction.
    pub(super) fn load_plain(&mut self, t: u8, addr: Address, size: u8) {
        self.op(OpKind::Load {
            dst: x(t),
            addr,
            width: width(size),
            sign: SignExtend::Sign,
        });
        self.extract(t, t, 0, 8 * size, false);
    }

    pub(super) fn load(
        &mut self,
        t: u8,
        addr: Addr,
        size: u8,
        signed: bool,
        writeback: Option<Writeback>,
    ) {
        self.define(t);
        self.define_base(writeback);
        let aligned = self.mode.unaligned_trap;
        let address = self.address(addr, size, aligned);
        self.record_exit();
        self.load_op(t, address, size);
        if signed {
            self.extend_field(t, t, 0, 8 * size, true);
        }
        self.defined(t);
        self.write_back(writeback);
    }

    pub(super) fn store(&mut self, t: u8, addr: Addr, size: u8, writeback: Option<Writeback>) {
        self.define_base(writeback);
        let aligned = self.mode.unaligned_trap;
        let address = self.address(addr, size, aligned);
        self.record_exit();
        self.op(OpKind::Store {
            src: x(t),
            addr: address,
            width: width(size),
        });
        self.write_back(writeback);
    }

    pub(super) fn load_pc(&mut self, addr: Addr, writeback: Option<Writeback>) {
        self.define_base(writeback);
        let target = self.temp();
        let address = self.address(addr, 4, true);
        self.record_exit();
        if self.mode.handler {
            self.load_plain(target, address, 4);
            self.check_exception_return(target);
        } else {
            self.load_op(target, address, 4);
        }
        self.write_back(writeback);
        self.branch_exchange(target);
    }

    fn load_pair_op(&mut self, registers: (u8, u8), addr: Address) {
        self.op(OpKind::LoadPair {
            dst1: x(registers.0),
            dst2: x(registers.1),
            addr,
            width: MemWidth::B4,
        });
    }

    fn store_pair_op(&mut self, registers: (u8, u8), addr: Address) {
        self.op(OpKind::StorePair {
            src1: x(registers.0),
            src2: x(registers.1),
            addr,
            width: MemWidth::B4,
        });
    }

    pub(super) fn load_dual(&mut self, t: u8, t2: u8, addr: Addr, writeback: Option<Writeback>) {
        self.define(t);
        self.define(t2);
        self.define_base(writeback);
        let address = self.address(addr, 4, true);
        self.record_exit();
        self.load_pair_op((t, t2), address);
        self.write_back(writeback);
    }

    pub(super) fn store_dual(&mut self, t: u8, t2: u8, addr: Addr, writeback: Option<Writeback>) {
        self.define_base(writeback);
        let address = self.address(addr, 4, true);
        self.record_exit();
        self.store_pair_op((t, t2), address);
        self.write_back(writeback);
    }

    /// The base register and first offset of a register list.
    fn list_base(&mut self, n: u8, start: i32) -> (u8, i32) {
        if n == SP {
            return (n, start);
        }
        let base = self.temp();
        self.add_offset(base, n, start);
        self.require_alignment(base, 4);
        (base, 0)
    }

    /// Loads the last word of a list that starts `start` bytes from `n`, which
    /// is the PC. The runtime gets an exception return with all registers
    /// unchanged and before a device has seen an access. `base` and `first`
    /// are those of [`Self::list_base`], and `registers` are the others in the
    /// list.
    fn load_list_target(
        &mut self,
        target: u8,
        registers: usize,
        (n, start): (u8, i32),
        (base, first): (u8, i32),
    ) {
        // The state at a refused access is the same in both blocks of the
        // instruction only if both start at it.
        let block = self.new_block();
        self.end_uncounted(Terminator::Branch { target: block });
        self.begin(block);
        self.record_exit();
        let address = if registers == 0 {
            base_offset(base, first)
        } else {
            // The first access raises the fault of a base that is not aligned.
            base_offset(n, start + 4 * registers as i32)
        };
        self.load_plain(target, address, 4);
        self.check_exception_return(target);
    }

    /// Loads ascending words. All registers but those of the last access are
    /// written after the last access, so that a fault leaves them unchanged.
    pub(super) fn load_multiple(&mut self, n: u8, list: u16, start: i32, delta: Option<i32>) {
        let loads_pc = list & 0x8000 != 0;
        // The first temporary holds the branch target to the end.
        let target = if loads_pc { self.temp() } else { 0 };
        let mut registers: Vec<u8> = (0..16).filter(|r| list & (1 << r) != 0).collect();
        for &register in registers.iter().filter(|&&r| r != 15) {
            self.define(register);
        }
        if delta.is_some() {
            self.define(n);
        }
        let (base, first) = self.list_base(n, start);
        if loads_pc && self.mode.handler {
            registers.pop();
            self.load_list_target(target, registers.len(), (n, start), (base, first));
        }
        // The last access can write its registers directly.
        let buffered = registers.len().saturating_sub(1) & !1;
        let mut destinations = Vec::with_capacity(registers.len());
        for (index, &register) in registers.iter().enumerate() {
            destinations.push(if register == 15 {
                target
            } else if index >= buffered {
                register
            } else {
                self.temp()
            });
        }
        self.record_exit();
        for (index, words) in destinations.chunks(2).enumerate() {
            let address = base_offset(base, first + 8 * index as i32);
            match *words {
                [low, high] => self.load_pair_op((low, high), address),
                [last] => self.load_op(last, address, 4),
                _ => {}
            }
        }
        for (&register, &value) in registers.iter().zip(&destinations) {
            if register != 15 && register != value {
                self.mov(register, src(value));
            }
        }
        if let Some(delta) = delta {
            self.add_offset(n, n, delta);
        }
        if loads_pc {
            self.keep_first_temp();
            self.branch_exchange(target);
        }
    }

    pub(super) fn store_multiple(&mut self, n: u8, list: u16, start: i32, delta: Option<i32>) {
        if delta.is_some() {
            self.define(n);
        }
        let (base, first) = self.list_base(n, start);
        let registers: Vec<u8> = (0..15).filter(|r| list & (1 << r) != 0).collect();
        self.record_exit();
        for (index, words) in registers.chunks(2).enumerate() {
            let address = base_offset(base, first + 8 * index as i32);
            match *words {
                [low, high] => self.store_pair_op((low, high), address),
                [last] => self.op(OpKind::Store {
                    src: x(last),
                    addr: address,
                    width: MemWidth::B4,
                }),
                _ => {}
            }
        }
        if let Some(delta) = delta {
            self.add_offset(n, n, delta);
        }
    }

    /// TBB and TBH.
    pub(super) fn table_branch(&mut self, n: Option<u8>, m: u8, halfwords: bool) {
        let size = if halfwords { 2 } else { 1 };
        let pc = self.loc.pc.wrapping_add(4);
        let n = n.unwrap_or_else(|| {
            let base = self.temp();
            self.constant(base, pc);
            base
        });
        let aligned = self.mode.unaligned_trap;
        let addr = self.address(
            Addr::Index {
                n,
                m,
                shift: u8::from(halfwords),
            },
            size,
            aligned,
        );
        self.record_exit();
        let entry = self.temp();
        self.load_op(entry, addr, size);
        self.shift_imm(ShiftOp::Lsl, entry, entry, 1, W32);
        self.add(entry, entry, imm(pc & !1), W32);
        self.indirect_branch(entry);
    }

    // ------------------------------------------------------------------
    // PC writes
    // ------------------------------------------------------------------

    /// In Handler mode, leaves an EXC_RETURN value in `target` to the
    /// runtime. No architectural state may have changed yet.
    pub(super) fn check_exception_return(&mut self, target: u8) {
        if !self.mode.handler {
            return;
        }
        let differs = self.result_scratch();
        self.shift_imm(ShiftOp::Lsr, differs, target, 28, W32);
        self.xor(differs, differs, imm(0xF), W32);
        self.replay_unless(differs);
    }

    /// Branches to `target`, whose bit 0 selects EPSR.T.
    pub(super) fn branch_exchange(&mut self, target: u8) {
        self.finish_branch();
        let scratch = self.temp();
        let plan = self.plan;
        for site in plan.return_sites(self.loc) {
            let expected = self.result_scratch();
            self.constant(expected, site.pc | 1);
            self.xor(scratch, target, src(expected), W32);
            let other = self.new_block();
            let site = self.limited_edge(site);
            self.end(Terminator::CondBranch {
                cond: x(scratch),
                true_target: other,
                false_target: site,
            });
            self.begin(other);
        }
        // The key of the target if the branch sets EPSR.T, otherwise odd.
        self.xor(scratch, target, imm(1), W32);
        self.leave_for(scratch);
    }

    /// Leaves the region for the even address in `target`, which ends the
    /// current instruction.
    pub(super) fn indirect_branch(&mut self, target: u8) {
        self.finish_branch();
        self.leave_for(target);
    }

    /// Completes the state after the current instruction, which branches.
    fn finish_branch(&mut self) {
        self.flags_to_host(flag::ALL);
        self.uncounted += 1;
    }

    fn leave_for(&mut self, target: u8) {
        self.end(Terminator::IndirectBranch {
            target: x(target),
            possible_targets: Vec::new(),
        });
    }

    /// BL and BLX: `LR` is the address of the next instruction with bit 0
    /// set.
    pub(super) fn link(&mut self, return_address: u32) {
        self.define(LR);
        self.constant(LR, return_address | 1);
    }
}
