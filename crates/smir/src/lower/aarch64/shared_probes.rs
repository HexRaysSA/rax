//! Accesses of a block that share one fast-TLB probe.
//!
//! The first access of a run probes the fast TLB for all bytes that the run
//! touches and keeps the host address of the lowest one in a register that the
//! linked region has taken. The accesses behind it only compare this register
//! with 0, which stands for a missing translation: the range crosses a page, the
//! page has no entry, or a callback has run since the probe. An access without a
//! translation has a probe of its own out of line, and calls the helper if this
//! one misses as well.
//!
//! None of this changes NZCV.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::hash::FastHashMap;
use crate::ir::SmirBlock;
use crate::ir::ops::{ArmHostAccess, ArmRuntimeOp, OpKind};
use crate::ir::types::{Address, BlockId, OpWidth, SignExtend, VReg};
use crate::lower::LowerError;
use crate::lower::runs::{BlockRuns, Member, Run, lowest_address};
use crate::optimize::ordinary_access;

use super::Aarch64Lowerer;
use super::fast_tlb::{FastTlbAccess, FastTlbProbe, SlowBranchKind};

/// Most runs that can have a host address at the same time.
pub(super) const MAX_HOST_ADDRESSES: usize = 3;

/// The runs of a block.
struct BlockProbes {
    runs: BlockRuns,
    /// Position of the access of each instruction that has exactly one.
    accesses: FastHashMap<u64, Option<usize>>,
    /// The ordinary accesses of the others, by their address.
    several: Vec<ListedAccess>,
}

/// One of the accesses of an instruction with several of them.
struct ListedAccess {
    guest_pc: u64,
    address: Address,
    position: usize,
}

/// A run whose range has been probed.
#[derive(Clone, Copy)]
struct ActiveRun {
    run: usize,
    register: u8,
}

/// The register with the host address that an access uses.
#[derive(Clone, Copy)]
pub(super) struct HostAddress {
    register: u8,
    /// This access is the one that sets the register.
    starts: bool,
}

/// The shared probes of a linked region.
#[derive(Default)]
pub(super) struct SharedProbes {
    blocks: FastHashMap<BlockId, BlockProbes>,
    /// The registers that hold host addresses.
    pub(super) registers: Vec<u8>,
    /// The block that is being lowered.
    block: Option<BlockId>,
    active: Vec<ActiveRun>,
}

/// Whether no run contains accesses on both sides of `kind`. The other
/// operations work on registers they name.
pub(super) fn ends_runs(kind: &OpKind) -> bool {
    match kind {
        OpKind::Load { .. }
        | OpKind::LoadPair { .. }
        | OpKind::VLoad { .. }
        | OpKind::Store { .. }
        | OpKind::StorePair { .. }
        | OpKind::VStore { .. }
        | OpKind::ArmRuntime(ArmRuntimeOp::Load { .. })
        | OpKind::DivU { .. }
        | OpKind::DivS { .. } => false,
        // Only the callbacks of the exclusive monitor drop translations.
        OpKind::ArmHostAccess(access) => access.is_exclusive(),
        _ => {
            kind.reads_memory()
                || kind.writes_memory()
                || kind.has_side_effects() && !kind.has_fp_status_side_effects()
        }
    }
}

impl BlockProbes {
    /// The runs of the accesses of `block` at positions for which `joins` holds, or
    /// `None` if it has none.
    fn new(block: &SmirBlock, joins: impl Fn(usize) -> bool) -> Option<Self> {
        let runs = BlockRuns::of_accesses(block, ends_runs, joins);
        if runs.is_empty() {
            return None;
        }
        let mut accesses = FastHashMap::default();
        for (position, op) in block.ops.iter().enumerate() {
            if op.kind.reads_memory() || op.kind.writes_memory() {
                accesses
                    .entry(op.guest_pc)
                    .and_modify(|only| *only = None)
                    .or_insert(Some(position));
            }
        }
        let is_listed = |guest_pc| accesses.get(&guest_pc) == Some(&None);
        let listed = block.ops.iter().enumerate().filter_map(|(position, op)| {
            let (address, ..) = ordinary_access(&op.kind).filter(|_| is_listed(op.guest_pc))?;
            Some(ListedAccess {
                guest_pc: op.guest_pc,
                address: address.clone(),
                position,
            })
        });
        let several = listed.collect();
        Some(Self {
            runs,
            accesses,
            several,
        })
    }

    /// Position of the access to `address` of the instruction at `guest_pc`, or `None`
    /// if it has two of them.
    fn position(&self, guest_pc: u64, address: &Address) -> Option<usize> {
        if let Some(position) = *self.accesses.get(&guest_pc)? {
            return Some(position);
        }
        let mut same = self
            .several
            .iter()
            .filter(|access| access.guest_pc == guest_pc && access.address == *address);
        let first = same.next()?;
        same.next().is_none().then_some(first.position)
    }
}

impl SharedProbes {
    /// The shared probes of the accesses for which `joins` holds, given the block and
    /// the position in it.
    pub(super) fn new<'a>(
        blocks: impl Iterator<Item = &'a SmirBlock>,
        joins: impl Fn(BlockId, usize) -> bool,
    ) -> Self {
        let mut probes = Self::default();
        for block in blocks {
            let runs = BlockProbes::new(block, |position| joins(block.id, position));
            if let Some(runs) = runs {
                probes.blocks.insert(block.id, runs);
            }
        }
        probes
    }

    /// Offset of the TLB pointer for the access at `position` of `block`, which
    /// uses the one at `own` by itself. `None` if the access needs no probe.
    pub(super) fn probed_table(&self, block: BlockId, position: usize, own: i32) -> Option<i32> {
        let runs = self.blocks.get(&block).map(|block| &block.runs);
        let member = runs.and_then(|runs| runs.member(position).map(|member| (runs, member)));
        match member {
            Some((runs, _)) if runs.follows(position) => None,
            Some((runs, member)) if runs.run(&member).writes => {
                Some(Aarch64GuestRegs::WRITE_TLB_PTR_OFFSET)
            }
            _ => Some(own),
        }
    }

    /// Number of probes in `block` that each further register for host
    /// addresses saves.
    pub(super) fn saved_probes(&self, block: BlockId) -> [u64; MAX_HOST_ADDRESSES] {
        let Some(block) = self.blocks.get(&block) else {
            return [0; MAX_HOST_ADDRESSES];
        };
        std::array::from_fn(|registers| {
            block.runs.shared_accesses(registers + 1) - block.runs.shared_accesses(registers)
        })
    }

    /// Note that the next operations are those of `block`, or that they belong
    /// to no block.
    pub(super) fn begin_block(&mut self, block: Option<BlockId>) {
        self.block = block;
        self.active.clear();
    }

    /// Whether the next operations are those of a block, not of a slow path.
    pub(super) fn is_in_block(&self) -> bool {
        self.block.is_some()
    }

    /// The run of the access of the instruction at `guest_pc` in the current block to
    /// `bytes` bytes at `address`.
    fn member(&self, guest_pc: u64, address: &Address, bytes: u32) -> Option<(Member, Run)> {
        let block = self.blocks.get(&self.block?)?;
        let position = block.position(guest_pc, address)?;
        let member = block.runs.member(position)?;
        (member.bytes == bytes).then(|| (member, block.runs.run(&member)))
    }

    /// The register with the host address of `run` for its access `member`.
    fn held_address(&mut self, member: &Member, run: &Run) -> Option<u8> {
        let index = self
            .active
            .iter()
            .position(|active| active.run == member.run)?;
        let register = self.active[index].register;
        if run.last == member.position {
            self.active.remove(index);
        }
        Some(register)
    }

    /// A register for the host address of the run of `member`.
    fn start_run(&mut self, member: &Member) -> Option<u8> {
        let register = self.registers.iter().copied().find(|register| {
            self.active
                .iter()
                .all(|active| active.register != *register)
        })?;
        self.active.push(ActiveRun {
            run: member.run,
            register,
        });
        Some(register)
    }
}

impl Aarch64Lowerer {
    /// The probe of an access that shares its translation with others, or `None`
    /// if it has to translate its own address. The access transfers `bytes`
    /// bytes in `elements` elements.
    pub(super) fn try_emit_shared_probe(
        &mut self,
        guest_pc: u64,
        addr: &Address,
        operands: &[VReg],
        bytes: u32,
        elements: u32,
    ) -> Result<Option<FastTlbProbe>, LowerError> {
        let Some(linked) = &mut self.linked else {
            return Ok(None);
        };
        let probes = &mut linked.probes;
        let Some((member, run)) = probes.member(guest_pc, addr, bytes) else {
            return Ok(None);
        };

        let (mut probe, register) = if let Some(register) = probes.held_address(&member, &run) {
            (self.emit_held_address(register, operands)?, register)
        } else {
            if run.last == member.position {
                return Ok(None);
            }
            let Some(lowest) = lowest_address(addr, &member) else {
                return Ok(None);
            };
            let Some(register) = probes.start_run(&member) else {
                return Ok(None);
            };
            let table = if run.writes {
                Aarch64GuestRegs::WRITE_TLB_PTR_OFFSET
            } else {
                Aarch64GuestRegs::READ_TLB_PTR_OFFSET
            };
            let result = Some(register);
            let recent = self.try_emit_recent_probe(
                guest_pc, table, &lowest, operands, run.span, elements, result,
            )?;
            let mut probe = match recent {
                Some(probe) => probe,
                None => {
                    let mut probe = self.emit_range_probe(
                        guest_pc, table, &lowest, operands, run.span, false, result,
                    )?;
                    probe.lookup = self.completed_lookup(&probe, table, &lowest, run.span);
                    probe
                }
            };
            probe.shared = Some(HostAddress {
                register,
                starts: true,
            });
            (probe, register)
        };

        let unit = bytes / elements;
        if member.offset % unit == 0 {
            probe.offset = member.offset / unit;
        } else {
            let own = probe.scratches.registers[1];
            let offset = i64::from(member.offset);
            self.emit_addsub_imm(own, register, offset, false, false, OpWidth::W64)?;
            probe.host_addr = own;
        }
        Ok(Some(probe))
    }

    /// Use the host address in `register`, or branch away if it is 0.
    fn emit_held_address(
        &mut self,
        register: u8,
        operands: &[VReg],
    ) -> Result<FastTlbProbe, LowerError> {
        let avoid = self.physical_registers(operands.iter().copied());
        let scratches = self.take_scratches(&avoid, 3, true)?;
        let free = [scratches.registers[2], scratches.registers[0]];
        let missing = self.code.position();
        self.emit(0xb400_0000 | u32::from(register)); // cbz register, slow
        Ok(FastTlbProbe {
            scratches,
            host_addr: register,
            index: None,
            index_is_scaled: false,
            offset: 0,
            free,
            branch_sites: vec![(missing, SlowBranchKind::Cbz(register))],
            shared: Some(HostAddress {
                register,
                starts: false,
            }),
            recent: None,
            lookup: None,
        })
    }

    /// Perform an access whose run has no translation, with a probe of its own.
    /// No block is being lowered.
    pub(super) fn emit_access_alone(
        &mut self,
        guest_pc: u64,
        addr: &Address,
        access: FastTlbAccess,
        address: HostAddress,
    ) -> Result<(), LowerError> {
        if address.starts {
            self.emit_mov_imm(address.register, 0, OpWidth::W64)?;
        }
        let emitted = match access {
            FastTlbAccess::Load { dst, width, sign } => {
                self.try_emit_jit_mem_fast_tlb(guest_pc, true, dst, addr, width, sign)?
            }
            FastTlbAccess::Store { src, width } => {
                let sign = SignExtend::Zero;
                self.try_emit_jit_mem_fast_tlb(guest_pc, false, src, addr, width, sign)?
            }
            FastTlbAccess::LoadPair { dsts, width } => {
                self.try_emit_fast_tlb_gpr_pair(guest_pc, dsts, addr, width, true)?
            }
            FastTlbAccess::StorePair { srcs, width } => {
                self.try_emit_fast_tlb_gpr_pair(guest_pc, srcs, addr, width, false)?
            }
            FastTlbAccess::VectorLoad { dst, width } => {
                self.lower_checked_vector_access(guest_pc, dst, addr, width, true)?;
                true
            }
            FastTlbAccess::VectorStore { src, width } => {
                self.lower_checked_vector_access(guest_pc, src, addr, width, false)?;
                true
            }
            FastTlbAccess::VectorPair {
                registers,
                width,
                is_load,
            } => {
                self.lower_checked_vector_pair(guest_pc, registers, addr, width, is_load)?;
                true
            }
            FastTlbAccess::Transfer { host, .. } => {
                // An access with a writeback belongs to no run.
                let access = ArmHostAccess {
                    host,
                    address: addr.clone(),
                    writeback: None,
                    unprivileged: false,
                };
                self.lower_host_access(guest_pc, &access)?;
                true
            }
            FastTlbAccess::Swap(_)
            | FastTlbAccess::Host(_)
            | FastTlbAccess::Instruction { .. }
            | FastTlbAccess::ClearExclusive => false,
        };
        if emitted {
            return Ok(());
        }
        Err(LowerError::UnsupportedOp {
            op: format!("AArch64 access {access:?} without a shared translation"),
        })
    }

    /// Leave no host address, because a callback can have changed the
    /// translations.
    pub(super) fn emit_forget_translations(&mut self) -> Result<(), LowerError> {
        let registers = self
            .linked
            .as_ref()
            .map_or_else(Vec::new, |linked| linked.probes.registers.clone());
        for register in registers {
            self.emit_mov_imm(register, 0, OpWidth::W64)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::ops::SmirOp;
    use crate::ir::types::{ArchReg, ArmReg, DispSize, FunctionId, MemWidth, OpId};
    use crate::ir::{SmirFunction, Terminator};
    use crate::lower::SmirLowerer;
    use crate::lower::aarch64::A64LinkedRegion;

    fn x(number: u8) -> VReg {
        VReg::Arch(ArchReg::Arm(ArmReg::X(number)))
    }

    fn at(base: u8, offset: i64) -> Address {
        Address::BaseOffset {
            base: x(base),
            offset,
            disp_size: DispSize::Auto,
        }
    }

    fn load(base: u8, offset: i64) -> OpKind {
        OpKind::Load {
            dst: x(0),
            addr: at(base, offset),
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        }
    }

    /// One block with the given operations and their guest PCs.
    fn probes(ops: Vec<(u64, OpKind)>, registers: &[u8]) -> SharedProbes {
        let mut block = SmirBlock::new(BlockId(0), 0);
        for (index, (pc, kind)) in ops.into_iter().enumerate() {
            block.push_op(SmirOp::new(OpId(index as u16), pc, kind));
        }
        let mut probes = SharedProbes::new([&block].into_iter(), |_, _| true);
        probes.registers = registers.to_vec();
        probes.begin_block(Some(block.id));
        probes
    }

    /// Number of TLB entries that the code of a block with `accesses` reads if no
    /// access takes a slow path. Each access is an instruction.
    fn probes_of(accesses: Vec<OpKind>) -> usize {
        probes_in((0x1000..).step_by(4).zip(accesses).collect())
    }

    /// The same for accesses with their guest PCs.
    fn probes_in(accesses: Vec<(u64, OpKind)>) -> usize {
        let mut block = SmirBlock::new(BlockId(0), 0x1000);
        for (index, (pc, kind)) in accesses.into_iter().enumerate() {
            block.push_op(SmirOp::new(OpId(index as u16), pc, kind));
        }
        block.set_terminator(Terminator::Branch { target: BlockId(1) });
        let mut function = SmirFunction::new(FunctionId(0), BlockId(0), 0x1000);
        function.blocks = vec![block, SmirBlock::new(BlockId(1), 0x2000)];

        let mut lowerer = Aarch64Lowerer::new();
        lowerer.set_hybrid_state_regs(true);
        lowerer.set_mem_helpers(true);
        lowerer.set_fast_tlb(true);
        lowerer.set_native_exits([(BlockId(1), 0x2000)].into());
        lowerer.set_linked_region(A64LinkedRegion {
            entry_pc: 0x1000,
            longest_pass: 100,
            ..Default::default()
        });
        let result = lowerer.lower_function(&function).expect("lower the block");
        let code = lowerer.finalize().expect("finalize the code");
        let block = result.block_offsets[&BlockId(0)]..result.block_offsets[&BlockId(1)];
        code[block]
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .filter(|word| word & 0xffff_8000 == 0xa940_0000) // ldp x, x, [x]
            .count()
    }

    #[test]
    fn a_run_has_one_probe() {
        let near = |base: u8| (0..4).map(move |index| load(base, 8 * index));
        assert_eq!(probes_of(vec![load(1, 0)]), 1);
        assert_eq!(probes_of(near(1).collect()), 1);
        assert_eq!(probes_of(near(1).chain(near(2)).collect()), 2);
        // Accesses of different objects or far from each other.
        assert_eq!(probes_of((1..5).map(|base| load(base, 0)).collect()), 4);
        assert_eq!(probes_of(vec![load(1, 0), load(1, 256)]), 2);
    }

    #[test]
    fn an_access_in_its_encoding_belongs_to_a_run() {
        let access = |host, offset, unprivileged| {
            OpKind::ArmHostAccess(ArmHostAccess {
                host,
                address: Address::BaseOffset {
                    base: x(1),
                    offset,
                    disp_size: DispSize::Auto,
                },
                writeback: None,
                unprivileged,
            })
        };
        const LDR_S3: u32 = 0xbd40_0003;
        const LDR_X3: u32 = 0xf940_0003;
        const LDAR_X3: u32 = 0xc8df_fc03;
        let singles = (0..4).map(|index| access(LDR_S3, 4 * index, false));
        assert_eq!(probes_of(singles.collect()), 1);
        let single = access(LDR_S3, 8, false);
        assert_eq!(probes_of(vec![load(1, 0), single, load(1, 16)]), 1);
        // Others have more conditions, but keep the translation of the run.
        let unprivileged = access(LDR_X3, 8, true);
        assert_eq!(probes_of(vec![load(1, 0), unprivileged, load(1, 16)]), 2);
        let ordered = access(LDAR_X3, 8, false);
        assert_eq!(probes_of(vec![load(1, 0), ordered, load(1, 16)]), 2);
    }

    #[test]
    fn the_address_tells_the_accesses_of_an_instruction_apart() {
        let probes = probes(
            vec![
                (0, load(1, 0)),
                (4, load(1, 8)),
                (4, load(1, 16)),
                (8, load(1, 24)),
                (12, load(1, 32)),
                (12, load(1, 32)),
            ],
            &[9],
        );
        let offset = |guest_pc, offset, bytes| {
            let member = probes.member(guest_pc, &at(1, offset), bytes);
            member.map(|(member, _)| (member.position, member.offset))
        };
        assert_eq!(offset(0, 0, 8), Some((0, 0)));
        assert_eq!(offset(4, 8, 8), Some((1, 8)));
        assert_eq!(offset(4, 16, 8), Some((2, 16)));
        assert_eq!(offset(4, 24, 8), None);
        assert_eq!(offset(8, 24, 8), Some((3, 24)));
        assert_eq!(offset(8, 24, 4), None);
        // The value of the base can be another one at the second access.
        assert_eq!(offset(12, 32, 8), None);
        assert_eq!(offset(16, 40, 8), None);
    }

    #[test]
    fn the_accesses_of_a_register_list_have_one_probe() {
        let list = |guest_pc, base| (0..4).map(move |index| (guest_pc, load(base, 8 * index)));
        assert_eq!(probes_in(list(0x1000, 1).collect()), 1);
        let both = list(0x1000, 1).chain(list(0x1004, 2));
        assert_eq!(probes_in(both.collect()), 2);
        let same = (0..3).map(|_| (0x1000, load(1, 0)));
        assert_eq!(probes_in(same.collect()), 3);
    }

    #[test]
    fn a_register_is_free_again_after_the_last_access_of_a_run() {
        let mut probes = probes(
            vec![
                (0, load(1, 0)),
                (4, load(2, 0)),
                (8, load(1, 8)),
                (12, load(2, 8)),
                (16, load(2, 16)),
            ],
            &[9],
        );
        let (first, run) = probes.member(0, &at(1, 0), 8).unwrap();
        assert_eq!(probes.held_address(&first, &run), None);
        assert_eq!(probes.start_run(&first), Some(9));
        let (other, _) = probes.member(4, &at(2, 0), 8).unwrap();
        assert_eq!(probes.start_run(&other), None);
        let (last, run) = probes.member(8, &at(1, 8), 8).unwrap();
        assert_eq!(probes.held_address(&last, &run), Some(9));
        assert_eq!(probes.held_address(&last, &run), None);
        let (other, _) = probes.member(12, &at(2, 8), 8).unwrap();
        assert_eq!(probes.start_run(&other), Some(9));
        assert_eq!(probes.saved_probes(BlockId(0)), [2, 1, 0]);
    }

    #[test]
    fn an_interpreted_instruction_ends_the_runs() {
        let execute = OpKind::ArmRuntime(ArmRuntimeOp::Execute {
            raw: 0xd503_201f,
            target: None,
        });
        let probes = probes(vec![(0, load(1, 0)), (4, execute), (8, load(1, 8))], &[9]);
        assert!(probes.blocks.is_empty());
    }
}
