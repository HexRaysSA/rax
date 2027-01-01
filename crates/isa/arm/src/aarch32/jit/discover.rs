//! Selection of the instructions of a region.
//!
//! A region starts at one address and follows direct branches in the same
//! instruction set. Calls are not followed, but the return address starts a
//! block, so that a return enters the region again.

use super::cache::{Start, page_of};
use super::config::admits;
use super::coprocessor::system_transfer;
use super::views::{code_key, is_same_section};
use super::{PAGE_SIZE, RegionEnv};
use rax_model_arm::decoder::{DecodedInsn, Decoder, Mnemonic, ThumbDecoder};
use rax_smir::abi::aarch32::region::a32_jump_target;
use rax_smir::lower::cross::arm::aarch32::region::op::{
    Address, AluKind, CalloutFlow, Dest, Index, Insn, ItState, LoadKind, Offset, Op, Operand2,
    PcWrite, Value,
};
use rax_smir::lower::cross::arm::aarch32::region::{Block, Region, RegionConfig, decode};
use std::collections::VecDeque;

/// Instructions after which a block ends at the next instruction boundary
/// outside an IT block. The budget is charged per block, so a run cannot use
/// native code for its last few instructions.
const BLOCK_LIMIT: usize = 32;
const REGION_BLOCKS: usize = 48;
/// Instructions after which no further block is added.
const REGION_LIMIT: usize = 192;
/// Upper bound of the service sites of a region. It has at most two for each
/// instruction, and four for each in the first block of a loop. There are fewer than
/// 230 instructions: the last block can exceed the limit.
pub(super) const SITE_CAPACITY: usize = 1024;

/// The bytes a region was compiled from, within one page.
#[derive(Clone, Debug)]
pub(super) struct Source {
    /// Guest address of the page.
    pub(super) page: u32,
    pub(super) identity: u64,
    /// [`RegionEnv::loads_code`] of the page.
    pub(super) loads_code: bool,
    /// Offset of the first byte in the page.
    pub(super) offset: usize,
    /// Instructions and the constants that they load.
    pub(super) bytes: Vec<u8>,
}

impl Source {
    /// What the page must have for the region to be valid.
    pub(super) fn key(&self) -> u64 {
        code_key(self.identity, self.loads_code)
    }

    /// Whether the page still has these bytes. `read` gives the code page at
    /// a guest address with its identity, and `buffer` is overwritten.
    pub(super) fn is_current(
        &self,
        buffer: &mut [u8; PAGE_SIZE],
        read: &mut impl FnMut(u32, &mut [u8; PAGE_SIZE]) -> Option<u64>,
    ) -> bool {
        let range = self.offset..self.offset + self.bytes.len();
        read(self.page, buffer) == Some(self.identity) && buffer[range] == self.bytes[..]
    }
}

pub(super) struct Discovery {
    pub(super) region: Region,
    /// The decoding of each instruction, in block order. Thumb code has none on
    /// a core without Thumb.
    pub(super) decoded: Vec<Option<DecodedInsn>>,
    pub(super) sources: Vec<Source>,
}

impl Discovery {
    /// Whether the region is one instruction that ends it in the interpreter.
    pub(super) fn is_lone_exit(&self) -> bool {
        let [block] = &self.region.blocks[..] else {
            return false;
        };
        matches!(&block.insns[..], [insn] if insn.op == Op::Callout(CalloutFlow::Ends))
    }
}

struct Decoded {
    insn: Insn,
    decoded: Option<DecodedInsn>,
    /// Address and size of the constant that the instruction loads, if the
    /// native code contains it.
    literal: Option<(u32, u32)>,
}

/// Consecutive instructions that become one block.
struct Chain {
    start: u32,
    steps: Vec<Decoded>,
}

impl Chain {
    /// Whether a jump to `address` with the state `it` reaches the start of the
    /// chain.
    fn starts_at(&self, address: u32, it: ItState) -> bool {
        let first = self.steps.first();
        self.start == address && first.is_none_or(|step| step.insn.it == it)
    }
}

struct CodePage {
    address: u32,
    identity: u64,
    loads_code: bool,
    bytes: Box<[u8; PAGE_SIZE]>,
    used: Option<(usize, usize)>,
}

struct Explorer<'a, E> {
    env: &'a mut E,
    config: &'a RegionConfig,
    /// Where the region starts. TLB maintenance by address ends the jump
    /// targets of one section, so all code of a region is in this one.
    start: u32,
    thumb: bool,
    decoder: Decoder,
    pages: Vec<CodePage>,
    chains: Vec<Chain>,
    pending: VecDeque<Successor>,
    instructions: usize,
}

/// An address where a block of the region can start.
#[derive(Clone, Copy)]
struct Successor {
    address: u32,
    /// CPSR.IT there. The first block and one after a [split of an IT
    /// block](Op::splits_it_block) can start inside an IT block.
    it: ItState,
    /// The code before it has an exclusive load whose store has not come yet.
    /// The two only make a pair within one region.
    in_pair: bool,
}

/// What the runtime knows about addresses in the code.
pub(super) struct KnownCode<C, U> {
    /// Whether an address already has code for a state of an IT block. It is not
    /// included again, except between an exclusive load and its store.
    pub(super) is_compiled: C,
    /// Whether an exclusive load has to use the shared monitor.
    pub(super) is_unpairable: U,
}

/// Collects the region that starts at `start`, or `None` if its first
/// instruction cannot be compiled.
pub(super) fn discover<E: RegionEnv>(
    env: &mut E,
    config: &RegionConfig,
    start: Start,
    known: KnownCode<impl Fn(u32, ItState) -> bool, impl Fn(u32) -> bool>,
) -> Option<Discovery> {
    let thumb = start.target & 1 != 0;
    let address = start.target & !1;
    let decoder = if thumb {
        Decoder::new_thumb()
    } else {
        Decoder::new_arm()
    };
    let mut explorer = Explorer {
        env,
        config,
        start: address,
        thumb,
        decoder,
        pages: Vec::new(),
        chains: Vec::new(),
        pending: VecDeque::from([Successor {
            address,
            it: start.it,
            in_pair: false,
        }]),
        instructions: 0,
    };
    while let Some(next) = explorer.pending.pop_front() {
        if explorer.split_at(next.address, next.it) {
            continue;
        }
        if explorer.chains.len() >= REGION_BLOCKS || explorer.instructions >= REGION_LIMIT {
            break;
        }
        let is_first = explorer.chains.is_empty();
        if !is_first && !next.in_pair && (known.is_compiled)(next.address, next.it) {
            continue;
        }
        explorer.follow(next, &known.is_unpairable);
        if explorer.chains.is_empty() {
            return None;
        }
    }
    Some(explorer.finish())
}

impl<E: RegionEnv> Explorer<'_, E> {
    /// Whether a block starts at `address` in the state `it`, after splitting
    /// the chain that contains it.
    fn split_at(&mut self, address: u32, it: ItState) -> bool {
        for index in 0..self.chains.len() {
            if self.chains[index].starts_at(address, it) {
                return true;
            }
            let position = self.chains[index]
                .steps
                .iter()
                .position(|step| step.insn.pc == address && step.insn.it == it);
            if let Some(position) = position {
                let steps = self.chains[index].steps.split_off(position);
                self.chains.push(Chain {
                    start: address,
                    steps,
                });
                return true;
            }
        }
        false
    }

    /// Decodes the chain at `start` and queues its successors.
    fn follow(&mut self, start: Successor, is_unpairable: impl Fn(u32) -> bool) {
        let mut steps: Vec<Decoded> = Vec::new();
        let mut address = start.address;
        let mut in_pair = start.in_pair;
        let mut it = start.it;
        loop {
            let is_known = self.chains.iter().any(|chain| chain.starts_at(address, it));
            if is_known && !steps.is_empty() {
                break;
            }
            if !it.is_active() && steps.len() >= BLOCK_LIMIT {
                self.pending.push_back(Successor {
                    address,
                    it,
                    in_pair,
                });
                break;
            }
            let Some(mut step) = self.decode(address, it) else {
                break;
            };
            if self.config.shared {
                match step.insn.op {
                    Op::LoadExclusive(_) if is_unpairable(address) => {
                        step.insn.op = Op::System(CalloutFlow::Falls);
                    }
                    Op::LoadExclusive(_) => in_pair = true,
                    Op::StoreExclusive { .. } => in_pair = false,
                    _ => {}
                }
            }
            address = step.insn.next();
            it = next_it(&step, it);
            // Another instruction before the last one of an IT block that can
            // branch is served, and the block goes on behind it.
            let op = &step.insn.op;
            let ends = op.is_control() && (!it.is_active() || op.splits_it_block());
            steps.push(step);
            if ends {
                self.queue_successors(&steps[steps.len() - 1], it, in_pair);
                break;
            }
        }
        if steps.is_empty() {
            return;
        }
        for step in &steps {
            let code = (step.insn.pc, u32::from(step.insn.size));
            for (address, size) in std::iter::once(code).chain(step.literal) {
                for page in &mut self.pages {
                    page.mark_used(address, size);
                }
            }
        }
        self.instructions += steps.len();
        self.chains.push(Chain {
            start: start.address,
            steps,
        });
    }

    /// Queues the addresses after the last instruction of a chain. `it` is
    /// CPSR.IT after it, and `in_pair` is that of the straight line.
    fn queue_successors(&mut self, step: &Decoded, it: ItState, in_pair: bool) {
        let insn = &step.insn;
        let next = insn.next();
        let falls_through = match insn.op {
            Op::Branch {
                target,
                thumb,
                link,
            } => {
                if link.is_none() && thumb == self.thumb {
                    self.pending.push_back(Successor {
                        address: target,
                        it: ItState::default(),
                        in_pair: false,
                    });
                }
                insn.condition.is_some() || link.is_some()
            }
            Op::CompareBranch { target, .. } => {
                self.pending.push_back(Successor {
                    address: target,
                    it: ItState::default(),
                    in_pair: false,
                });
                true
            }
            Op::BranchRegister { link, .. } => insn.condition.is_some() || link.is_some(),
            Op::BranchLinkSuffix { .. } | Op::SelectTranslation { .. } => true,
            // The handler can return to the next instruction.
            Op::SupervisorCall { .. } => true,
            Op::Raise | Op::Callout(_) => step.decoded.as_ref().is_some_and(|decoded| {
                decoded
                    .cond
                    .is_some_and(|condition| condition != rax_model_arm::decoder::Condition::AL)
                    || !matches!(
                        decoded.mnemonic,
                        Mnemonic::UNKNOWN | Mnemonic::UNDEFINED | Mnemonic::UDF | Mnemonic::BKPT
                    )
            }),
            _ => insn.condition.is_some(),
        };
        if falls_through {
            self.pending.push_front(Successor {
                address: next,
                it,
                in_pair,
            });
        }
    }

    /// Decodes the instruction at `address`, or returns `None` if it cannot
    /// be fetched or must not run natively.
    fn decode(&mut self, address: u32, it: ItState) -> Option<Decoded> {
        if self.env.is_hooked(address) {
            return None;
        }
        let first = self.halfword(address)?;
        let mut bytes = [0; 4];
        bytes[..2].copy_from_slice(&first.to_le_bytes());
        let wide = if self.thumb {
            self.config.profile.has_thumb2() && ThumbDecoder::is_32bit_instruction(first)
        } else {
            true
        };
        let size: u8 = if wide {
            let second = self.halfword(address.wrapping_add(2))?;
            bytes[2..].copy_from_slice(&second.to_le_bytes());
            4
        } else {
            2
        };
        let decoded = self
            .decoder
            .decode_for_isa(&bytes[..usize::from(size)], self.config.profile.isa)
            .ok()
            .filter(|decoded| decoded.size == size);
        let Some(decoded) = decoded else {
            let insn = Insn {
                pc: address,
                size,
                it,
                condition: None,
                op: Op::Raise,
            };
            return Some(Decoded {
                insn,
                decoded: None,
                literal: None,
            });
        };
        let is_missing =
            !admits(self.env.cpu(), &decoded, it.0) || !self.env.has_instruction(&decoded);
        let mut insn = if is_missing {
            decode::undefined(&decoded, address, it)
        } else {
            region_instruction(&decoded, address, it, self.config)
        };
        let literal = self.resolve_literal(&mut insn);
        Some(Decoded {
            insn,
            decoded: Some(decoded),
            literal,
        })
    }

    /// Replaces a load of a constant that is in the page of the instruction
    /// by the constant, and returns its address and size. A store to the
    /// constant ends the region like a store to the code, which no other CPU
    /// may do unnoticed.
    fn resolve_literal(&self, insn: &mut Insn) -> Option<(u32, u32)> {
        let config = self.config;
        if config.shared || config.foreign_code_changes || config.big_endian {
            return None;
        }
        let Op::Load {
            dest,
            kind,
            address:
                Address {
                    base: Value::Const(base),
                    offset: Offset::Const(offset),
                    index: Index::Offset,
                    as_user: false,
                    ..
                },
        } = insn.op
        else {
            return None;
        };
        let address = base.wrapping_add(offset);
        let size = u32::from(kind.size());
        if address % size != 0 {
            return None;
        }
        let page = self
            .pages
            .iter()
            .find(|page| page.address == page_of(insn.pc))
            .filter(|page| page.address == page_of(address) && page.loads_code)?;
        let start = (address - page.address) as usize;
        let mut bytes = [0; 4];
        bytes[..size as usize].copy_from_slice(&page.bytes[start..start + size as usize]);
        let value = extend(kind, u32::from_le_bytes(bytes));
        insn.op = match dest {
            Dest::Pc(write) => branch_to_constant(write, value)?,
            Dest::Reg(_) | Dest::None => Op::Alu {
                kind: AluKind::Mov,
                dest,
                rn: Value::Const(0),
                operand2: Operand2::Const { value, carry: None },
                flags: false,
            },
        };
        Some((address, size))
    }

    fn halfword(&mut self, address: u32) -> Option<u16> {
        if !is_same_section(address, self.start) {
            return None;
        }
        let page_address = address & !(PAGE_SIZE as u32 - 1);
        let index = match self
            .pages
            .iter()
            .position(|page| page.address == page_address)
        {
            Some(index) => index,
            None => {
                let mut bytes = Box::new([0; PAGE_SIZE]);
                let identity = self.env.code_page(page_address, &mut bytes)?;
                self.pages.push(CodePage {
                    address: page_address,
                    identity,
                    loads_code: self.env.loads_code(page_address),
                    bytes,
                    used: None,
                });
                self.pages.len() - 1
            }
        };
        let offset = (address - page_address) as usize;
        let bytes = &self.pages[index].bytes;
        Some(u16::from_le_bytes([bytes[offset], *bytes.get(offset + 1)?]))
    }

    fn finish(mut self) -> Discovery {
        self.chains.sort_by_key(|chain| chain.start);
        let mut blocks = Vec::with_capacity(self.chains.len());
        let mut decoded = Vec::with_capacity(self.instructions);
        for chain in self.chains {
            // If the state is active, the block has split an IT block, or the
            // code after it could not be decoded.
            let last = chain.steps.last();
            let end_it = last.map_or(ItState::default(), |step| next_it(step, step.insn.it));
            let mut insns = Vec::with_capacity(chain.steps.len());
            for step in chain.steps {
                insns.push(step.insn);
                decoded.push(step.decoded);
            }
            blocks.push(Block {
                pc: chain.start,
                thumb: self.thumb,
                insns,
                end_it,
            });
        }
        let sources = self
            .pages
            .into_iter()
            .filter_map(|page| {
                let (from, to) = page.used?;
                Some(Source {
                    page: page.address,
                    identity: page.identity,
                    loads_code: page.loads_code,
                    offset: from,
                    bytes: page.bytes[from..to].to_vec(),
                })
            })
            .collect();
        Discovery {
            region: Region { blocks },
            decoded,
            sources,
        }
    }
}

impl CodePage {
    /// Extends the used range by the part of an instruction in this page.
    fn mark_used(&mut self, address: u32, size: u32) {
        for byte in address..address.saturating_add(size) {
            if byte & !(PAGE_SIZE as u32 - 1) == self.address {
                let offset = (byte - self.address) as usize;
                let (from, to) = self.used.unwrap_or((offset, offset));
                self.used = Some((from.min(offset), to.max(offset + 1)));
            }
        }
    }
}

/// The instruction at `address` for a region of a CPU that has it. `it` is
/// CPSR.IT before it.
pub(super) fn region_instruction(
    decoded: &DecodedInsn,
    address: u32,
    it: ItState,
    config: &RegionConfig,
) -> Insn {
    let mut insn = decode::decode(decoded, address, it, config);
    if insn.op == Op::System(CalloutFlow::Falls) {
        let next = insn.next() | u32::from(decoded.state.is_thumb());
        let next = a32_jump_target(next, it.advance().status());
        if let Some(op) = system_transfer(decoded, config, next) {
            insn.op = op;
        }
    }
    insn
}

/// The value that a load of `kind` has for the bytes `value`.
fn extend(kind: LoadKind, value: u32) -> u32 {
    match kind {
        LoadKind::Word | LoadKind::Half | LoadKind::Byte => value,
        LoadKind::SignedHalf => value as u16 as i16 as u32,
        LoadKind::SignedByte => value as u8 as i8 as u32,
    }
}

/// The branch that a write of `value` to the PC is. The result of an
/// interworking write is UNPREDICTABLE for an A32 address that is not a
/// multiple of 4 and stays with the load.
fn branch_to_constant(write: PcWrite, value: u32) -> Option<Op> {
    let (target, thumb) = match write {
        PcWrite::Interwork if value & 3 == 2 => return None,
        PcWrite::Interwork => (value & !1, value & 1 != 0),
        PcWrite::Arm => (value & !3, false),
        PcWrite::Thumb => (value & !1, true),
        PcWrite::Return => return None,
    };
    Some(Op::Branch {
        target,
        thumb,
        link: None,
    })
}

/// CPSR.IT after an instruction that did not branch.
fn next_it(step: &Decoded, it: ItState) -> ItState {
    let begins = step.insn.op == Op::Nop
        && step
            .decoded
            .as_ref()
            .is_some_and(|decoded| decoded.mnemonic == Mnemonic::IT);
    if begins {
        ItState::begin(step.decoded.as_ref().map_or(0, |decoded| decoded.raw))
    } else if it.is_active() {
        it.advance()
    } else {
        ItState::default()
    }
}
