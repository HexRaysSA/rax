//! Selection of the instructions of a region.
//!
//! A region starts at one address and follows direct branches in the same
//! instruction set. Calls are not followed, but the return address starts a
//! block, so that a return enters the region again.

use super::config::admits;
use super::{PAGE_SIZE, RegionEnv};
use rax_model_arm::decoder::{DecodedInsn, Decoder, Mnemonic, ThumbDecoder};
use rax_smir::lower::cross::arm::aarch32::region::op::{CalloutFlow, Insn, ItState, Op};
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
/// instruction, of which there are fewer than 256: the last block can exceed
/// both limits.
pub(super) const SITE_CAPACITY: usize = 512;

/// The bytes a region was compiled from, within one page.
#[derive(Clone, Debug)]
pub(super) struct Source {
    /// Guest address of the page.
    pub(super) page: u32,
    pub(super) identity: u64,
    /// Offset of the first byte in the page.
    pub(super) offset: usize,
    pub(super) bytes: Vec<u8>,
}

impl Source {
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
    /// The decoding of each instruction, in block order. An undecodable word
    /// has none and is a callout.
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
}

/// Consecutive instructions that become one block.
struct Chain {
    start: u32,
    steps: Vec<Decoded>,
}

struct CodePage {
    address: u32,
    identity: u64,
    bytes: Box<[u8; PAGE_SIZE]>,
    used: Option<(usize, usize)>,
}

struct Explorer<'a, E> {
    env: &'a mut E,
    config: &'a RegionConfig,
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
    /// The code before it has an exclusive load whose store has not come yet.
    /// The two only make a pair within one region.
    in_pair: bool,
}

/// What the runtime knows about addresses in the code.
pub(super) struct KnownCode<C, U> {
    /// Whether an address already has code. It is not included again, except
    /// between an exclusive load and its store.
    pub(super) is_compiled: C,
    /// Whether an exclusive load has to run in the interpreter.
    pub(super) is_unpairable: U,
}

/// Collects the region that starts at `start`, or `None` if its first
/// instruction cannot be compiled.
pub(super) fn discover<E: RegionEnv>(
    env: &mut E,
    config: &RegionConfig,
    start: u32,
    thumb: bool,
    known: KnownCode<impl Fn(u32) -> bool, impl Fn(u32) -> bool>,
) -> Option<Discovery> {
    let decoder = if thumb {
        Decoder::new_thumb()
    } else {
        Decoder::new_arm()
    };
    let mut explorer = Explorer {
        env,
        config,
        thumb,
        decoder,
        pages: Vec::new(),
        chains: Vec::new(),
        pending: VecDeque::from([Successor {
            address: start,
            in_pair: false,
        }]),
        instructions: 0,
    };
    while let Some(next) = explorer.pending.pop_front() {
        if explorer.split_at(next.address) {
            continue;
        }
        if explorer.chains.len() >= REGION_BLOCKS || explorer.instructions >= REGION_LIMIT {
            break;
        }
        if next.address != start && !next.in_pair && (known.is_compiled)(next.address) {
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
    /// Whether a block starts at `address`, after splitting the chain that
    /// contains it.
    fn split_at(&mut self, address: u32) -> bool {
        for index in 0..self.chains.len() {
            if self.chains[index].start == address {
                return true;
            }
            let position = self.chains[index]
                .steps
                .iter()
                .position(|step| step.insn.pc == address && !step.insn.it.is_active());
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
        let mut it = ItState::default();
        loop {
            if !it.is_active() {
                if self.chains.iter().any(|chain| chain.start == address) && !steps.is_empty() {
                    break;
                }
                if steps.len() >= BLOCK_LIMIT {
                    self.pending.push_back(Successor { address, in_pair });
                    break;
                }
            }
            let Some(mut step) = self.decode(address, it) else {
                break;
            };
            if self.config.shared {
                match step.insn.op {
                    Op::LoadExclusive(_) if is_unpairable(address) => {
                        step.insn.op = Op::Callout(CalloutFlow::Falls);
                    }
                    Op::LoadExclusive(_) => in_pair = true,
                    Op::StoreExclusive { .. } => in_pair = false,
                    _ => {}
                }
            }
            address = step.insn.next();
            it = next_it(&step, it);
            let ends = step.insn.op.is_control();
            steps.push(step);
            if ends {
                self.queue_successors(&steps[steps.len() - 1], in_pair);
                break;
            }
        }
        if it.is_active() {
            // The rest of an IT block cannot start a block of its own, so
            // the IT instruction ends one and the interpreter goes on.
            let first = steps
                .iter()
                .rposition(|step| !step.insn.it.is_active())
                .unwrap_or(0);
            steps.truncate(first + 1);
            if let Some(step) = steps.last_mut() {
                step.insn.op = Op::Callout(CalloutFlow::Ends);
            }
        }
        if steps.is_empty() {
            return;
        }
        for step in &steps {
            let size = u32::from(step.insn.size);
            for page in &mut self.pages {
                page.mark_used(step.insn.pc, size);
            }
        }
        self.instructions += steps.len();
        self.chains.push(Chain {
            start: start.address,
            steps,
        });
    }

    /// Queues the addresses after the last instruction of a chain. `in_pair`
    /// is that of the straight line.
    fn queue_successors(&mut self, step: &Decoded, in_pair: bool) {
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
                        in_pair: false,
                    });
                }
                insn.condition.is_some() || link.is_some()
            }
            Op::CompareBranch { target, .. } => {
                self.pending.push_back(Successor {
                    address: target,
                    in_pair: false,
                });
                true
            }
            Op::BranchRegister { link, .. } => insn.condition.is_some() || link.is_some(),
            Op::BranchLinkSuffix { .. } => true,
            Op::Callout(_) => step.decoded.as_ref().is_some_and(|decoded| {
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
                op: Op::Callout(CalloutFlow::Ends),
            };
            return Some(Decoded {
                insn,
                decoded: None,
            });
        };
        let nested_it = decoded.mnemonic == Mnemonic::IT && it.is_active();
        let is_missing =
            !admits(self.env.cpu(), &decoded, it.0) || !self.env.has_instruction(&decoded);
        let insn = if nested_it || is_missing {
            decode::callout(&decoded, address, it)
        } else {
            decode::decode(&decoded, address, it, self.config)
        };
        Some(Decoded {
            insn,
            decoded: Some(decoded),
        })
    }

    fn halfword(&mut self, address: u32) -> Option<u16> {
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
            let mut insns = Vec::with_capacity(chain.steps.len());
            for step in chain.steps {
                insns.push(step.insn);
                decoded.push(step.decoded);
            }
            blocks.push(Block {
                pc: chain.start,
                thumb: self.thumb,
                insns,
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
