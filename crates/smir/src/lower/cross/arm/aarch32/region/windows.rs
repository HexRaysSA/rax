//! Accesses of a block that share one translation.
//!
//! Code that saves registers, uses a stack frame or walks a structure
//! accesses many addresses at constant distances from one register. A window
//! is the range of memory that such accesses cover. The code translates it
//! once, when it lies in one page, and the accesses in it use the host
//! address without a check of their own.
//!
//! Translations change only while the runtime runs, so a window lasts until
//! the next instruction that calls the runtime. The instructions from the
//! opening of a window to its last use are a [`Segment`]. The segment has two
//! copies. The first one never calls the runtime: where it would have to,
//! because a window or another access is not covered by the translations, it
//! goes on at the same instruction of the second copy, in which every access
//! has its own check and service call.

use super::Block;
use super::op::{Address, AluKind, Dest, Index, Insn, Offset, Op, Operand2, Value};

/// Bytes a window can cover. A longer one would often cross a page.
const WINDOW_LIMIT: i32 = 1024;

/// A range of memory whose translation is made once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Window {
    /// The host location that holds the address, below the count the host
    /// emitter gives.
    pub(super) slot: usize,
    /// Position of the instruction before which the window is opened. That
    /// instruction is not conditional.
    pub(super) opened: usize,
    /// Position of the last access.
    last: usize,
    /// The start of the window is this value, as the instruction at `opened`
    /// finds it, plus `offset`.
    pub(super) base: Value,
    pub(super) offset: u32,
    /// Size in bytes.
    pub(super) size: u32,
    /// Some access is a store.
    pub(super) write: bool,
    /// The accesses have the permissions of User mode although the current
    /// mode is another one.
    pub(super) as_user: bool,
    /// Address bits of the start that must be zero.
    pub(super) align_mask: u8,
}

/// The place of an access in a window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WindowUse {
    pub(super) slot: usize,
    /// Bytes from the start of the window to the first byte transferred.
    pub(super) offset: u32,
}

/// Consecutive instructions between which some window is always open.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Segment {
    /// Position of the first instruction, which opens a window.
    pub(super) first: usize,
    pub(super) windows: Vec<Window>,
    /// The use of a window by each instruction of the segment.
    pub(super) uses: Vec<Option<WindowUse>>,
}

impl Segment {
    /// Position of the last instruction.
    pub(super) fn last(&self) -> usize {
        self.first + self.uses.len() - 1
    }

    /// The use of a window by the instruction at `position` of the block.
    pub(super) fn window_at(&self, position: usize) -> Option<WindowUse> {
        self.uses[position - self.first]
    }

    /// The positions of the accesses in one of its windows.
    pub(super) fn accesses(&self, window: &Window) -> impl Iterator<Item = usize> {
        let slot = window.slot;
        let is_access = move |&position: &usize| {
            let used = self.window_at(position);
            used.is_some_and(|used| used.slot == slot)
        };
        (window.opened..=window.last).filter(is_access)
    }
}

/// The value of a register as an unknown value plus a constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Origin {
    /// Identifies the unknown value. Equal numbers stand for equal values.
    root: u32,
    offset: u32,
}

impl Origin {
    /// The root whose value is zero.
    const ZERO: u32 = 0;

    fn plus(self, offset: u32) -> Self {
        Origin {
            offset: self.offset.wrapping_add(offset),
            ..self
        }
    }
}

/// The origins of R0-R14 at one point of a block.
struct Origins {
    registers: [Origin; 15],
    roots: u32,
}

impl Origins {
    fn new() -> Self {
        let register = |index| Origin {
            root: index as u32 + 1,
            offset: 0,
        };
        Origins {
            registers: std::array::from_fn(register),
            roots: 16,
        }
    }

    fn of(&self, value: Value) -> Origin {
        match value {
            Value::Reg(register) => self.registers[usize::from(register)],
            Value::Const(offset) => Origin {
                root: Origin::ZERO,
                offset,
            },
        }
    }

    /// Follows the instruction. A register that it might not write, or whose
    /// new value is not a known one plus a constant, gets a new root.
    fn advance(&mut self, insn: &Insn) {
        let known = match insn.condition {
            None => self.result(&insn.op),
            Some(_) => None,
        };
        let written = insn.op.registers_written();
        for register in 0..15 {
            if written >> register & 1 == 0 {
                continue;
            }
            self.registers[usize::from(register)] = match known {
                Some((result, origin)) if result == register => origin,
                _ => {
                    self.roots += 1;
                    Origin {
                        root: self.roots,
                        offset: 0,
                    }
                }
            };
        }
    }

    /// The register whose value after the operation is known, with its
    /// origin.
    fn result(&self, op: &Op) -> Option<(u8, Origin)> {
        match *op {
            Op::Alu {
                kind,
                dest: Dest::Reg(rd),
                rn,
                operand2,
                ..
            } => {
                let origin = match (kind, operand2) {
                    (AluKind::Mov, Operand2::Const { value, .. }) => self.of(Value::Const(value)),
                    (AluKind::Mov, Operand2::Reg(rm)) => self.of(Value::Reg(rm)),
                    (AluKind::Add, Operand2::Const { value, .. }) => self.of(rn).plus(value),
                    (AluKind::Sub, Operand2::Const { value, .. }) => {
                        self.of(rn).plus(value.wrapping_neg())
                    }
                    _ => return None,
                };
                Some((rd, origin))
            }
            Op::MoveTop { rd, value } => {
                let Origin { root, offset } = self.of(Value::Reg(rd));
                let offset = offset & 0xffff | u32::from(value) << 16;
                (root == Origin::ZERO).then_some((rd, Origin { root, offset }))
            }
            Op::Load {
                dest: Dest::Reg(rt),
                ref address,
                ..
            } => self.written_back(address, &[rt]),
            Op::LoadDual {
                rt,
                rt2,
                ref address,
            } => self.written_back(address, &[rt, rt2]),
            Op::Store { ref address, .. } | Op::StoreDual { ref address, .. } => {
                self.written_back(address, &[])
            }
            Op::LoadMultiple { transfer, .. } | Op::StoreMultiple { transfer, .. } => {
                let offset = transfer.writeback? as u32;
                Some((transfer.rn, self.of(Value::Reg(transfer.rn)).plus(offset)))
            }
            Op::Simd(op) => self.written_back(op.address()?, &[]),
            _ => None,
        }
    }

    /// The base register that an access writes back, unless it is also one of
    /// the `loaded` registers.
    fn written_back(&self, address: &Address, loaded: &[u8]) -> Option<(u8, Origin)> {
        let base = address.written_base()?;
        match address.offset {
            Offset::Const(offset) if !loaded.contains(&base) => {
                Some((base, self.of(address.base).plus(offset)))
            }
            _ => None,
        }
    }
}

/// The bytes that an instruction accesses at a constant distance from a
/// value.
struct Span {
    base: Value,
    offset: u32,
    size: u32,
    write: bool,
    /// [`Address::as_user`].
    as_user: bool,
    align_mask: u8,
}

fn span(op: &Op) -> Option<Span> {
    let (address, size, write) = match op {
        Op::Load { address, kind, .. } => (address, u32::from(kind.size()), false),
        Op::Store { address, size, .. } => (address, u32::from(*size), true),
        // The writeback wins over the loaded value. It needs the old base,
        // which is only kept as the transfer address.
        Op::LoadDual { rt, rt2, address }
            if [Some(*rt), Some(*rt2)].contains(&address.written_base()) =>
        {
            return None;
        }
        Op::LoadDual { address, .. } => (address, 8, false),
        Op::StoreDual { address, .. } => (address, 8, true),
        Op::LoadMultiple { transfer, .. } | Op::StoreMultiple { transfer, .. } => {
            return Some(Span {
                base: Value::Reg(transfer.rn),
                offset: transfer.first as u32,
                size: transfer.size(),
                write: matches!(op, Op::StoreMultiple { .. }),
                as_user: false,
                align_mask: 3,
            });
        }
        Op::Simd(op) => {
            let (size, write) = op.access()?;
            (op.address()?, size, write)
        }
        _ => return None,
    };
    let Offset::Const(offset) = address.offset else {
        return None;
    };
    Some(Span {
        base: address.base,
        offset: if address.index == Index::Post {
            0
        } else {
            offset
        },
        size,
        write,
        as_user: address.as_user,
        align_mask: address.align_mask,
    })
}

/// An access of a [`Candidate`].
struct Member {
    position: usize,
    /// Distance from the address of the candidate's first access.
    distance: i32,
    align_mask: u8,
}

/// Accesses that could share a window.
struct Candidate {
    /// The address of the first access.
    start: Origin,
    base: Value,
    base_offset: u32,
    /// The range covered so far, relative to `start`.
    low: i32,
    high: i32,
    write: bool,
    /// Whether each access has the permissions of User mode although the
    /// current mode is another one.
    as_user: bool,
    members: Vec<Member>,
}

impl Candidate {
    /// Adds an access at `address` if the window stays short enough.
    fn accept(&mut self, address: Origin, span: &Span, position: usize) -> bool {
        if address.root != self.start.root || span.as_user != self.as_user {
            return false;
        }
        let distance = address.offset.wrapping_sub(self.start.offset) as i32;
        if distance.unsigned_abs() > WINDOW_LIMIT as u32 {
            return false;
        }
        let low = self.low.min(distance);
        let high = self.high.max(distance + span.size as i32);
        if high - low > WINDOW_LIMIT {
            return false;
        }
        (self.low, self.high) = (low, high);
        self.write |= span.write;
        self.members.push(Member {
            position,
            distance,
            align_mask: span.align_mask,
        });
        true
    }

    fn opened(&self) -> usize {
        self.members[0].position
    }

    fn last(&self) -> usize {
        self.members[self.members.len() - 1].position
    }

    /// Extends the range so that its start is aligned if the accesses are
    /// that must be. Returns the mask for the start, or `None` if the
    /// accesses cannot all be aligned.
    fn align(&mut self) -> Option<u8> {
        let mask = self.members.iter().map(|member| member.align_mask).max()?;
        let Some(anchor) = self.members.iter().find(|member| member.align_mask != 0) else {
            return Some(0);
        };
        let anchor = anchor.distance;
        let is_aligned =
            |member: &Member| (member.distance - anchor) & i32::from(member.align_mask) == 0;
        if !self.members.iter().all(is_aligned) {
            return None;
        }
        self.low -= (self.low - anchor) & i32::from(mask);
        Some(mask)
    }
}

/// The segments of a block, for a host that can keep `slots` windows open.
/// `keeps_windows` tells whether an operation runs without a service call as
/// long as it does not need one for the state of its operands. The accesses at
/// the positions for which `is_pinned` holds need no window.
pub(super) fn plan(
    block: &Block,
    slots: usize,
    keeps_windows: impl Fn(&Op) -> bool,
    is_pinned: impl Fn(usize) -> bool,
) -> Vec<Segment> {
    let mut candidates = candidates(block, keeps_windows, is_pinned);
    // The windows with the most accesses get the slots.
    candidates.sort_by_key(|candidate| std::cmp::Reverse(candidate.members.len()));
    let mut windows: Vec<Window> = Vec::new();
    let mut uses = vec![None; block.insns.len()];
    for mut candidate in candidates {
        let (opened, last) = (candidate.opened(), candidate.last());
        let is_free = |slot: &usize| {
            windows
                .iter()
                .all(|other| other.slot != *slot || last < other.opened || other.last < opened)
        };
        let Some(slot) = (0..slots).find(is_free) else {
            continue;
        };
        let Some(align_mask) = candidate.align() else {
            continue;
        };
        for member in &candidate.members {
            uses[member.position] = Some(WindowUse {
                slot,
                offset: (member.distance - candidate.low) as u32,
            });
        }
        windows.push(Window {
            slot,
            opened,
            last,
            base: candidate.base,
            offset: candidate.base_offset.wrapping_add(candidate.low as u32),
            size: (candidate.high - candidate.low) as u32,
            write: candidate.write,
            as_user: candidate.as_user,
            align_mask,
        });
    }
    windows.sort_by_key(|window| window.opened);
    segments(windows, &uses)
}

/// The groups of at least two accesses that no other instruction separates
/// by a service call.
fn candidates(
    block: &Block,
    keeps_windows: impl Fn(&Op) -> bool,
    is_pinned: impl Fn(usize) -> bool,
) -> Vec<Candidate> {
    let mut candidates: Vec<Candidate> = Vec::new();
    let mut origins = Origins::new();
    // Those before this one cannot get more accesses.
    let mut first_open = 0;
    for (position, insn) in block.insns.iter().enumerate() {
        if !keeps_windows(&insn.op) {
            first_open = candidates.len();
        } else if let Some(span) = span(&insn.op).filter(|_| !is_pinned(position)) {
            let address = origins.of(span.base).plus(span.offset);
            let is_accepted = candidates[first_open..]
                .iter_mut()
                .any(|candidate| candidate.accept(address, &span, position));
            // A window must be open for the accesses after a conditional one
            // even if that one did not run.
            if !is_accepted && insn.condition.is_none() {
                candidates.push(Candidate {
                    start: address,
                    base: span.base,
                    base_offset: span.offset,
                    low: 0,
                    high: span.size as i32,
                    write: span.write,
                    as_user: span.as_user,
                    members: vec![Member {
                        position,
                        distance: 0,
                        align_mask: span.align_mask,
                    }],
                });
            }
        }
        origins.advance(insn);
    }
    candidates.retain(|candidate| candidate.members.len() > 1);
    candidates
}

/// Joins windows that are open at the same time. `windows` are in the order
/// in which they open.
fn segments(windows: Vec<Window>, uses: &[Option<WindowUse>]) -> Vec<Segment> {
    let mut segments: Vec<Segment> = Vec::new();
    for window in windows {
        let overlapping = segments
            .last_mut()
            .filter(|segment| window.opened <= segment.last());
        if let Some(segment) = overlapping {
            let last = segment.last().max(window.last);
            segment.uses = uses[segment.first..=last].to_vec();
            segment.windows.push(window);
        } else {
            segments.push(Segment {
                first: window.opened,
                uses: uses[window.opened..=window.last].to_vec(),
                windows: vec![window],
            });
        }
    }
    segments
}

#[cfg(test)]
mod tests {
    use super::super::RegionConfig;
    use super::super::tests::{a32_block, config};
    use super::*;
    use rax_model_arm::aarch32::profile::Aarch32CoreProfile;

    fn plan_under(config: &RegionConfig, words: &[u32], slots: usize) -> Vec<Segment> {
        plan_beside(config, words, slots, &[])
    }

    /// Plans the windows of a block some of whose accesses need none.
    fn plan_beside(
        config: &RegionConfig,
        words: &[u32],
        slots: usize,
        pinned: &[usize],
    ) -> Vec<Segment> {
        plan(
            &a32_block(config, 0x8000, words),
            slots,
            |op| !matches!(op, Op::Callout(_)),
            |position| pinned.contains(&position),
        )
    }

    fn plan_of(words: &[u32], slots: usize) -> Vec<Segment> {
        plan_under(
            &config(Aarch32CoreProfile::cortex_a32_v8a32()),
            words,
            slots,
        )
    }

    fn offsets(segment: &Segment) -> Vec<Option<u32>> {
        let uses = segment.uses.iter();
        uses.map(|window| window.map(|window| window.offset))
            .collect()
    }

    #[test]
    fn a_frame_is_one_window() {
        let segments = plan_of(
            &[
                0xe92d_4010, // push {r4, lr}
                0xe24d_d010, // sub sp, sp, #16
                0xe58d_0004, // str r0, [sp, #4]
                0xe1a0_400d, // mov r4, sp
                0xe594_1010, // ldr r1, [r4, #16]
                0xe28d_d010, // add sp, sp, #16
                0xe8bd_8010, // pop {r4, pc}
            ],
            3,
        );
        let [segment] = &segments[..] else {
            panic!("{segments:?}");
        };
        assert_eq!((segment.first, segment.last()), (0, 6));
        assert_eq!(
            segment.windows,
            [Window {
                slot: 0,
                opened: 0,
                last: 6,
                base: Value::Reg(13),
                offset: 0u32.wrapping_sub(20),
                size: 20,
                write: true,
                as_user: false,
                align_mask: 3,
            }]
        );
        // The slots of r4 and lr end the window.
        assert_eq!(
            offsets(segment),
            [Some(12), None, Some(0), None, Some(12), None, Some(12)]
        );
    }

    #[test]
    fn written_back_bases_keep_their_origin() {
        // ldr r1, [r0], #4; ldr r2, [r0, #4]!; ldr r3, [r0], #4; ldr r0, [r0]
        let segments = plan_of(&[0xe490_1004, 0xe5b0_2004, 0xe490_3004, 0xe590_0000], 3);
        assert_eq!(segments.len(), 1);
        assert_eq!(offsets(&segments[0]), [Some(0), Some(8), Some(8), Some(12)]);
        // The loaded value has nothing to do with the old one:
        // ldr r0, [r0]; ldr r0, [r0]
        assert_eq!(plan_of(&[0xe590_0000, 0xe590_0000], 3), []);
    }

    /// A translation holds for the permissions of one mode.
    #[test]
    fn accesses_as_user_mode_have_their_own_window() {
        // ldrt r1, [r0], #4; ldr r2, [r0]; ldrt r3, [r0], #4; str r1, [r0, #-8];
        // strt r2, [r0], #4
        let words = [
            0xe4b0_1004,
            0xe590_2000,
            0xe4b0_3004,
            0xe500_1008,
            0xe4a0_2004,
        ];
        let mut config = config(Aarch32CoreProfile::cortex_a32_v8a32());
        for is_privileged in [false, true] {
            config.privileged = is_privileged;
            let segments = plan_under(&config, &words, 3);
            assert_eq!(segments.len(), 1);
            let ranges: Vec<_> = segments[0]
                .windows
                .iter()
                .map(|window| (window.as_user, window.offset as i32, window.size))
                .collect();
            let expected: &[_] = if is_privileged {
                &[(true, 0, 12), (false, -4, 8)]
            } else {
                &[(false, 0, 12)]
            };
            assert_eq!(ranges, expected);
            assert!(segments[0].windows.iter().all(|window| window.write));
        }
    }

    #[test]
    fn literals_are_absolute() {
        // ldr r0, [pc, #8]; ldr r1, [pc]; movw r2, #0x8010; ldr r3, [r2]
        let segments = plan_of(&[0xe59f_0008, 0xe59f_1000, 0xe308_2010, 0xe592_3000], 3);
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].windows[0].base, Value::Const(0x8008));
        assert_eq!(segments[0].windows[0].offset, 4);
        assert_eq!(offsets(&segments[0]), [Some(4), Some(0), None, Some(4)]);
    }

    #[test]
    fn a_window_ends_at_a_callout() {
        // ldr r1, [r0]; mcr p15, 0, r0, c1, c0, 0; ldr r2, [r0, #4]
        assert_eq!(plan_of(&[0xe590_1000, 0xee01_0f10, 0xe590_2004], 3), []);
    }

    /// The accesses of a stream have a translation of their own.
    #[test]
    fn pinned_accesses_have_no_window() {
        // ldr r1, [r0]; ldr r2, [r0, #4]; ldr r3, [r0, #8]; ldr r4, [r0, #12]
        let words = [0xe590_1000, 0xe590_2004, 0xe590_3008, 0xe590_400c];
        let config = config(Aarch32CoreProfile::cortex_a32_v8a32());
        let segments = plan_beside(&config, &words, 3, &[0, 2]);
        assert_eq!(segments.len(), 1);
        let window = &segments[0].windows[0];
        assert_eq!((window.opened, window.offset, window.size), (1, 4, 12));
        assert_eq!(offsets(&segments[0]), [Some(0), None, Some(8)]);
        assert_eq!(plan_beside(&config, &words, 3, &[0, 1, 3]), []);
    }

    #[test]
    fn a_conditional_access_opens_no_window() {
        // ldrne r1, [r0]; ldr r2, [r0, #4]
        assert_eq!(plan_of(&[0x1590_1000, 0xe590_2004], 3), []);
        // ldr r1, [r0]; ldrne r2, [r0, #4]; addne r0, r0, #4; ldr r3, [r0]
        let segments = plan_of(&[0xe590_1000, 0x1590_2004, 0x1280_0004, 0xe590_3000], 3);
        assert_eq!(segments.len(), 1);
        assert_eq!(offsets(&segments[0]), [Some(0), Some(4)]);
    }

    #[test]
    fn distant_accesses_have_their_own_windows() {
        let words = [
            0xe590_1000, // ldr r1, [r0]
            0xe590_1800, // ldr r1, [r0, #2048]
            0xe590_1004, // ldr r1, [r0, #4]
            0xe590_1804, // ldr r1, [r0, #2052]
            0xe590_1008, // ldr r1, [r0, #8]
        ];
        let segments = plan_of(&words, 2);
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].windows.len(), 2);
        // One slot goes to the window with the most accesses.
        let segments = plan_of(&words, 1);
        assert_eq!(segments[0].windows.len(), 1);
        assert_eq!(
            offsets(&segments[0]),
            [Some(0), None, Some(4), None, Some(8)]
        );
    }

    /// An access that needs no alignment does not make the aligned ones go
    /// to the runtime.
    #[test]
    fn the_start_is_aligned_like_the_accesses() {
        let mut strict = config(Aarch32CoreProfile::cortex_a32_v8a32());
        strict.strict_alignment = true;
        // ldrb r1, [r0, #3]; ldr r2, [r0, #4]; ldrh r3, [r0, #10]
        let segments = plan_under(&strict, &[0xe5d0_1003, 0xe590_2004, 0xe1d0_30ba], 3);
        let window = &segments[0].windows[0];
        assert_eq!((window.offset, window.size), (0, 12));
        assert_eq!(window.align_mask, 3);
        assert_eq!(offsets(&segments[0]), [Some(3), Some(4), Some(10)]);
        // ldr r2, [r0, #4]; ldr r3, [r0, #6]
        assert_eq!(plan_under(&strict, &[0xe590_2004, 0xe590_3006], 3), []);
    }
}
