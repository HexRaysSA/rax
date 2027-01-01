//! The order in which the code of a region is emitted.
//!
//! Each block has one [`Piece`] of code. The blocks of a [loop with two
//! copies](super::page_loops) have more: the fast copy, the guard in front of it
//! and a piece that counts the iterations of the slow copy. The fast copy comes
//! before the slow one. It can have several iterations one after another.
//!
//! ```text
//! guard -> fast copy -> guard, when the count is used up
//!     \--> slow copy -> wait -> slow copy, until the guard looks again
//! ```
//!
//! Another loop has a piece for its start if its iterations rely on [condition
//! flags](super::flag_plan) that the last one has set. The code in front of the loop leads
//! there. If only the check of the budget relies on them, the piece has just another check.
//! Otherwise it is a copy of the first block.

use super::Region;
use super::page_loops::PageLoop;

/// What a piece of code is. The number is that of the loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Role {
    /// The only code of a block, or that for all iterations of a loop but the first.
    Only,
    /// The first block of a loop in its first iteration. All condition flags are in
    /// memory.
    First,
    /// Looks at the budget for the first iteration of a loop, with all condition flags in
    /// memory.
    Check,
    /// Decides which copy of a loop runs. The code in front of the loop leads here.
    Guard(usize),
    /// A block of the fast copy. The second number is that of the
    /// [round](PageLoop::rounds).
    Fast(usize, u32),
    /// The start of an iteration of the slow copy after another one.
    Wait(usize),
    /// A block of the slow copy.
    Slow(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Piece {
    pub block: usize,
    pub role: Role,
}

/// The pieces of a region.
pub(super) struct Layout {
    pub pieces: Vec<Piece>,
    pub loops: Vec<PageLoop>,
}

impl Layout {
    pub fn new(region: &Region, loops: Vec<PageLoop>) -> Self {
        let mut pieces = Vec::with_capacity(region.blocks.len());
        for block in 0..region.blocks.len() {
            let found = loops
                .iter()
                .position(|candidate| candidate.blocks.contains(&block));
            let Some(index) = found else {
                pieces.push(Piece {
                    block,
                    role: Role::Only,
                });
                continue;
            };
            let head = loops[index].head();
            let blocks = &loops[index].blocks;
            let mut push = |block, role| pieces.push(Piece { block, role });
            if blocks.iter().all(|&member| block <= member) {
                push(head, Role::Guard(index));
                for round in 0..loops[index].rounds {
                    for &member in blocks {
                        push(member, Role::Fast(index, round));
                    }
                }
            }
            if block == head {
                push(block, Role::Wait(index));
            }
            push(block, Role::Slow(index));
        }
        Layout { pieces, loops }
    }

    /// Gives the loops that start with the blocks `starts` a piece with the given role,
    /// through which the code in front of them enters them.
    pub fn split_starts(&mut self, starts: &[(usize, Role)]) {
        for &(block, role) in starts {
            let index = self.piece(block, Role::Only);
            self.pieces.insert(index, Piece { block, role });
        }
    }

    /// The piece for `block` with the given role.
    pub fn piece(&self, block: usize, role: Role) -> usize {
        let wanted = Piece { block, role };
        let found = self.pieces.iter().position(|piece| *piece == wanted);
        found.expect("every block of a loop has all pieces")
    }

    /// The piece through which other code reaches `block`.
    pub fn entry(&self, block: usize) -> usize {
        let found = self
            .pieces
            .iter()
            .position(|piece| piece.block == block && !matches!(piece.role, Role::Fast(..)));
        found.expect("every block has a piece")
    }

    /// The piece to which a jump from `piece` to `block` leads. `None` if it leaves
    /// the fast copy.
    pub fn target(&self, piece: usize, block: usize) -> Option<usize> {
        match self.pieces[piece].role {
            Role::Fast(index, round) => {
                let found = &self.loops[index];
                let round = if block == found.head() {
                    (round + 1) % found.rounds
                } else {
                    round
                };
                let is_inside = found.blocks.contains(&block);
                is_inside.then(|| self.piece(block, Role::Fast(index, round)))
            }
            Role::Slow(index) if self.loops[index].head() == block => {
                Some(self.piece(block, Role::Wait(index)))
            }
            Role::First | Role::Only => {
                let entry = self.entry(block);
                let has_start = matches!(self.pieces[entry].role, Role::First | Role::Check);
                Some(if piece >= entry && has_start {
                    self.piece(block, Role::Only)
                } else {
                    entry
                })
            }
            _ => Some(self.entry(block)),
        }
    }

    /// The pieces that can follow each piece, where `successors` are the blocks
    /// that can follow each block.
    pub fn successors(&self, successors: &[Vec<usize>]) -> Vec<Vec<usize>> {
        let mut following = self.behind_ends(successors);
        for (piece, following) in self.pieces.iter().zip(&mut following) {
            // Where the first round goes if the budget does not last for all.
            if let Role::Fast(number, 0) = piece.role
                && self.loops[number].head() == piece.block
            {
                let later = (1..self.loops[number].rounds)
                    .map(|round| Role::Fast(number, round))
                    .chain([Role::Guard(number)]);
                following.extend(later.map(|role| self.piece(piece.block, role)));
            }
        }
        following
    }

    /// The pieces to which the code can go from the end of each piece.
    pub fn behind_ends(&self, successors: &[Vec<usize>]) -> Vec<Vec<usize>> {
        let of_piece = |(index, piece): (usize, &Piece)| match piece.role {
            Role::Guard(number) => vec![
                self.piece(piece.block, Role::Fast(number, 0)),
                self.piece(piece.block, Role::Slow(number)),
            ],
            Role::Wait(number) => vec![
                self.piece(piece.block, Role::Guard(number)),
                self.piece(piece.block, Role::Slow(number)),
            ],
            Role::Check => vec![self.piece(piece.block, Role::Only)],
            _ => successors[piece.block]
                .iter()
                .map(|&block| {
                    let target = self.target(index, block);
                    target.unwrap_or_else(|| self.entry(block))
                })
                .collect(),
        };
        self.pieces.iter().enumerate().map(of_piece).collect()
    }
}
