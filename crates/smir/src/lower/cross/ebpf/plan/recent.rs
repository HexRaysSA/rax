//! Rows of recent regions for the accesses of loops.
//!
//! A check that looks its region up by the address waits for the address
//! before it can load the row. An access in a loop mostly finds the region of
//! the last iteration, so it compares with a row of its own, which a miss
//! replaces. All accesses at constant distances from one register value have
//! the same row. Elsewhere the lookup is the better choice: code that runs
//! once cannot profit, and large programs have more accesses than rows.

use super::share::Symbols;
use super::*;
use crate::abi::ebpf::RECENT_ROWS;

/// Longest loop, in blocks, whose accesses get rows.
const MAX_LOOP_BLOCKS: usize = 64;

/// The accesses of a block that have a check.
#[derive(Default)]
struct Checks {
    /// Index of the operation and number of the value that its address
    /// belongs to.
    accesses: Vec<(usize, usize)>,
    /// Number of values.
    values: usize,
}

/// The address and size of an operation that accesses guest memory.
fn guest_access(operation: &mut Operation) -> Option<(&mut Address, u32)> {
    match operation {
        Operation::Locate { address, bytes, .. } => Some((address, *bytes)),
        Operation::Load {
            address, access, ..
        }
        | Operation::Store {
            address, access, ..
        }
        | Operation::AtomicUpdate {
            address, access, ..
        }
        | Operation::CompareExchange {
            address, access, ..
        } => Some((address, access.bytes)),
        _ => None,
    }
}

/// Find the accesses outside of the frame window.
fn find_checks(operations: &mut [Operation], window: Option<EbpfFrameWindow>) -> Checks {
    let mut symbols = Symbols::new();
    let mut origins: Vec<Option<u32>> = Vec::new();
    let mut accesses = Vec::new();
    for (index, operation) in operations.iter_mut().enumerate() {
        if let Some((address, bytes)) = guest_access(operation)
            && address.window_offset(window, bytes).is_none()
        {
            let origin = match address.base {
                Value::Register(register) => Some(symbols.origin(register)),
                Value::Temporary(_) | Value::Constant(_) => None,
            };
            let known = origin.and_then(|_| origins.iter().position(|known| *known == origin));
            let value = known.unwrap_or_else(|| {
                origins.push(origin);
                origins.len() - 1
            });
            accesses.push((index, value));
        }
        symbols.update(operation);
    }
    Checks {
        accesses,
        values: origins.len(),
    }
}

/// First and last block of every loop, short ones first. Blocks have the
/// order of their addresses, so a loop is what a branch to an earlier block
/// encloses.
fn find_loops(blocks: &[Block]) -> Vec<(usize, usize)> {
    let mut loops = Vec::new();
    for (index, block) in blocks.iter().enumerate() {
        let targets = match block.end {
            End::Jump { target, .. } => [target, Edge::Invalid],
            End::Branch {
                taken, otherwise, ..
            } => [taken, otherwise],
            End::Call { next, .. } => [Edge::Block(next), Edge::Invalid],
            End::Return { .. } | End::Step { .. } => continue,
        };
        for target in targets {
            if let Edge::Block(first) = target
                && first <= index
                && index - first < MAX_LOOP_BLOCKS
            {
                loops.push((first, index));
            }
        }
    }
    loops.sort_unstable_by_key(|&(first, last)| (last - first, first));
    loops
}

impl Plan {
    /// Give the accesses of loops their rows. The values in one loop never
    /// compete for a row: a loop with too many of them has none, apart from
    /// the loops inside.
    pub fn keep_rows(&mut self, window: Option<EbpfFrameWindow>) {
        const _: () = assert!(RECENT_ROWS <= u32::BITS as usize);
        let mut next = 0;
        for function in &mut self.functions {
            let loops = find_loops(&function.blocks);
            if loops.is_empty() {
                continue;
            }
            let blocks = function.blocks.iter_mut();
            let checks: Vec<Checks> = blocks
                .map(|block| find_checks(&mut block.operations, window))
                .collect();
            // One bit for each row that a block uses.
            let mut rows: Vec<Option<u32>> = vec![None; checks.len()];
            for (first, last) in loops {
                let values: usize = checks[first..=last]
                    .iter()
                    .map(|checks| checks.values)
                    .sum();
                if values > RECENT_ROWS {
                    continue;
                }
                let mut used = rows[first..=last].iter().flatten().fold(0, |a, b| a | b);
                for index in first..=last {
                    if rows[index].is_some() {
                        continue;
                    }
                    let mut of_values = Vec::with_capacity(checks[index].values);
                    let mut own = 0;
                    while of_values.len() < checks[index].values {
                        let row = next % RECENT_ROWS;
                        next += 1;
                        if used >> row & 1 == 0 {
                            used |= 1 << row;
                            own |= 1 << row;
                            of_values.push(row as u8);
                        }
                    }
                    rows[index] = Some(own);
                    let operations = &mut function.blocks[index].operations;
                    for &(operation, value) in &checks[index].accesses {
                        if let Some((address, _)) = guest_access(&mut operations[operation]) {
                            address.recent = Some(of_values[value]);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SITE: u32 = 0;

    fn load(dst: u8, base: u8, offset: i64) -> Operation {
        Operation::Load {
            dst: Place::Register(dst),
            address: Address::new(Value::Register(base), offset),
            access: Access {
                bytes: 8,
                swap: false,
                signed: false,
            },
            site: SITE,
        }
    }

    fn advance(register: u8) -> Operation {
        Operation::Binary {
            op: Binary::Add,
            dst: Place::Register(register),
            a: Value::Register(register),
            b: Value::Register(9),
            width: Width::W64,
        }
    }

    fn block(operations: &[Operation], target: usize) -> Block {
        Block {
            pc: 0,
            instructions: 1,
            site: SITE,
            operations: operations.to_vec(),
            starts: Vec::new(),
            end: End::Jump {
                target: Edge::Block(target),
                site: SITE,
            },
        }
    }

    /// The rows of the accesses in each block.
    fn rows(blocks: &[Block], window: Option<EbpfFrameWindow>) -> Vec<Vec<Option<u8>>> {
        let mut plan = Plan {
            functions: vec![Function {
                pc: 0,
                entry: 0,
                blocks: blocks.to_vec(),
            }],
            sites: Vec::new(),
        };
        plan.keep_rows(window);
        let blocks = plan.functions[0].blocks.iter_mut();
        blocks
            .map(|block| {
                let accesses = block.operations.iter_mut().filter_map(guest_access);
                accesses.map(|(address, _)| address.recent).collect()
            })
            .collect()
    }

    #[test]
    fn only_loops_have_rows() {
        let access = [load(3, 1, 0)];
        let blocks = [
            block(&access, 1),
            block(&access, 2),
            block(&access, 1),
            block(&access, 4),
            block(&access, 4),
        ];
        let expected = [None, Some(1), Some(2), None, Some(0)].map(|row| vec![row]);
        assert_eq!(rows(&blocks, None), expected);
    }

    #[test]
    fn each_value_has_a_row() {
        let operations = [
            load(3, 1, 0),
            load(4, 2, 0),
            load(3, 1, 8),
            // r1 is another value now, and so is the loaded r4.
            advance(1),
            load(3, 1, 0),
            load(3, 4, 0),
            load(3, 10, -8),
            load(3, 10, -600),
        ];
        let window = Some(EbpfFrameWindow {
            bytes: 512,
            host_step: 512,
        });
        let known = [0, 1, 0, 2, 3].map(Some);
        let mut expected = known.to_vec();
        expected.extend([None, Some(4)]);
        assert_eq!(rows(&[block(&operations, 0)], window), [expected]);
        let mut expected = known.to_vec();
        expected.extend([Some(4); 2]);
        assert_eq!(rows(&[block(&operations, 0)], None), [expected]);
    }

    /// A long loop leaves the rows to the loops inside of it, and the values
    /// of the other loops do not share any.
    #[test]
    fn values_of_a_loop_do_not_compete() {
        let values = |count: u8| -> Vec<Operation> {
            (0..count)
                .flat_map(|_| [load(3, 1, 0), advance(1)])
                .collect()
        };
        let count = |values: &[Option<u8>]| {
            let mut rows: Vec<u8> = values.iter().flatten().copied().collect();
            rows.sort_unstable();
            rows.dedup();
            rows.len()
        };
        let nested = [
            block(&values(3), 1),
            block(&values(10), 1),
            block(&values(3), 3),
            block(&values(2), 3),
            // Around everything above.
            block(&[], 0),
        ];
        let found = rows(&nested, None);
        assert_eq!(found[0], [None; 3]);
        assert_eq!(count(&found[1]), 10);
        assert_eq!(found[2], [None; 3]);
        assert_eq!(count(&found[3]), 2);

        let short = [
            block(&values(3), 1),
            block(&values(10), 1),
            block(&values(3), 0),
        ];
        assert_eq!(count(&rows(&short, None).concat()), 16);
        let one_more = [short.to_vec(), vec![block(&values(1), 0)]].concat();
        let found = rows(&one_more, None);
        assert_eq!(count(&found.concat()), 16);
        assert_eq!(found[3], [None]);
    }
}
