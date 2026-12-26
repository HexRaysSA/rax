//! Frequent operations and dependent pairs of operations in optimized regions
//! of real programs.
//!
//! The counts show which sequences of guest instructions reach the lowerers
//! often enough for a rule of the local passes.

use std::collections::HashMap;

use super::regions::{GUESTS, contract, corpus, stops};
use super::*;
use crate::ir::FunctionAttrs;
use crate::optimize::liveness::op_exit_observes_state;

const PROGRAMS: [&str; 5] = ["events", "aio", "admin", "epoll", "exec"];

/// `kind` without field names, register numbers and constants, so that equal
/// shapes have equal text.
pub(super) fn shape(kind: &OpKind) -> String {
    let text = format!("{kind:?}");
    let mut result = String::new();
    let mut rest = text.as_str();
    while !rest.is_empty() {
        let replacement = [("Arch(", "R"), ("Virtual(", "V"), ("Imm(", "#")]
            .into_iter()
            .find(|(prefix, _)| rest.starts_with(prefix));
        if let Some((_, short)) = replacement {
            let mut depth = 0;
            let end = rest.find(|character| {
                depth += match character {
                    '(' => 1,
                    ')' => -1,
                    _ => 0,
                };
                character == ')' && depth == 0
            });
            result.push_str(short);
            rest = &rest[end.map_or(rest.len(), |end| end + 1)..];
            continue;
        }
        let word = rest
            .find(|character: char| !character.is_ascii_alphanumeric() && character != '_')
            .unwrap_or(rest.len());
        if word == 0 {
            let character = rest.chars().next().expect("the text is not empty");
            result.push(character);
            rest = &rest[character.len_utf8()..];
        } else if rest[word..].starts_with(": ") {
            rest = &rest[word + 2..];
        } else {
            result.push_str(&rest[..word]);
            rest = &rest[word..];
        }
    }
    result
}

fn print_most_frequent(title: &str, counts: HashMap<String, usize>, limit: usize) {
    let total: usize = counts.values().sum();
    let mut counts: Vec<_> = counts.into_iter().collect();
    counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    println!("{title} total={total}");
    for (name, count) in counts.into_iter().take(limit) {
        println!("  {count:7} {name}");
    }
}

/// Position of the only operation that reads the result of the one at `index`,
/// when the result ends in `block` and no exit observes it. One operation can
/// then replace the pair.
fn only_reader(block: &SmirBlock, index: usize, attrs: &FunctionAttrs) -> Option<usize> {
    let dests = block.ops[index].kind.dests();
    let &[register] = dests.as_slice() else {
        return None;
    };
    let is_virtual = matches!(register, VReg::Virtual(_));
    let mut reader = None;
    for (position, op) in block.ops.iter().enumerate().skip(index + 1) {
        if op.kind.source_vregs().contains(&register) {
            if reader.is_some() {
                return None;
            }
            reader = Some(position);
        }
        if !is_virtual && op_exit_observes_state(&op.kind, attrs) {
            return None;
        }
        if op.kind.dests().contains(&register) && op_fully_defines(&op.kind) {
            return reader;
        }
    }
    let is_live = !is_virtual || terminator_reg_uses(&block.terminator).contains(&register);
    reader.filter(|_| !is_live)
}

/// Prints the shapes of the operations, of the pairs in which the second
/// operation reads the result of the first one, and of the pairs that one
/// operation could replace. `RAX_OPT_GUEST` selects one guest and
/// `RAX_OPT_LIMIT` the number of lines.
#[test]
#[ignore = "measurement; run with --ignored --nocapture"]
fn measure_pairs_in_real_regions() {
    let selected = std::env::var("RAX_OPT_GUEST").ok();
    let limit = std::env::var("RAX_OPT_LIMIT")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(40);
    for guest in GUESTS {
        if selected.as_deref().is_some_and(|name| name != guest) {
            continue;
        }
        let mut kinds: HashMap<String, usize> = HashMap::new();
        let mut pairs: HashMap<String, usize> = HashMap::new();
        let mut replaceable: HashMap<String, usize> = HashMap::new();
        for mut region in corpus(guest, &PROGRAMS) {
            let stops = stops(guest, &region);
            optimize_region(&mut region, OptLevel::O2, &contract(guest, &stops));
            for block in &region.blocks {
                let mut definitions: HashMap<VReg, String> = HashMap::new();
                for (index, op) in block.ops.iter().enumerate() {
                    let name = shape(&op.kind);
                    if let Some(reader) = only_reader(block, index, &region.attrs) {
                        let reader = shape(&block.ops[reader].kind);
                        *replaceable
                            .entry(format!("{name} => {reader}"))
                            .or_default() += 1;
                    }
                    *kinds.entry(name.clone()).or_default() += 1;
                    for source in op.kind.source_vregs() {
                        if let Some(definition) = definitions.get(&source) {
                            *pairs.entry(format!("{definition} => {name}")).or_default() += 1;
                        }
                    }
                    for dest in op.kind.dests() {
                        definitions.insert(dest, name.clone());
                    }
                }
            }
        }
        print_most_frequent(&format!("[operations] guest={guest}"), kinds, limit);
        print_most_frequent(&format!("[pairs] guest={guest}"), pairs, limit);
        print_most_frequent(
            &format!("[replaceable pairs] guest={guest}"),
            replaceable,
            limit,
        );
    }
}
