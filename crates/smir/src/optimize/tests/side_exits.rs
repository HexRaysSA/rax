//! State that only the side exits of a region observe.

use super::regions::{GUESTS, contract, corpus, measured_programs, stops};
use super::*;

/// Prints how many operations and flag updates of optimized regions are needed
/// only because a memory access can leave native code at its own address.
///
/// This bounds what a pass can gain that describes the state of a side exit
/// instead of keeping it in registers.
#[test]
#[ignore = "measurement; run with --ignored --nocapture"]
fn measure_state_that_only_side_exits_observe() {
    let programs = measured_programs();
    let names: Vec<&str> = programs.iter().map(String::as_str).collect();
    for guest in GUESTS {
        let mut ops = 0;
        let mut updates = 0;
        let mut removed = OptStats::new();
        for mut region in corpus(guest, &names) {
            let stops = stops(guest, &region);
            let contract = contract(guest, &stops);
            assert!(region.attrs.precise_memory_exits);
            optimize_region(&mut region, OptLevel::O2, &contract);
            ops += region.op_count();
            updates += region
                .blocks
                .iter()
                .flat_map(|block| &block.ops)
                .filter(|op| !op.kind.flags_written().is_empty())
                .count();
            region.attrs.precise_memory_exits = false;
            removed.merge(&optimize_region(&mut region, OptLevel::O2, &contract));
        }
        println!(
            "[side exits] guest={guest} ops={ops} flag updates={updates} \
             without memory exits: {removed:?}"
        );
    }
}
