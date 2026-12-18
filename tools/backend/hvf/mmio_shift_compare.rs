//! Execute the production planner and scalar bus transform against native data.
//! Link the engine built from the revision under test so the planner and
//! bus share the same memory operation types.
use rax::{devices, isa, smir};

#[path = "mmio_rmw_compare.rs"]
mod reference;

fn main() {
    let arguments: Vec<_> = std::env::args().collect();
    assert_eq!(arguments.len(), 3);
    let cases = std::fs::read(&arguments[1]).unwrap();
    let records = std::fs::read(&arguments[2]).unwrap();
    let (count, mismatches) = reference::compare(&cases, &records);
    println!(
        "{{\"cases\":{count},\"plans\":{},\"mismatches\":{mismatches}}}",
        count * 2
    );
    assert_eq!(mismatches, 0);
}
