//! Stores of the embedder to the memory of stopped vCPUs.
use super::*;

/// A store by anybody else ends a reservation, also one between two runs and
/// one that does not change the value. The engine does the same.
#[test]
fn a_store_of_the_embedder_ends_reservations() {
    const GUESTS: &[Guest] = &[Guest {
        arch: RaxArch::Arm64,
        mode: 0,
        // wfi
        end: 0xd503_207f,
        reason: RAX_STOP_HLT,
    }];
    // ldxr w3, [x1]; stxr w4, w5, [x1]
    let program = [0x885f_7c23, 0x8804_7c25];
    for setup in Setup::all(GUESTS) {
        for is_written in [false, true] {
            let vm = Vm::open(setup);
            vm.load(CODE, &program);
            let address = |id: u32| PRIVATE + 0x1000 * u64::from(id);
            for id in 0..VCPUS {
                vm.set(id, &[(PC, CODE), (0x0101, address(id)), (0x0105, 7)]);
            }
            vm.advance(1);
            if is_written {
                for id in 0..VCPUS {
                    vm.write(address(id), &[0]);
                }
            }
            vm.finish();
            for id in 0..VCPUS {
                assert_eq!(vm.register(id, 0x0104), u64::from(is_written), "{setup:?}");
                assert_eq!(vm.word(address(id)), if is_written { 0 } else { 7 });
            }
        }
    }
}
