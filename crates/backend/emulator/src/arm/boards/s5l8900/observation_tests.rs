//! What the board tells somebody who observes the memory.

use super::*;
use rax_core::attempt::Reach;

fn board() -> S5L8900Vcpu {
    let ranges = [(GuestAddress(u64::from(IBOOT_BASE)), 0x4000)];
    let memory = Arc::new(GuestMemoryMmap::from_ranges(&ranges).unwrap());
    S5L8900Vcpu::new(0, memory)
}

#[test]
fn the_journal_has_the_transfers_of_the_devices() {
    let mut cpu = board();
    let domain = MemoryDomain::for_memory(&cpu.bridge.mem);
    domain.device_journal().set(true);
    let (source, target) = (IBOOT_BASE + 0x1000, IBOOT_BASE + 0x2000);
    cpu.bridge.write_word(source + 4, 0x1122_3344).unwrap();
    assert_eq!(domain.device_journal().take(), []);
    // The first channel of the controller copies four words, and both addresses
    // rise.
    let registers = [
        (0x00, source),
        (0x04, target),
        (0x0c, 1 << 27 | 1 << 26 | 2 << 21 | 2 << 18 | 4),
        (0x10, 1),
    ];
    for (offset, value) in registers {
        let register = DMAC0_BASE + 0x100 + offset;
        cpu.bridge.write_word(register, value).unwrap();
    }
    assert_eq!(cpu.bridge.read_word(target + 4).unwrap(), 0x1122_3344);
    let expected = [(u64::from(target), 16)];
    assert_eq!(domain.device_journal().take(), expected);
    // A service of the platform.
    cpu.phys_w(source, &[1; 8]);
    let expected = [(u64::from(source), 8)];
    assert_eq!(domain.device_journal().take(), expected);
    domain.device_journal().set(false);
}

#[test]
fn devices_and_the_flash_are_no_memory() {
    let cpu = board();
    let places = [
        (IBOOT_BASE, false),
        (DMAC0_BASE, true),
        // This window of a device behaves as memory.
        (MPVD_BASE, false),
        (NOR_BASE, true),
        (NOR_BASE + NOR_SIZE, false),
    ];
    for (address, is_device) in places {
        let frame = cpu.find_frame(u64::from(address)).unwrap();
        let expected = (u64::from(address >> 12), Reach::Root, is_device);
        let found = (frame.number, frame.reach, frame.is_device);
        assert_eq!(found, expected, "{address:#x}");
    }
}
