//! What the boards tell somebody who observes the memory.

use super::*;
use rax_memory::log::{Contents, Part};
use rax_memory::reservations::MemoryDomain;

const CM_CTRL: u32 = 0x1000_000c;

fn board(kind: Arm32BoardKind) -> Arm926BoardVcpu {
    let ranges = [(GuestAddress(0), 0x5_0000)];
    let memory = Arc::new(GuestMemoryMmap::from_ranges(&ranges).unwrap());
    Arm926BoardVcpu::new(0, kind, memory, false)
}

fn place(cpu: &Arm926BoardVcpu, address: u64) -> Option<(u64, bool)> {
    let frame = cpu.find_frame(address)?;
    assert_eq!(frame.reach, Reach::Root);
    Some((frame.number, frame.is_device))
}

#[test]
fn the_boot_rom_covers_memory_until_it_moves() {
    let mut cpu = board(Arm32BoardKind::IntegratorCp);
    cpu.load_integrator_boot_rom(&[0x5a; 0x100], true);
    let domain = MemoryDomain::for_memory(&cpu.bridge.mem);
    domain.device_journal().set(true);
    cpu.bridge.log.set(true);
    // The lowest addresses, the end of the ROM, the ROM, and the memory itself.
    let places = [0x40, 0x4_0000, 0x2400_0040, 0x8000_0040];
    let [low, behind, rom, memory] = places;
    let find = |cpu: &Arm926BoardVcpu| places.map(|address| place(cpu, address));
    let device = |number| Some((number, true));
    let ram = |number| Some((number, false));
    let covered = [device(0), ram(0x40), device(0x2_4000), ram(0)];
    assert_eq!(find(&cpu), covered);
    assert_eq!(place(&cpu, 0x1000_0000), device(0x1_0000));

    // Loads find the ROM, but the memory changes.
    cpu.bridge.write_word(low as u32, 0x1122_3344).unwrap();
    assert_eq!(cpu.bridge.read_word(low as u32).unwrap(), 0x5a5a_5a5a);
    assert_eq!(domain.device_journal().take(), [(0x40, 4)]);
    cpu.bridge.write_word(memory as u32, 0x5566_7788).unwrap();
    cpu.bridge.write_word(behind as u32, 1).unwrap();
    cpu.bridge.write_word(rom as u32, 2).unwrap();
    assert_eq!(domain.device_journal().take(), []);

    assert_eq!(cpu.bridge.log.flushes(), []);
    cpu.bridge.write_word(CM_CTRL, CM_CTRL_REMAP).unwrap();
    assert_eq!(cpu.bridge.log.flushes(), [Flush::All]);
    cpu.bridge.write_word(CM_CTRL, CM_CTRL_REMAP).unwrap();
    assert_eq!(cpu.bridge.log.flushes().len(), 1);
    assert_eq!(find(&cpu), [ram(0), covered[1], covered[2], covered[3]]);
    assert_eq!(cpu.bridge.read_word(low as u32).unwrap(), 0x5566_7788);
    domain.device_journal().set(false);
}

#[test]
fn a_step_tells_the_accesses_of_its_instruction() {
    let mut cpu = board(Arm32BoardKind::VersatilePb);
    let program = [0xe891_000cu32, 0xe5c1_3100]; // ldm r1, {r2, r3}; strb r3, [r1, #0x100]
    for (address, word) in (0..).step_by(4).zip(program) {
        cpu.bridge.write_word(address, word).unwrap();
    }
    cpu.cpu.regs[15] = 0;
    cpu.cpu.regs[1] = 0x2000;
    cpu.bridge.write_word(0x2004, 0x99aa_bbcc).unwrap();
    cpu.access_log().unwrap().set(true);
    let word = |is_write, address, size, value| (is_write, address, Contents::Word { size, value });
    let expected = [
        vec![
            word(false, 0x2000, 4, 0),
            word(false, 0x2004, 4, 0x99aa_bbcc),
        ],
        vec![word(true, 0x2100, 1, 0xcc)],
    ];
    for expected in expected {
        let log = cpu.access_log().unwrap();
        log.clear();
        assert!(cpu.step_insn().unwrap().is_none());
        let log = cpu.access_log().unwrap();
        let found = log.accesses(Part::Instruction);
        let found: Vec<_> = found
            .map(|access| (access.is_write, access.address, access.contents))
            .collect();
        assert_eq!(found, expected);
    }
}
