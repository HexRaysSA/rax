//! Pacing of the engine between the packets of its thread.
use super::*;

/// RAM whose bytes from `end` on have no translation yet.
struct Memory {
    bytes: Vec<u8>,
    end: usize,
}

impl Memory {
    fn span(&self, address: u32, len: usize) -> Result<std::ops::Range<usize>, ()> {
        let start = address as usize;
        let range = start..start + len;
        (range.end <= self.end).then_some(range).ok_or(())
    }

    fn word(&self, address: u32) -> u32 {
        let start = address as usize;
        u32::from_le_bytes(self.bytes[start..start + 4].try_into().unwrap())
    }

    /// A linear descriptor of `bytes` from 0x1000 to 0x8000.
    fn describe(&mut self, address: u32, next: u32, bytes: u32) {
        for (index, word) in [next, bytes, 0x1000, 0x8000].into_iter().enumerate() {
            let at = address as usize + 4 * index;
            self.bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
}

impl Port for Memory {
    type Error = ();

    fn read(&mut self, address: u32, bytes: &mut [u8]) -> Result<(), ()> {
        let range = self.span(address, bytes.len())?;
        bytes.copy_from_slice(&self.bytes[range]);
        Ok(())
    }

    fn writable(&mut self, address: u32, len: usize) -> Result<(), ()> {
        self.span(address, len).map(|_| ())
    }

    fn write(&mut self, address: u32, bytes: &[u8]) -> Result<(), ()> {
        let range = self.span(address, bytes.len())?;
        self.bytes[range].copy_from_slice(bytes);
        Ok(())
    }

    fn big_endian(&self) -> bool {
        false
    }
}

fn start(memory: &mut Memory, bytes: u32) -> Engine {
    memory.describe(0x100, 0, bytes);
    let engine = Engine::default();
    let (_, started) = engine.command(DmaCommand::Start, 0x100, 0);
    started.expect("started engine")
}

fn memory() -> Memory {
    let byte = |index| (index * 7 >> 3) as u8;
    let bytes: Vec<u8> = (0..0x1_0000u32).map(byte).collect();
    let end = bytes.len();
    Memory { bytes, end }
}

const DONE: u32 = 1 << 31;

#[test]
fn a_descriptor_starts_at_once_and_continues_in_steps() {
    // 17000 bytes are 67 fragments: one, then up to 64 in each step.
    for first in [0, 1, 63, 64, 1000, u64::MAX - 5] {
        let mut memory = memory();
        let mut engine = start(&mut memory, 17_000);
        assert_eq!(engine.packets_until_step(first), 0);
        engine.tick(first, &mut memory);
        assert_eq!(engine.snapshot()[3], 256);
        let mut packets = first.wrapping_add(1);
        for copied in [256 + 64 * 256, 0] {
            let wait = engine.packets_until_step(packets);
            assert!(wait < STEP_PACKETS);
            assert_eq!(packets.wrapping_add(wait) % STEP_PACKETS, 0);
            // Nothing happens in front of the other packets.
            for _ in 0..wait {
                let before = engine;
                engine.tick(packets, &mut memory);
                assert_eq!(engine, before);
                packets = packets.wrapping_add(1);
            }
            engine.tick(packets, &mut memory);
            assert_eq!(engine.snapshot()[3], copied);
            packets = packets.wrapping_add(1);
        }
        assert!(!engine.running());
        assert_eq!(engine.packets_until_step(packets), u64::MAX);
        assert_ne!(memory.word(0x104) & DONE, 0);
        assert!(memory.bytes[0x1000..][..17_000] == memory.bytes[0x8000..][..17_000]);
    }
}

#[test]
fn a_step_continues_with_the_next_descriptor() {
    let mut memory = memory();
    let mut engine = start(&mut memory, 0x400);
    memory.describe(0x100, 0x200, 0x400);
    memory.describe(0x200, 0, 0x400);
    engine.tick(1, &mut memory);
    engine.tick(STEP_PACKETS, &mut memory);
    assert!(!engine.running());
    assert_ne!(memory.word(0x104) & memory.word(0x204) & DONE, 0);
}

/// Neither the descriptor nor its first page may keep the thread busy.
#[test]
fn a_blocked_descriptor_waits_for_the_next_step() {
    for end in [0x80, 0x1000, 0x8000] {
        let mut memory = memory();
        let mut engine = start(&mut memory, 0x2000);
        memory.end = end;
        assert_eq!(engine.packets_until_step(5), 0);
        engine.tick(5, &mut memory);
        for packets in 6..6 + 3 * STEP_PACKETS {
            let rest = engine.packets_until_step(packets);
            assert_eq!(rest, packets.wrapping_neg() % STEP_PACKETS);
            engine.tick(packets, &mut memory);
            // A checkpoint keeps the pace.
            let words = engine.snapshot();
            assert_eq!(words[1..], [0x101, 0, 0, 2]);
            assert_eq!(Engine::restore(words), Some(engine));
        }
        // A reporting command still names the translation.
        let report = engine.prepare(DmaCommand::Poll, &mut memory);
        assert!(report.is_err());
        // One step copies all 32 fragments.
        memory.end = memory.bytes.len();
        engine.tick(4 * STEP_PACKETS - 1, &mut memory);
        assert!(engine.running());
        engine.tick(4 * STEP_PACKETS, &mut memory);
        assert!(!engine.running());
        assert_eq!(engine, Engine::default());
        assert_ne!(memory.word(0x104) & DONE, 0);
    }
}

#[test]
fn only_an_engine_at_the_start_of_a_descriptor_can_be_blocked() {
    let mut memory = memory();
    let mut engine = start(&mut memory, 0x2000);
    memory.end = 0x80;
    engine.tick(0, &mut memory);
    let [control, state, syndrome, cursor, blocked] = engine.snapshot();
    assert_eq!(blocked, 2);
    for words in [
        [control, 0, syndrome, cursor, blocked],
        [control, state ^ 3, syndrome, cursor, blocked],
        [control, state, syndrome, 256, blocked],
        [control, state, syndrome, cursor, 3],
        [control, state, syndrome, cursor, 1],
    ] {
        assert_eq!(Engine::restore(words), None, "{words:x?}");
    }
    // An error and a new descriptor end the wait.
    let command = |command, index| engine.command(command, index, 0).1.unwrap();
    let rejected = command(DmaCommand::Link, 0x104);
    assert_eq!(rejected.snapshot()[1..], [0x102, 1, 0, 1]);
    let paused = command(DmaCommand::Pause, 0);
    assert_eq!(paused, Engine::default());
}

#[test]
fn a_blocked_step_waits_for_the_next_one() {
    let mut memory = memory();
    let mut engine = start(&mut memory, 0x2000);
    memory.end = 0x8800;
    engine.tick(0, &mut memory);
    engine.tick(STEP_PACKETS, &mut memory);
    assert_eq!(engine.snapshot()[3], 0x800);
    memory.end = memory.bytes.len();
    let rest = engine.packets_until_step(STEP_PACKETS + 1);
    assert_eq!(rest, STEP_PACKETS - 1);
    engine.tick(2 * STEP_PACKETS, &mut memory);
    assert!(!engine.running());
}
