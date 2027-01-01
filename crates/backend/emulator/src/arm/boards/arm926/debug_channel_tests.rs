//! Words of the debug channel in native regions. The platform is a debugger
//! that has to see each word at the instruction after its transfer, because
//! it can answer with a word or an interrupt.

use std::sync::{Arc, Mutex};

use rax_core::timing::ClockMode;
use rax_devices::bus::{MmioBus, MmioDevice, MmioRange};
use rax_isa_arm::aarch32::system::dcc::Dcc;

use super::super::native::NativeBoard;
use super::super::native_pair::Pair;
use super::platform::{Arm926Platform, DmaMemory, Lines};
use super::*;

const RAM_SIZE: usize = 0x10000;
const DEVICE: u32 = 0x1000_0000;
/// Time after which the debugger sends a word without having received one.
const SILENCE: u64 = 777;

/// A program that polls the channel and transfers words in both directions,
/// with and without a look at the status before.
const PROGRAM: [u32; 30] = [
    0xea00_0008, // b main
    0xeaff_fffe, // b .
    0xeaff_fffe, // b .
    0xeaff_fffe, // b .
    0xeaff_fffe, // b .
    0xeaff_fffe, // b .
    // irq:
    0xe28b_b001, // add r11, r11, #1
    0xe08c_c1ee, // add r12, r12, lr, ror #3
    0xe581_b000, // str r11, [r1]
    0xe25e_f004, // subs pc, lr, #4
    // main:
    0xe321_f053, // msr cpsr_c, #0x53
    // loop:
    0xee10_0e10, // mrc p14, 0, r0, c0, c0, 0
    0xe086_6000, // add r6, r6, r0
    0xe310_0001, // tst r0, #1
    0x0a00_0002, // beq empty
    0xee11_3e10, // mrc p14, 0, r3, c1, c0, 0
    0xe083_42e4, // add r4, r3, r4, ror #5
    0xe285_5001, // add r5, r5, #1
    // empty:
    0xe024_7186, // eor r7, r4, r6, lsl #3
    0xe310_0002, // tst r0, #2
    0x0e01_7e10, // mcreq p14, 0, r7, c1, c0, 0
    0xe088_83a7, // add r8, r8, r7, lsr #7
    0xe218_901c, // ands r9, r8, #0x1c
    0x1aff_fff2, // bne loop
    0xee11_3e10, // mrc p14, 0, r3, c1, c0, 0
    0xe083_a0ea, // add r10, r3, r10, ror #1
    0xee01_ae10, // mcr p14, 0, r10, c1, c0, 0
    0xee10_fe10, // mrc p14, 0, apsr_nzcv, c0, c0, 0
    0xe0aa_a008, // adc r10, r10, r8
    0xeaff_ffec, // b loop
];

#[derive(Clone, Default)]
struct Debugger(Arc<Mutex<DebuggerState>>);

#[derive(Default)]
struct DebuggerState {
    /// A digest of the words from the CPU, each with the time at which it was
    /// seen.
    received: u64,
    /// A word that waits until the CPU has taken the last one.
    answer: Option<u32>,
    deadline: u64,
    is_pending: bool,
}

impl MmioDevice for Debugger {
    fn read(&mut self, _address: u64, data: &mut [u8]) {
        data.fill(0);
    }

    /// Acknowledges the interrupt.
    fn write(&mut self, _address: u64, _data: &[u8]) {
        self.0.lock().unwrap().is_pending = false;
    }
}

impl Arm926Platform for Debugger {
    fn tick(&mut self, now_ns: u64, dcc: &mut Dcc) -> Result<Lines> {
        let mut state = self.0.lock().unwrap();
        if let Some(word) = dcc.take_tx() {
            let seen = now_ns << 32 | u64::from(word);
            let digest = (state.received ^ seen).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            state.received = digest ^ digest >> 29;
            if digest >> 62 != 0 {
                state.answer = Some(word.rotate_left(3) ^ 0x55);
            }
            state.is_pending |= digest >> 59 & 7 == 0;
            state.deadline = now_ns + SILENCE;
        }
        if state.deadline <= now_ns {
            state.answer = Some(now_ns as u32);
            state.deadline = now_ns + SILENCE;
        }
        if let Some(answer) = state.answer
            && dcc.offer_rx(answer)
        {
            state.answer = None;
        }
        Ok(Lines {
            irq: state.is_pending,
            ..Lines::default()
        })
    }

    fn deadline_ns(&self) -> Option<u64> {
        Some(self.0.lock().unwrap().deadline)
    }

    fn save(&self) -> Result<Vec<u8>> {
        let state = self.0.lock().unwrap();
        let words = [
            state.deadline,
            state.answer.map_or(u64::MAX, u64::from),
            u64::from(state.is_pending),
            state.received,
        ];
        Ok(words.iter().flat_map(|word| word.to_le_bytes()).collect())
    }
}

struct DebuggerFactory;

impl PlatformFactory for DebuggerFactory {
    fn identity(&self) -> &str {
        "native-debugger-1"
    }

    fn create(
        &self,
        _ram: DmaMemory,
        bus: &mut MmioBus,
        _saved: Option<&[u8]>,
    ) -> Result<Box<dyn Arm926Platform>> {
        let debugger = Debugger::default();
        let range = MmioRange {
            base: u64::from(DEVICE),
            len: 0x1000,
        };
        bus.register(range, Box::new(debugger.clone()))?;
        Ok(Box::new(debugger))
    }
}

fn boards() -> Pair<Arm926BoardVcpu> {
    let pair = Pair::new(0, RAM_SIZE, |memory| {
        let clock = Arc::new(TimingContext::with_mode(ClockMode::Retired));
        let mut board =
            Arm926BoardVcpu::with_platform(memory, Arc::new(DebuggerFactory), clock).unwrap();
        board.bridge.trace_pc.set(None);
        board.cpu.regs[1] = DEVICE;
        board
    });
    pair.store_words(0, &PROGRAM);
    pair
}

fn run(pair: &mut Pair<Arm926BoardVcpu>, total: u64, quantum: u64) {
    let mut retired = 0;
    while retired < total {
        retired += pair
            .run_with(|board| {
                let clock = board.clock.clone().unwrap();
                let _current = clock.enter();
                board.run_retirement_budget(quantum)
            })
            .0;
    }
}

#[test]
#[ignore = "measurement"]
fn measure_transfers() {
    boards().measure("arm926 debug channel", |board, budget| {
        let clock = board.clock.clone().unwrap();
        let _current = clock.enter();
        board.run_retirement_budget(budget)
    });
}

/// The checkpoint that both boards are compared by depends on each word and on
/// the time at which the debugger got it.
#[test]
fn a_debugger_sees_each_word_at_the_next_instruction() {
    for quantum in [7, 101, 1000, 20_000] {
        let mut pair = boards();
        run(&mut pair, 100_000, quantum);
        let cpu = &pair.native.cpu;
        let interrupts = u64::from(cpu.regs[11]);
        assert!(interrupts > 200, "{interrupts} interrupts");
        assert!(cpu.regs[5] > 1000, "{} words were read", cpu.regs[5]);
        let stats = pair.native.native().stats();
        if quantum < 1000 || stats.verified_instructions != 0 {
            continue;
        }
        // The interpreter only acknowledges the interrupts and runs the
        // instruction in front of which one is taken, or the last one of a
        // budget.
        let budgets = 100_000 / quantum + interrupts + 1;
        assert!(stats.callouts <= interrupts, "{stats:?}");
        assert!(
            stats.interpreted_instructions <= 2 * budgets,
            "{stats:?}, {interrupts} interrupts"
        );
        pair.assert_native_share(90);
    }
}

/// A run ends in front of the instruction after a transfer without an answer
/// of the debugger, which it gives when that instruction starts.
#[test]
fn a_stop_behind_a_transfer_leaves_the_word_in_the_channel() {
    let after_write = 4 * 21;
    let after_read = 4 * 16;
    let stops = Arc::new(StopRanges::new(vec![
        (after_write, after_write),
        (after_read, after_read),
    ]));
    let mut pair = boards();
    let mut kept = [0; 2];
    for _ in 0..3000 {
        pair.run_with(|board| {
            let clock = board.clock.clone().unwrap();
            let _current = clock.enter();
            board.run_retirement_budget_until(1000, &stops)
        });
        let status = pair.native.cpu.dcc.status();
        match u64::from(pair.native.cpu.regs[15]) {
            pc if pc == after_write => kept[0] += u32::from(status & 2 != 0),
            pc if pc == after_read => kept[1] += u32::from(status & 1 == 0),
            _ => {}
        }
    }
    assert!(kept[0] > 200 && kept[1] > 200, "{kept:?}");
    pair.assert_ran_natively();
}
