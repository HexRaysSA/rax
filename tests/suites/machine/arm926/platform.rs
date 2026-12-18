//! Public-API-only external ARM926 board.
use rax::devices::bus::{MmioBus, MmioDevice, MmioRange};
use rax::error::{Error, Result};
use rax::isa::arm::aarch32::dcc::Dcc;
use rax::machine::arm926_platform::*;
use rax::vm::Vmm;
use std::sync::{Arc, Mutex};

#[derive(Clone, Default)]
struct Fixture(Arc<Mutex<Vec<u8>>>);
impl MmioDevice for Fixture {
    fn read(&mut self, _: u64, data: &mut [u8]) {
        data.fill(0x5a);
    }
    fn write(&mut self, addr: u64, data: &[u8]) {
        self.0
            .lock()
            .unwrap()
            .extend([addr as u8, data.len() as u8, data[0]]);
    }
    fn try_write(&mut self, addr: u64, data: &[u8]) -> Result<()> {
        if addr == 0x1000_0004 {
            return Err(Error::Emulator("read-only".into()));
        }
        self.write(addr, data);
        Ok(())
    }
}
struct Board(Fixture, bool);
impl Arm926Platform for Board {
    fn tick(&mut self, _: u64, dcc: &mut Dcc) -> Result<Lines> {
        if let Some(word) = dcc.take_tx() {
            self.0.0.lock().unwrap().push(word as u8);
            self.1 = true;
        }
        Ok(Lines {
            shutdown: self.1,
            ..Default::default()
        })
    }
    fn save(&self) -> Result<Vec<u8>> {
        Ok(vec![u8::from(self.1)])
    }
}
impl PlatformFactory for Fixture {
    fn identity(&self) -> &str {
        "fixture-1"
    }
    fn create(
        &self,
        ram: DmaMemory,
        bus: &mut MmioBus,
        saved: Option<&[u8]>,
    ) -> Result<Box<dyn Arm926Platform>> {
        assert!(ram.write(0x07ff_ffff, &[1, 2]).is_err());
        bus.register(
            MmioRange {
                base: 0x1000_0000,
                len: 8,
            },
            Box::new(self.clone()),
        )?;
        Ok(Box::new(Board(self.clone(), saved == Some(&[1][..]))))
    }
}
#[derive(Clone)]
struct Timer(bool);

impl PlatformFactory for Timer {
    fn identity(&self) -> &str {
        "timer-test"
    }

    fn create(
        &self,
        _: DmaMemory,
        _: &mut MmioBus,
        _: Option<&[u8]>,
    ) -> Result<Box<dyn Arm926Platform>> {
        Ok(Box::new(self.clone()))
    }
}

impl Arm926Platform for Timer {
    fn deadline_ns(&self) -> Option<u64> {
        Some(100_000)
    }

    fn tick(&mut self, now: u64, _: &mut Dcc) -> Result<Lines> {
        Ok(Lines {
            irq: now >= 100_000,
            fiq: self.0 && now >= 100_000,
            shutdown: false,
        })
    }

    fn save(&self) -> Result<Vec<u8>> {
        Ok(vec![])
    }
}

fn vector_vm(factory: impl PlatformFactory + 'static, code: [u32; 3]) -> Vmm {
    let mut image = vec![0u8; 0x100];
    for vector in [0x10, 0x18, 0x1c] {
        image[vector..vector + 4].copy_from_slice(&0xeaff_fffeu32.to_le_bytes());
    }
    image.extend(code.into_iter().flat_map(u32::to_le_bytes));
    let machine = Handoff {
        name: "vectors",
        load: 0,
        entry: 0x100,
        image: image.into(),
    };
    let cfg = super::make_board_config(
        super::Arm32BoardKind::VersatilePb,
        file!().into(),
        None,
        None,
    );
    Vmm::new_arm926(cfg, Box::new(machine), Arc::new(factory)).unwrap()
}

#[test]
fn idle_clock_wakes_wfi_and_fiq_has_priority() {
    for (fiq, vector) in [(false, 0x18), (true, 0x1c)] {
        let mut vm = vector_vm(
            Timer(fiq),
            [
                0xe321_f013, // MSR CPSR_c, #SVC (both interrupt classes enabled)
                0xee07_0f90, // MCR p15,0,r0,c7,c0,4 (WFI)
                0xeaff_fffe,
            ],
        );
        for _ in 0..3 {
            vm.run_arm926_turn().unwrap();
        }
        let rax::vm::vcpu::CpuState::Aarch32(s) = vm.capture_cpu_states().unwrap().remove(0).state
        else {
            panic!()
        };
        assert_eq!(s.regs.pc, vector);
        assert!(vm.timing_context().elapsed_nanos() >= 100_000);
        assert!(vm.retired_units() < 10000);
    }
}

#[test]
fn rejected_platform_state_preserves_live_vm() {
    let code = [0xeaff_fffe; 3];
    let mut source = vector_vm(Timer(true), code);
    let snapshot = source.take_snapshot_bundle(0).unwrap();
    let mut target = vector_vm(Fixture::default(), code);
    target.run_arm926_turn().unwrap();
    let before = target.retired_units();
    assert!(before > 0);
    assert!(target.restore_snapshot_bundle(&snapshot).is_err());
    assert_eq!(target.retired_units(), before);
    target.run_arm926_turn().unwrap();
    assert!(target.retired_units() > before);
}

#[test]
fn faulting_write_vectors_to_data_abort() {
    let mut vm = vector_vm(
        Fixture::default(),
        [
            0xe3a0_1201, // mov r1,#0x10000000
            0xe581_0004, // str r0,[r1,#4] rejected by fixture
            0xeaff_fffe,
        ],
    );
    vm.run_arm926_turn().unwrap();
    let rax::vm::vcpu::CpuState::Aarch32(s) = vm.capture_cpu_states().unwrap().remove(0).state
    else {
        panic!()
    };
    assert_eq!(
        (s.regs.pc, s.regs.lr, s.sregs.dfsr & 15, s.sregs.dfar),
        (0x10, 0x10c, 8, 0x1000_0004)
    );
}

#[test]
fn strict_widths_and_faults() {
    let board = Fixture::default();
    let mut bus = MmioBus::new();
    bus.register(
        MmioRange {
            base: 0x1000_0000,
            len: 8,
        },
        Box::new(board.clone()),
    )
    .unwrap();
    for (addr, len) in [
        (0x1000_0006, 4),
        (0x1000_0000, 3),
        (0x1000_0004, 1),
        (u64::MAX, 2),
    ] {
        assert!(bus.write_strict(addr, &[0; 4][..len]).is_err());
    }
    assert!(board.0.lock().unwrap().is_empty());
}
#[test]
fn injected_machine_handoff_and_restore() {
    let board = Fixture::default();
    let words: [u32; 7] = [
        0xe3a0_1201, // mov r1,#0x10000000
        0xe5d1_2000, // ldrb r2,[r1]
        0xe5c1_2001, // strb r2,[r1,#1]
        0xe1c1_20b2, // strh r2,[r1,#2]
        0xe581_0000, // str r0,[r1]
        0xee01_2e10, // mcr p14,0,r2,c1,c0,0
        0xeaff_fffe,
    ];
    let machine = Handoff {
        name: "fixture",
        load: 0x104,
        entry: 0x104,
        image: words.into_iter().flat_map(u32::to_le_bytes).collect(),
    };
    let cfg = super::make_board_config(
        super::Arm32BoardKind::VersatilePb,
        file!().into(),
        None,
        None,
    );
    let mut vm = Vmm::new_arm926(cfg, Box::new(machine), Arc::new(board.clone())).unwrap();
    assert_eq!(vm.machine().name(), "fixture");
    let checkpoint = vm.take_snapshot_bundle(0).unwrap();
    for _ in 0..2 {
        assert!((0..10).any(|_| vm.run_arm926_turn().unwrap()));
        assert_eq!(
            *board.0.lock().unwrap(),
            [1, 1, 0x5a, 2, 2, 0x5a, 0, 4, 4, 0x5a]
        );
        board.0.lock().unwrap().clear();
        vm.restore_snapshot_bundle(&checkpoint).unwrap();
    }
}
