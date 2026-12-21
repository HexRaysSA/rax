//! Controller admission and RAM/reservation publication at one checkpoint boundary.

pub mod capture;
pub mod resources;
#[cfg(feature = "compression")]
pub mod stream;

#[cfg(test)]
mod s3c_tests;

use rax_core::error::{Error, Result};
use rax_core::time::Instant;
use rax_core::timing::{ClockEpoch, ClockState};
use rax_devices::interrupt::gic::Gic;
use rax_devices::interrupt::gic::checkpoint::GicCheckpoint;
use rax_devices::soc::s3c64xx::S3cUart;
use rax_memory::reservations::{FrozenDomain, MemoryDomain, Monitor, Reservation};
use rax_model_hexagon::HexagonCore;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use vm_memory::{GuestMemoryError, GuestMemoryMmap};

/// Live memory and controller handles acquired together at a stopped VM boundary.
pub struct CheckpointBindings {
    domain: Arc<MemoryDomain>,
    gics: Vec<Arc<Mutex<Gic>>>,
    s3c_uarts: Vec<Arc<Mutex<S3cUart>>>,
}

impl CheckpointBindings {
    pub fn new(memory: &GuestMemoryMmap, mut gics: Vec<Arc<Mutex<Gic>>>) -> Self {
        gics.sort_by_key(|handle| Arc::as_ptr(handle) as usize);
        gics.dedup_by(|a, b| Arc::ptr_eq(a, b));
        Self {
            domain: MemoryDomain::for_memory(memory),
            gics,
            s3c_uarts: Vec::new(),
        }
    }

    pub fn with_s3c_uarts(mut self, mut uarts: Vec<Arc<Mutex<S3cUart>>>) -> Self {
        uarts.sort_by_key(|handle| Arc::as_ptr(handle) as usize);
        uarts.dedup_by(|a, b| Arc::ptr_eq(a, b));
        self.s3c_uarts = uarts;
        self
    }

    /// The caller holds PCI, shared-platform and legacy-device locks already.
    /// Owned S3C UARTs precede owned GICs, then the RAM domain.
    pub fn enter(&self) -> Result<CheckpointPublication<'_>> {
        self.enter_with_clock(None)
    }

    pub fn enter_for_restore(
        &self,
        incoming: Option<&ClockState>,
    ) -> Result<CheckpointPublication<'_>> {
        self.enter_with_clock(incoming)
    }

    fn enter_with_clock(&self, incoming: Option<&ClockState>) -> Result<CheckpointPublication<'_>> {
        let mut s3c_uarts = Vec::with_capacity(self.s3c_uarts.len());
        for handle in &self.s3c_uarts {
            s3c_uarts.push(RefCell::new(handle.lock().map_err(|_| {
                Error::Emulator("checkpoint owned S3C UART lock poisoned".into())
            })?));
        }
        let mut gics = Vec::with_capacity(self.gics.len());
        for handle in &self.gics {
            gics.push(RefCell::new(handle.lock().map_err(|_| {
                Error::Emulator("checkpoint owned GIC lock poisoned".into())
            })?));
        }
        let memory = self.domain.freeze();
        let capture_epoch = ClockEpoch::selected_at(Instant::now());
        let activation_clock = capture_epoch.for_restore(incoming)?;
        Ok(CheckpointPublication {
            bindings: self,
            capture_epoch,
            activation_clock,
            importing_clock: incoming.is_some(),
            activation_epoch: OnceLock::new(),
            hexagon_core: OnceLock::new(),
            memory: RefCell::new(memory),
            gics,
            s3c_uarts,
            s3c_uart_images: (0..self.s3c_uarts.len())
                .map(|_| RefCell::new(None))
                .collect(),
            s3c_uart_published: (0..self.s3c_uarts.len())
                .map(|_| Cell::new(false))
                .collect(),
        })
    }
}

/// A stopped VM's admitted controller and physical-memory boundary. Construction
/// is crate-owned; backend hooks receive it without gaining a second RAM lock.
pub struct CheckpointPublication<'bindings> {
    bindings: &'bindings CheckpointBindings,
    capture_epoch: ClockEpoch,
    activation_clock: ClockEpoch,
    importing_clock: bool,
    activation_epoch: OnceLock<ClockEpoch>,
    /// A detached Monitor cluster, shared only by this restore transaction.
    hexagon_core: OnceLock<HexagonCore>,
    memory: RefCell<FrozenDomain<'bindings>>,
    gics: Vec<RefCell<MutexGuard<'bindings, Gic>>>,
    s3c_uarts: Vec<RefCell<MutexGuard<'bindings, S3cUart>>>,
    s3c_uart_images: Vec<RefCell<Option<Vec<u8>>>>,
    s3c_uart_published: Vec<Cell<bool>>,
}

enum Activation {
    None,
    Detached(Arc<AtomicBool>),
    Memory {
        monitor: Monitor,
        reservation: Option<Reservation>,
        event: Option<(Arc<AtomicBool>, bool)>,
        completed: Arc<AtomicBool>,
    },
    S3c {
        uart: Option<(usize, S3cUart)>,
        resume_epoch: Option<Arc<OnceLock<ClockEpoch>>>,
        exclusive: Option<(Monitor, Option<Reservation>)>,
        event: Option<(Arc<AtomicBool>, bool)>,
        completed: Arc<AtomicBool>,
    },
    Aarch64 {
        monitor: Monitor,
        reservation: Option<Reservation>,
        gic: Option<(usize, GicCheckpoint)>,
        event: (Arc<AtomicBool>, bool),
        completed: Arc<AtomicBool>,
    },
}

/// Admitted bindings for one detached CPU. It borrows only the publication
/// scope, so the CPU can move into the live vector without invalidating it.
pub struct CpuPublication<'scope, 'bindings> {
    scope: &'scope CheckpointPublication<'bindings>,
    activation: Activation,
}

impl<'bindings> CheckpointPublication<'bindings> {
    /// Reuse the first detached core for every Monitor thread in this restore.
    pub fn hexagon_core(&self, candidate: &HexagonCore) -> &HexagonCore {
        self.hexagon_core.get_or_init(|| candidate.clone())
    }

    pub fn capture_reservation(&self, monitor: &Monitor) -> Result<Option<Reservation>> {
        if !self.memory.borrow().owns(monitor) {
            return Err(Error::InvalidConfig(
                "checkpoint reservation memory binding differs".into(),
            ));
        }
        Ok(monitor.get())
    }

    pub fn prepare_memory(
        &self,
        monitor: Monitor,
        reservation: Option<Reservation>,
        completed: Arc<AtomicBool>,
    ) -> Result<CpuPublication<'_, 'bindings>> {
        self.validate_reservation(&monitor, reservation)?;
        Ok(CpuPublication {
            scope: self,
            activation: Activation::Memory {
                monitor,
                reservation,
                event: None,
                completed,
            },
        })
    }

    fn validate_reservation(
        &self,
        monitor: &Monitor,
        reservation: Option<Reservation>,
    ) -> Result<()> {
        let memory = self.memory.borrow();
        if !memory.owns(monitor) || reservation.is_some_and(|value| !memory.admits(value)) {
            return Err(Error::InvalidConfig(
                "checkpoint reservation binding or range differs".into(),
            ));
        }
        Ok(())
    }

    /// CPU-owned state needs no shared controller setter, but entry must wait
    /// until the caller has published restored RAM at this stopped boundary.
    pub fn prepare_detached(
        &self,
        memory: &GuestMemoryMmap,
        completed: Arc<AtomicBool>,
    ) -> Result<CpuPublication<'_, 'bindings>> {
        if !Arc::ptr_eq(&self.bindings.domain, &MemoryDomain::for_memory(memory)) {
            return Err(Error::InvalidConfig(
                "checkpoint detached CPU memory binding differs".into(),
            ));
        }
        Ok(CpuPublication {
            scope: self,
            activation: Activation::Detached(completed),
        })
    }

    pub fn empty(&self) -> CpuPublication<'_, 'bindings> {
        CpuPublication {
            scope: self,
            activation: Activation::None,
        }
    }

    fn gic_index(&self, handle: &Arc<Mutex<Gic>>) -> Result<usize> {
        self.bindings
            .gics
            .iter()
            .position(|other| Arc::ptr_eq(handle, other))
            .ok_or_else(|| Error::InvalidConfig("checkpoint GIC binding differs".into()))
    }

    pub fn capture_gic(&self, handle: &Arc<Mutex<Gic>>) -> Result<GicCheckpoint> {
        Ok(self.gics[self.gic_index(handle)?].borrow().checkpoint())
    }

    fn s3c_uart_index(&self, handle: &Arc<Mutex<S3cUart>>) -> Result<usize> {
        self.bindings
            .s3c_uarts
            .iter()
            .position(|other| Arc::ptr_eq(handle, other))
            .ok_or_else(|| Error::InvalidConfig("checkpoint S3C UART binding differs".into()))
    }

    pub fn capture_s3c_uart(&self, handle: &Arc<Mutex<S3cUart>>) -> Result<S3cUart> {
        self.s3c_uarts[self.s3c_uart_index(handle)?]
            .borrow()
            .checkpoint_clone()
    }

    pub fn prepare_s3c(
        &self,
        uart: Option<(Arc<Mutex<S3cUart>>, S3cUart)>,
        completed: Arc<AtomicBool>,
    ) -> Result<CpuPublication<'_, 'bindings>> {
        let uart = uart
            .map(|(handle, state)| {
                let index = self.s3c_uart_index(&handle)?;
                let image = rax_core::codec::serialize_limited(&state, 16 * 1024 * 1024)
                    .map_err(|e| Error::InvalidConfig(format!("checkpoint S3C UART image: {e}")))?;
                let mut expected = self.s3c_uart_images[index].borrow_mut();
                match &*expected {
                    Some(other) if *other != image => {
                        return Err(Error::InvalidConfig(
                            "checkpoint S3C UART images conflict for shared owner".into(),
                        ));
                    }
                    None => *expected = Some(image),
                    _ => {}
                }
                Ok((index, state))
            })
            .transpose()?;
        Ok(CpuPublication {
            scope: self,
            activation: Activation::S3c {
                uart,
                resume_epoch: None,
                exclusive: None,
                event: None,
                completed,
            },
        })
    }

    /// One source sample shared by every CPU captured in this writer scope.
    pub fn capture_time(&self) -> ClockEpoch {
        self.capture_epoch.clone()
    }

    /// Bind a software platform's elapsed clocks to the same admitted RAM/UART
    /// publication. The epoch has one writer in this thread-confined scope;
    /// reading a staged clock never initializes it or starts guest time.
    pub fn prepare_s3c_clock(
        &self,
        memory: &GuestMemoryMmap,
        uart: Option<(Arc<Mutex<S3cUart>>, S3cUart)>,
        completed: Arc<AtomicBool>,
        epoch: Arc<OnceLock<ClockEpoch>>,
    ) -> Result<CpuPublication<'_, 'bindings>> {
        let _binding = self.prepare_detached(memory, completed.clone())?;
        if epoch.get().is_some() {
            return Err(Error::InvalidConfig(
                "checkpoint clock was activated before publication".into(),
            ));
        }
        let mut permit = self.prepare_s3c(uart, completed)?;
        if let Activation::S3c { resume_epoch, .. } = &mut permit.activation {
            *resume_epoch = Some(epoch);
        }
        Ok(permit)
    }

    pub fn prepare_aarch64(
        &self,
        monitor: Monitor,
        reservation: Option<Reservation>,
        owned_gic: Option<(Arc<Mutex<Gic>>, GicCheckpoint)>,
        event: (Arc<AtomicBool>, bool),
        completed: Arc<AtomicBool>,
    ) -> Result<CpuPublication<'_, 'bindings>> {
        self.validate_reservation(&monitor, reservation)?;
        let gic = owned_gic
            .map(|(handle, state)| {
                let index = self.gic_index(&handle)?;
                self.gics[index].borrow().validate_checkpoint(&state)?;
                Ok::<_, Error>((index, state))
            })
            .transpose()?;
        Ok(CpuPublication {
            scope: self,
            activation: Activation::Aarch64 {
                monitor,
                reservation,
                gic,
                event,
                completed,
            },
        })
    }

    pub fn write(&self, address: u64, bytes: &[u8]) -> std::result::Result<(), GuestMemoryError> {
        self.memory.borrow_mut().write(address, bytes)
    }
}

impl CpuPublication<'_, '_> {
    pub fn with_aarch32_event(mut self, latch: Option<(Arc<AtomicBool>, bool)>) -> Result<Self> {
        match &mut self.activation {
            Activation::Memory { event, .. } | Activation::S3c { event, .. } => *event = latch,
            _ => {
                return Err(Error::InvalidConfig(
                    "AArch32 event latch requires an AArch32 publication".into(),
                ));
            }
        }
        Ok(self)
    }

    /// Admit the physical reservation alongside an ARM11 board's UART and
    /// clock. Publication reinstates the right only after RAM is restored.
    pub fn with_arm11_reservation(
        mut self,
        monitor: Monitor,
        reservation: Option<Reservation>,
    ) -> Result<Self> {
        let Activation::S3c { exclusive, .. } = &mut self.activation else {
            return Err(Error::InvalidConfig(
                "ARM11 reservation requires a board publication".into(),
            ));
        };
        self.scope.validate_reservation(&monitor, reservation)?;
        *exclusive = Some((monitor, reservation));
        Ok(self)
    }

    /// All mapping/controller admission happened before RAM or live CPU state
    /// changed. No callback, allocation, lock acquisition or native setter runs.
    pub fn commit(self) {
        match self.activation {
            Activation::None => {}
            Activation::Detached(completed) => completed.store(true, Ordering::Release),
            Activation::Memory {
                monitor,
                reservation,
                event,
                completed,
            } => {
                if !completed.load(Ordering::Acquire) {
                    self.scope.memory.borrow().restore(&monitor, reservation);
                    if let Some((latch, pending)) = event {
                        latch.store(pending, Ordering::Release);
                    }
                    completed.store(true, Ordering::Release);
                }
            }
            Activation::S3c {
                uart,
                resume_epoch,
                exclusive,
                event,
                completed,
            } => {
                if completed.load(Ordering::Acquire) {
                    return;
                }
                if let Some((index, state)) = uart {
                    // Each shared owner publishes once, even when multiple
                    // CPUs carry the same compatible historical wire image.
                    if !self.scope.s3c_uart_published[index].replace(true) {
                        **self.scope.s3c_uarts[index].borrow_mut() = state;
                    }
                }
                if let Some(epoch) = resume_epoch {
                    let now = self
                        .scope
                        .activation_epoch
                        .get_or_init(|| {
                            self.scope
                                .activation_clock
                                .at_publication(self.scope.importing_clock)
                        })
                        .clone();
                    let _ = epoch.set(now);
                }
                if let Some((monitor, rights)) = exclusive {
                    self.scope.memory.borrow().restore(&monitor, rights);
                }
                if let Some((latch, pending)) = event {
                    latch.store(pending, Ordering::Release);
                }
                completed.store(true, Ordering::Release);
            }
            Activation::Aarch64 {
                monitor,
                reservation,
                gic,
                event,
                completed,
            } => {
                // Multiple admitted permits can exist in this thread-confined
                // scope. Only the first may publish the saved activation.
                if completed.load(Ordering::Acquire) {
                    return;
                }
                if let Some((index, state)) = gic {
                    self.scope.gics[index]
                        .borrow_mut()
                        .restore_checkpoint(state);
                }
                self.scope.memory.borrow().restore(&monitor, reservation);
                event.0.store(event.1, Ordering::Release);
                completed.store(true, Ordering::Release);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;
    use vm_memory::{Bytes, GuestAddress};

    #[test]
    fn physical_publication_excludes_writers_from_another_map_view() {
        use rax_memory::reservations::write;
        use vm_memory::GuestRegionMmap;

        let shared = Arc::new(GuestRegionMmap::from_range(GuestAddress(0), 4096, None).unwrap());
        let extra = Arc::new(GuestRegionMmap::from_range(GuestAddress(8192), 4096, None).unwrap());
        let first = GuestMemoryMmap::from_arc_regions(vec![shared.clone()]).unwrap();
        let second = GuestMemoryMmap::from_arc_regions(vec![shared, extra]).unwrap();

        let bindings = CheckpointBindings::new(&first, vec![]);
        let scope = bindings.enter().unwrap();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            entered_tx.send(()).unwrap();
            write(&second, 128, &[0; 8]).unwrap();
            done_tx.send(()).unwrap();
        });
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(matches!(
            done_rx.recv_timeout(Duration::from_millis(100)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        drop(scope);
        done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        worker.join().unwrap();
    }

    fn memory() -> GuestMemoryMmap {
        GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 4096)]).unwrap()
    }

    #[test]
    fn hexagon_threads_share_one_core_only_within_their_restore() {
        use rax_core::guest::HexagonIsa;

        let ram = memory();
        let bindings = CheckpointBindings::new(&ram, Vec::new());
        let first = HexagonCore::new(HexagonIsa::V68, 2).unwrap();
        let second = HexagonCore::new(HexagonIsa::V68, 1).unwrap();

        {
            let scope = bindings.enter().unwrap();
            let selected = scope.hexagon_core(&first);
            assert!(std::ptr::eq(selected, scope.hexagon_core(&second)));
            assert_eq!(selected.thread_count(), 2);
        }

        let next = bindings.enter().unwrap();
        assert_eq!(next.hexagon_core(&second).thread_count(), 1);
    }

    #[test]
    fn foreign_domain_and_unmapped_rights_fail_before_publication() {
        let memory = memory();
        let foreign = self::memory();
        let monitor = MemoryDomain::for_memory(&memory).register();
        let other = MemoryDomain::for_memory(&foreign).register();
        monitor.mark(64, 4);
        let bindings = CheckpointBindings::new(&memory, vec![]);
        let scope = bindings.enter().unwrap();
        for (target, right) in [
            (other, None),
            (
                monitor.clone(),
                Some(Reservation {
                    address: 4096,
                    size: 4,
                }),
            ),
            (
                monitor.clone(),
                Some(Reservation {
                    address: 3,
                    size: 4,
                }),
            ),
        ] {
            let active = Arc::new(AtomicBool::new(false));
            assert!(
                scope
                    .prepare_aarch64(
                        target,
                        right,
                        None,
                        (Arc::new(AtomicBool::new(false)), false),
                        active.clone()
                    )
                    .is_err()
            );
            assert!(!active.load(Ordering::Acquire));
            assert_eq!(
                monitor.get(),
                Some(Reservation {
                    address: 64,
                    size: 4
                })
            );
        }
    }

    #[test]
    fn duplicate_publication_cannot_restore_consumed_reservation_rights() {
        let memory = memory();
        let monitor = MemoryDomain::for_memory(&memory).register();
        let bindings = CheckpointBindings::new(&memory, vec![]);
        let scope = bindings.enter().unwrap();
        let active = Arc::new(AtomicBool::new(false));
        let event = Arc::new(AtomicBool::new(false));
        let prepare = || {
            scope
                .prepare_aarch64(
                    monitor.clone(),
                    Some(Reservation {
                        address: 64,
                        size: 4,
                    }),
                    None,
                    (event.clone(), true),
                    active.clone(),
                )
                .unwrap()
        };
        let first = prepare();
        let duplicate = prepare();
        first.commit();
        assert!(active.load(Ordering::Acquire));
        assert!(monitor.get().is_some());
        scope.write(64, &[9]).unwrap();
        assert!(monitor.get().is_none());
        event.store(false, Ordering::Release);
        duplicate.commit();
        assert!(
            !event.load(Ordering::Acquire),
            "duplicate activation must not replay an event"
        );
        assert!(monitor.get().is_none(), "activation must publish only once");
    }

    #[test]
    fn dropping_a_permit_does_not_activate_or_change_reservations() {
        let memory = memory();
        let monitor = MemoryDomain::for_memory(&memory).register();
        let bindings = CheckpointBindings::new(&memory, vec![]);
        let scope = bindings.enter().unwrap();
        let active = Arc::new(AtomicBool::new(false));
        let permit = scope
            .prepare_aarch64(
                monitor.clone(),
                Some(Reservation {
                    address: 64,
                    size: 4,
                }),
                None,
                (Arc::new(AtomicBool::new(false)), false),
                active.clone(),
            )
            .unwrap();
        drop(permit);
        assert!(!active.load(Ordering::Acquire));
        assert!(monitor.get().is_none());
    }

    #[test]
    fn skipping_an_identical_ram_copy_still_invalidates_the_old_exclusive_right() {
        let memory = memory();
        let monitor = MemoryDomain::for_memory(&memory).register();
        monitor.mark(64, 4);
        let bindings = CheckpointBindings::new(&memory, vec![]);
        let scope = bindings.enter().unwrap();
        scope.write(64, &[0; 4]).unwrap();
        assert!(monitor.get().is_none());
        let mut bytes = [1; 4];
        memory.read_slice(&mut bytes, GuestAddress(64)).unwrap();
        assert_eq!(bytes, [0; 4]);
    }

    #[test]
    fn controlled_writer_waits_until_the_complete_publication_boundary_ends() {
        let memory = memory();
        let domain = MemoryDomain::for_memory(&memory);
        let monitor = domain.register();
        let bindings = CheckpointBindings::new(&memory, vec![]);
        let scope = bindings.enter().unwrap();
        let active = Arc::new(AtomicBool::new(false));
        let permit = scope
            .prepare_aarch64(
                monitor.clone(),
                Some(Reservation {
                    address: 64,
                    size: 4,
                }),
                None,
                (Arc::new(AtomicBool::new(false)), false),
                active.clone(),
            )
            .unwrap();
        scope.write(64, &[1; 4]).unwrap();
        permit.commit();
        let (started_tx, started_rx) = mpsc::channel();
        let (finished_tx, finished_rx) = mpsc::channel();
        let backing = memory.clone();
        let writer = std::thread::spawn(move || {
            started_tx.send(()).unwrap();
            domain.write(&backing, 64, &[2; 4]).unwrap();
            finished_tx.send(()).unwrap();
        });
        started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(matches!(
            finished_rx.recv_timeout(Duration::from_millis(30)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        assert!(active.load(Ordering::Acquire));
        assert!(monitor.get().is_some());
        drop(scope);
        finished_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        writer.join().unwrap();
        assert!(monitor.get().is_none());
        let mut bytes = [0; 4];
        memory.read_slice(&mut bytes, GuestAddress(64)).unwrap();
        assert_eq!(bytes, [2; 4]);
    }
}
