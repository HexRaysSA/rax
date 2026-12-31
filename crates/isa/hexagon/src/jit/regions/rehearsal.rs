//! `RAX_JIT_VERIFY` for the packets that regions leave to a function of the
//! vCPU: services, and accesses with an exception. The function works first,
//! and the vCPU takes that back. The packet transaction then executes the
//! packet, and both have to have the same results.
use super::verify::{Image, differences};
use super::*;
use crate::HexagonTraceEvent;
use crate::cpu::StateImage;

/// What the vCPU does for a packet without its transaction.
#[derive(Debug)]
enum Work {
    /// Raise the exception of an access that native code has tried.
    Raise(Result<Option<VcpuExit>>),
    Serve(Service),
}

/// Results of a function, whose work has been taken back.
struct Rehearsal {
    label: String,
    outcome: String,
    state: StateImage,
    images: Vec<Image>,
    trace: Vec<HexagonTraceEvent>,
}

impl HexagonVcpu {
    /// Execute the packet at the PC with a transaction, and compare that with
    /// what the vCPU would do behind a region. `fault` is the exception of an
    /// access of the packet, and `service` its function. None if it has
    /// neither or if the vCPU cannot take the work back.
    pub(super) fn verify_callout(
        &mut self,
        regions: &mut Regions,
        fault: Option<Result<Option<VcpuExit>>>,
        service: Option<Service>,
    ) -> Option<Result<Option<VcpuExit>>> {
        let raised = fault.filter(|fault| self.handles(fault)).map(Work::Raise);
        let work = raised.or(service.map(Work::Serve))?;
        // The transaction can have changed the vectors.
        regions.forget_vectors();
        self.verify_work(regions, work)
    }

    /// Execute a packet in native code, and with the function of the vCPU if
    /// it has one, and compare both with the packet transaction.
    pub(super) fn verify_both(
        &mut self,
        regions: &mut Regions,
        at: Position,
        steps: &mut u64,
    ) -> Stop {
        let work = regions.service(at).map(Work::Serve);
        let rehearsal = work.and_then(|work| self.rehearse(regions, work));
        let stop = self.verify_packet(regions, at, steps);
        if let Some(rehearsal) = rehearsal.filter(|_| matches!(stop, Stop::Again)) {
            rehearsal.compare(self, &Ok(None), &[]);
            self.jit.stats.verified_callouts += 1;
        }
        stop
    }

    fn complete(&mut self, work: Work) -> Result<Option<VcpuExit>> {
        match work {
            Work::Raise(outcome) => self.raise(outcome),
            Work::Serve(service) => self.execute_service(service),
        }
    }

    /// Do the work for the packet at the PC and take it back. None if other
    /// processors could see it in the meantime.
    fn rehearse(&mut self, regions: &Regions, work: Work) -> Option<Rehearsal> {
        if regions.shared || self.shares_state() {
            return None;
        }
        let pc = self.regs.pc();
        let label = format!("[RAX_JIT_VERIFY] Hexagon packet at {pc:#010x}, {work:?}");
        let before = self.state_image();
        let ((outcome, trace), replaced) =
            self.note_stores(|cpu| cpu.collect_trace(|cpu| cpu.complete(work)));
        let images = replaced.into_iter().map(|(address, bytes)| {
            let host = atomic_ram::contiguous_host_ptr(&self.mem, address, bytes.len());
            Image::replaced(host.expect("bytes of RAM"), bytes)
        });
        let mut images: Vec<_> = images.collect();
        Image::swap_all(&mut images);
        let state = self.state_image();
        self.restore_image(before);
        Some(Rehearsal {
            label,
            outcome: format!("{outcome:?}"),
            state,
            images,
            trace,
        })
    }

    /// Execute the packet at the PC with a transaction, whose results stay in
    /// effect, and compare them with those of the work.
    fn verify_work(&mut self, regions: &Regions, work: Work) -> Option<Result<Option<VcpuExit>>> {
        let rehearsal = self.rehearse(regions, work)?;
        let (outcome, trace) = self.collect_trace(Self::step_counted);
        rehearsal.compare(self, &outcome, &trace);
        self.forward_trace(trace);
        self.jit.stats.verified_callouts += 1;
        Some(outcome)
    }
}

impl Rehearsal {
    /// Compare with the vCPU behind the same packet.
    fn compare(
        &self,
        cpu: &HexagonVcpu,
        outcome: &Result<Option<VcpuExit>>,
        trace: &[HexagonTraceEvent],
    ) {
        let label = &self.label;
        assert_eq!(self.outcome, format!("{outcome:?}"), "outcome of {label}");
        assert_eq!(self.trace, trace, "trace of {label}");
        let expected = cpu.state_image();
        let mut found = differences(&self.state.regs, &expected.regs);
        found.extend(self.state.different_parts(&expected));
        assert!(
            found.is_empty(),
            "{label} has different results:\n  {}",
            found.join("\n  ")
        );
        for image in &self.images {
            image.compare(|| label.clone());
        }
    }
}

#[cfg(test)]
impl HexagonVcpu {
    /// `verify_work` outside of a run of regions.
    fn verify_apart(&mut self, work: Work) -> Result<Option<VcpuExit>> {
        let mut regions = self.take_regions();
        regions.refresh(self);
        let result = self.verify_work(&regions, work);
        self.jit.regions = Some(regions);
        result.expect("private memory")
    }

    /// Execute the packet at the PC, which has this function.
    pub(crate) fn verify_service(&mut self, service: Service) -> Result<Option<VcpuExit>> {
        self.verify_apart(Work::Serve(service))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HexagonHardware, HexagonTracePorts};
    use rax_core::guest::{Endianness, HexagonIsa};
    use std::sync::mpsc;
    use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

    const RAM: usize = 0x5000;
    const CODE: u32 = 0x1000;
    const DATA: u32 = 0x3000;
    /// Descriptor of a DMA transfer.
    const TRANSFER: u32 = 0x3100;

    const LOAD: u32 = 0x9200_c002; // { r2 = memw_locked(r0) }
    const STORE: u32 = 0xa0a0_c100; // { memw_locked(r0,p0) = r1 }
    const DIAG: u32 = 0x6242_c020; // { diag(r2) }
    const DMLINK: u32 = 0xa602_c040; // { dmlink(r2,r0) }
    const DMSTART: u32 = 0xa602_c020; // { dmstart(r2) }
    const DMWAIT: u32 = 0xa800_c023; // { r3 = dmwait }
    const SWI: u32 = 0x6402_c000; // { swi(r2) }
    const CSWI: u32 = 0x6402_c020; // { cswi(r2) }
    const NOP: u32 = 0x7f00_c000;

    /// A CPU in front of these words. It has a reservation for the first word
    /// of the data.
    fn cpu(code: &[u32]) -> HexagonVcpu {
        let ram = Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), RAM)]).unwrap());
        // The transfer copies 1000 bytes by 16 bytes, so that they overlap.
        let transfer = [0, 1000, DATA + 0x800, DATA + 0x810];
        let bytes: Vec<u8> = (0..RAM).map(|index| (index * 7 >> 3) as u8).collect();
        ram.write_slice(&bytes, GuestAddress(0)).unwrap();
        for (address, words) in [(CODE, code), (TRANSFER, &transfer)] {
            let words: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            ram.write_slice(&words, GuestAddress(address.into()))
                .unwrap();
        }
        let mut cpu = HexagonVcpu::new(0, ram, HexagonIsa::V68, Endianness::Little);
        cpu.regs.r[..4].copy_from_slice(&[DATA, 5, TRANSFER, 7]);
        cpu.regs.set_pc(CODE);
        cpu.monitor.mark(DATA.into(), 4);
        cpu
    }

    /// The same for the only thread of a core, in Monitor mode.
    fn monitor(code: &[u32]) -> HexagonVcpu {
        let mut cpu = cpu(code);
        cpu.hardware = Some(Box::new(HexagonHardware::new(HexagonIsa::V68)));
        cpu
    }

    /// A CPU whose DMA engine has done a part of the transfer that the packet
    /// waits for.
    fn waiting() -> HexagonVcpu {
        let mut cpu = cpu(&[DMSTART, NOP, DMWAIT]);
        for _ in 0..2 {
            assert!(matches!(cpu.step_counted(), Ok(None)));
        }
        cpu
    }

    fn memory(cpu: &HexagonVcpu) -> Vec<u8> {
        let mut bytes = vec![0; RAM];
        cpu.mem.read_slice(&mut bytes, GuestAddress(0)).unwrap();
        bytes
    }

    fn service(word: u32) -> Service {
        Service::of(word, HexagonIsa::V68).expect("service")
    }

    /// Verify the packet at the PC with the function for `served`.
    fn verify(mut cpu: HexagonVcpu, served: u32) -> HexagonVcpu {
        assert!(matches!(cpu.verify_service(service(served)), Ok(None)));
        assert_eq!(cpu.jit.stats.verified_callouts, 1);
        cpu
    }

    #[test]
    fn work_is_taken_back() {
        for (mut cpu, word, stores) in [
            (cpu(&[LOAD]), LOAD, 0),
            (cpu(&[STORE]), STORE, 1),
            (cpu(&[DMLINK]), DMLINK, 1),
            // Three parts of the transfer, and the state in the descriptor.
            (waiting(), DMWAIT, 4),
            (monitor(&[SWI]), SWI, 0),
        ] {
            let mut regions = cpu.take_regions();
            regions.refresh(&cpu);
            let (before, bytes) = (cpu.state_image(), memory(&cpu));
            let work = Work::Serve(service(word));
            let rehearsal = cpu.rehearse(&regions, work).expect("rehearsal");
            let label = format!("{word:#010x}");
            let after = cpu.state_image();
            assert_eq!(differences(&before.regs, &after.regs), [""; 0], "{label}");
            assert_eq!(before.different_parts(&after), [""; 0], "{label}");
            assert!(memory(&cpu) == bytes, "{label}");
            assert_eq!(rehearsal.images.len(), stores, "{label}");
            let changed = !after.different_parts(&rehearsal.state).is_empty();
            assert!(changed, "{label}");
            verify(cpu, word);
        }
    }

    #[test]
    fn trace_events_arrive_once() {
        let mut cpu = cpu(&[DIAG]);
        let (observer, events) = mpsc::channel();
        cpu.set_trace_ports(HexagonTracePorts::observed_by(observer));
        let _cpu = verify(cpu, DIAG);
        let event = HexagonTraceEvent::Diag {
            pc: CODE,
            value: TRANSFER,
        };
        assert_eq!(events.try_iter().collect::<Vec<_>>(), [event]);
    }

    #[test]
    #[should_panic(expected = "R2: native 0x3100, interpreter 0x")]
    fn another_register_is_reported() {
        verify(cpu(&[LOAD]), LOAD | 1);
    }

    #[test]
    #[should_panic(expected = "different memory at page offset 0x0: native [07, ")]
    fn another_stored_word_is_reported() {
        verify(cpu(&[STORE]), STORE | 2 << 8); // { memw_locked(r0,p0) = r3 }
    }

    #[test]
    #[should_panic(expected = "packets and reservation: ")]
    fn another_reservation_is_reported() {
        let mut cpu = cpu(&[LOAD]);
        // { r3:2 = memd_locked(r0) } loads the same value for R3.
        let bytes = 7u32.to_le_bytes();
        cpu.mem
            .write_slice(&bytes, GuestAddress(u64::from(DATA) + 4))
            .unwrap();
        cpu.monitor.clear();
        verify(cpu, LOAD | 1 << 12);
    }

    #[test]
    #[should_panic(expected = "Monitor state, supervisor registers [")]
    fn another_change_of_a_monitor_is_reported() {
        verify(monitor(&[SWI]), CSWI);
    }

    #[test]
    #[should_panic(expected = "trace of [RAX_JIT_VERIFY] Hexagon packet at 0x00001000")]
    fn another_trace_event_is_reported() {
        verify(cpu(&[DIAG]), DIAG ^ 1 << 16); // { diag(r3) }
    }

    #[test]
    #[should_panic(expected = "outcome of [RAX_JIT_VERIFY] Hexagon packet at 0x00001000")]
    fn an_exception_that_the_packet_does_not_have_is_reported() {
        let error = Error::Emulator("exception of native code".into());
        let _ = cpu(&[LOAD]).verify_apart(Work::Raise(Err(error)));
    }
}
