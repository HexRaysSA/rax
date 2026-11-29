//! Public Intel backend with SDK symbols supplied by this executable.
//! No Hypervisor VM or guest instruction executes. Intel binaries can run
//! through Rosetta on Apple Silicon; the SDK ownership contract is simulated.
#![cfg(all(target_os = "macos", target_arch = "x86_64", feature = "hvf"))]

use rax::backend::Backend;
use rax::backend::hvf::{HvfBackend, HvfVm};
use rax::vm::memory::GuestMemoryWrapper;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, ThreadId};

static SERIAL: Mutex<()> = Mutex::new(());
static SDK: Mutex<Sdk> = Mutex::new(Sdk::new());

#[path = "hvf_intel_owner/native_msr.rs"]
mod native_msr;

#[path = "hvf_intel_owner/native_init.rs"]
mod native_init;

#[path = "hvf_intel_owner/native_topology.rs"]
mod native_topology;

#[path = "hvf_intel_owner/native_pat.rs"]
mod native_pat;

#[path = "hvf_intel_owner/native_irq.rs"]
mod native_irq;

#[path = "hvf_intel_owner/native_mmio_debug.rs"]
mod native_mmio_debug;

#[path = "hvf_intel_owner/native_mmio_coherence.rs"]
mod native_mmio_coherence;
#[path = "hvf_intel_owner/native_mmio_legacy.rs"]
mod native_mmio_legacy;

#[path = "hvf_intel_owner/native_port_debug.rs"]
mod native_port_debug;

#[path = "hvf_intel_owner/native_context.rs"]
mod native_context;

#[path = "hvf_intel_owner/native_file.rs"]
mod native_file;

#[path = "hvf_intel_owner/native_clock.rs"]
mod native_clock;

#[path = "hvf_intel_owner/native_scheduling.rs"]
mod native_scheduling;

#[path = "hvf_intel_owner/native_window.rs"]
mod native_window;

struct Cpu {
    owner: ThreadId,
    registers: BTreeMap<u32, u64>,
    vmcs: BTreeMap<u32, u64>,
    msrs: BTreeMap<u32, u64>,
    native_msrs: BTreeSet<u32>,
    exits: VecDeque<u32>,
    fpstate: Vec<u8>,
    tsc_offset: i64,
    deadlines: Vec<u64>,
    raw_entries: usize,
    pin_writes: usize,
    window_exits: usize,
    consecutive_windows: usize,
    auto_ack_window: bool,
    brief_irq_window: bool,
    iret_before_exit: bool,
    nmi_window_exits: usize,
    window_control_reads: usize,
    window_control_writes: Vec<u64>,
    window_fault: Option<WindowFault>,
    data_debug_fault: Option<DataDebugFault>,
    timer_visible: bool,
    delay_tpr_read: bool,
    finite_unsupported: bool,
    delay_return: bool,
    run_gate: Option<(mpsc::Sender<u32>, mpsc::Receiver<()>)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WindowFault {
    ReadBefore,
    WriteBefore,
    WriteAfter,
    ReadAfter,
    IgnoreWrite,
    ChangeOtherBit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DataDebugFault {
    ControlRead,
    ExtensionRead,
    AddressRead(u32),
    PendingRead,
    PendingWriteBefore,
    PendingWriteAfter,
}

struct Fault {
    operation: &'static str,
    remaining: usize,
    persistent: bool,
}

struct Sdk {
    live: bool,
    next_id: u32,
    cpus: BTreeMap<u32, Cpu>,
    trace: Vec<String>,
    wrong_owner: usize,
    premature_vm_destroy: usize,
    fail_capability: bool,
    fail_cpu_destroy: bool,
    clock_history: Vec<u64>,
    fail_msr_enable: Option<u32>,
    fail_msr_read: Option<u32>,
    fail_msr_write: Option<u32>,
    msr_read_xor: u64,
    tsc: u64,
    clock_sample_probe: Option<Arc<rax::vm::timing::TimingContext>>,
    clock_sample_window: Option<(u64, u64)>,
    fault: Option<Fault>,
    next_fault: Option<Fault>,
    failure_clock_advance: u64,
    initial_mxcsr_mask: u32,
    timer_visible: bool,
    initial_timer: bool,
    client_timer_control: bool,
    zero_length_event: bool,
}

impl Sdk {
    const fn new() -> Self {
        Self {
            live: false,
            next_id: 0,
            cpus: BTreeMap::new(),
            trace: Vec::new(),
            wrong_owner: 0,
            premature_vm_destroy: 0,
            fail_capability: false,
            fail_cpu_destroy: false,
            clock_history: Vec::new(),
            fail_msr_enable: None,
            fail_msr_read: None,
            fail_msr_write: None,
            msr_read_xor: 0,
            tsc: 1_000_000,
            clock_sample_probe: None,
            clock_sample_window: None,
            fault: None,
            next_fault: None,
            failure_clock_advance: 0,
            initial_mxcsr_mask: 0xffff,
            timer_visible: true,
            initial_timer: false,
            client_timer_control: true,
            zero_length_event: false,
        }
    }
    fn fail_after(&mut self, operation: &str) -> bool {
        let Some(fault) = &mut self.fault else {
            return false;
        };
        if fault.operation != operation {
            return false;
        }
        if fault.remaining > 1 {
            fault.remaining -= 1;
            return false;
        }
        if !fault.persistent {
            self.fault = self.next_fault.take();
        }
        self.tsc = self.tsc.wrapping_add(self.failure_clock_advance);
        true
    }
    fn cpu(&mut self, id: u32, operation: &str) -> Result<&mut Cpu, i32> {
        let current = thread::current().id();
        let Some(cpu) = self.cpus.get(&id) else {
            return Err(-1);
        };
        if cpu.owner != current {
            self.wrong_owner += 1;
            self.trace.push(format!("wrong-owner:{id}:{operation}"));
            return Err(-1);
        }
        self.trace.push(format!("{operation}:{id}"));
        self.clock_history
            .push(rax::vm::timing::instruction_count());
        self.cpus.get_mut(&id).ok_or(-1)
    }
}

fn access(id: u32, operation: &str, action: impl FnOnce(&mut Cpu)) -> i32 {
    let Ok(mut sdk) = SDK.lock() else { return -1 };
    match sdk.cpu(id, operation) {
        Ok(cpu) => {
            action(cpu);
            if sdk.fail_after(operation) { -1 } else { 0 }
        }
        Err(error) => error,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn hv_vm_create(_: u64) -> i32 {
    let Ok(mut sdk) = SDK.lock() else { return -1 };
    if sdk.live {
        return -1;
    }
    sdk.live = true;
    sdk.trace.push("vm-create".into());
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn hv_vm_destroy() -> i32 {
    let Ok(mut sdk) = SDK.lock() else { return -1 };
    if !sdk.cpus.is_empty() {
        sdk.premature_vm_destroy += 1;
        sdk.trace.push("vm-destroy-before-cpus".into());
        return -1;
    }
    sdk.live = false;
    sdk.trace.push("vm-destroy".into());
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hv_vcpu_create(output: *mut u32, _: u64) -> i32 {
    if output.is_null() {
        return -1;
    }
    let Ok(mut sdk) = SDK.lock() else { return -1 };
    if !sdk.live {
        return -1;
    }
    let id = sdk.next_id;
    sdk.next_id += 1;
    let timer_visible = sdk.timer_visible;
    let initial_timer = sdk.initial_timer;
    let initial_mxcsr_mask = sdk.initial_mxcsr_mask;
    sdk.cpus.insert(
        id,
        Cpu {
            owner: thread::current().id(),
            registers: BTreeMap::new(),
            vmcs: if initial_timer && timer_visible {
                BTreeMap::from([(0x4000, 1 << 6)])
            } else {
                BTreeMap::new()
            },
            msrs: native_msr::NATIVE
                .into_iter()
                .map(|msr| (msr, 0xa5a5_5a5a_1234_5678))
                .collect(),
            native_msrs: BTreeSet::new(),
            exits: VecDeque::new(),
            fpstate: initial_fpstate(initial_mxcsr_mask),
            tsc_offset: 0,
            deadlines: Vec::new(),
            raw_entries: 0,
            pin_writes: 0,
            window_exits: 0,
            consecutive_windows: 0,
            auto_ack_window: false,
            brief_irq_window: false,
            iret_before_exit: false,
            nmi_window_exits: 0,
            window_control_reads: 0,
            window_control_writes: Vec::new(),
            window_fault: None,
            data_debug_fault: None,
            timer_visible,
            delay_tpr_read: false,
            finite_unsupported: false,
            delay_return: false,
            run_gate: None,
        },
    );
    sdk.trace.push(format!("cpu-create:{id}"));
    // SAFETY: the product supplied one live SDK output word; no pointer escapes.
    unsafe { output.write(id) };
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn hv_vcpu_destroy(id: u32) -> i32 {
    let Ok(mut sdk) = SDK.lock() else { return -1 };
    if sdk.cpu(id, "cpu-destroy").is_err() {
        return -1;
    }
    if sdk.fail_cpu_destroy {
        return -1;
    }
    sdk.cpus.remove(&id);
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn hv_vm_map(_: *mut c_void, _: u64, _: usize, _: u64) -> i32 {
    0
}
#[unsafe(no_mangle)]
pub extern "C" fn hv_vm_unmap(_: u64, _: usize) -> i32 {
    0
}
#[unsafe(no_mangle)]
pub extern "C" fn hv_vm_protect(_: u64, _: usize, _: u64) -> i32 {
    0
}
#[unsafe(no_mangle)]
pub extern "C" fn hv_vm_sync_tsc(_: u64) -> i32 {
    0
}
#[unsafe(no_mangle)]
pub extern "C" fn hv_vcpu_flush(id: u32) -> i32 {
    access(id, "flush", |_| {})
}
#[unsafe(no_mangle)]
pub extern "C" fn hv_vcpu_invalidate_tlb(id: u32) -> i32 {
    access(id, "invalidate", |_| {})
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hv_vcpu_interrupt(_: *mut u32, _: u32) -> i32 {
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hv_vmx_read_capability(field: u32, output: *mut u64) -> i32 {
    if output.is_null() {
        return -1;
    }
    let Ok(sdk) = SDK.lock() else { return -1 };
    if sdk.fail_capability {
        return -1;
    }
    let value = if field == 10 {
        (1 << 6) | (u64::from(sdk.zero_length_event) << 30)
    } else {
        u64::from(if field == 0 && !sdk.client_timer_control {
            u32::MAX & !(1 << 6)
        } else {
            u32::MAX
        }) << 32
    };
    // SAFETY: checked live SDK output pointer, synchronous exclusive write.
    unsafe { output.write(value) };
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hv_vcpu_read_register(id: u32, register: u32, output: *mut u64) -> i32 {
    if output.is_null() {
        return -1;
    }
    let mut rejected = false;
    let result = access(id, "read-register", |cpu| {
        if cpu.data_debug_fault == Some(DataDebugFault::AddressRead(register)) {
            rejected = true;
            return;
        }
        if register == 49 && std::mem::take(&mut cpu.delay_tpr_read) {
            std::thread::sleep(std::time::Duration::from_millis(30));
        }
        let value = cpu
            .registers
            .get(&register)
            .copied()
            .unwrap_or(if register == 17 { 2 } else { 0 });
        // SAFETY: checked SDK output word; access returns before its lifetime ends.
        unsafe { output.write(value) };
    });
    if rejected { -1 } else { result }
}

#[unsafe(no_mangle)]
pub extern "C" fn hv_vcpu_write_register(id: u32, register: u32, value: u64) -> i32 {
    access(id, "write-register", |cpu| {
        cpu.registers.insert(register, value);
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hv_vmx_vcpu_read_vmcs(id: u32, field: u32, output: *mut u64) -> i32 {
    if output.is_null() {
        return -1;
    }
    // Actual Intel SDK sweep: these fields are private to the hypervisor.
    if matches!(field, 0x2800 | 0x2804 | 0x2808 | 0x4828) {
        return 0xfae9_4003u32 as i32;
    }
    let mut rejected = false;
    let result = access(id, "read-vmcs", |cpu| {
        if matches!(
            (field, cpu.data_debug_fault),
            (0x681a, Some(DataDebugFault::ControlRead))
                | (0x6804, Some(DataDebugFault::ExtensionRead))
                | (0x6822, Some(DataDebugFault::PendingRead))
        ) {
            rejected = true;
            return;
        }
        if field == 0x4002 && cpu.window_exits != 0 {
            cpu.window_control_reads += 1;
            rejected = matches!(
                (cpu.window_fault, cpu.window_control_reads),
                (Some(WindowFault::ReadBefore), 1) | (Some(WindowFault::ReadAfter), 2)
            );
            if rejected {
                return;
            }
        }
        let value = cpu.vmcs.get(&field).copied().unwrap_or(match field {
            0x2806 => 1 << 10,
            0x4816 => 0x209b,
            0x440c => 1,
            _ => 0,
        });
        // SAFETY: checked SDK output word; the substitute retains no pointer.
        unsafe { output.write(value) };
    });
    if rejected { -1 } else { result }
}

#[unsafe(no_mangle)]
pub extern "C" fn hv_vmx_vcpu_write_vmcs(id: u32, field: u32, value: u64) -> i32 {
    if matches!(field, 0x2800 | 0x2804 | 0x2808 | 0x4828) {
        return 0xfae9_4003u32 as i32;
    }
    let mut rejected = false;
    let result = access(id, "write-vmcs", |cpu| {
        if field == 0x6822 && cpu.data_debug_fault == Some(DataDebugFault::PendingWriteBefore) {
            rejected = true;
            return;
        }
        if field == 0x4002 && cpu.window_exits != 0 {
            cpu.window_control_writes.push(value);
            if cpu.window_fault == Some(WindowFault::WriteBefore) {
                rejected = true;
                return;
            }
            if cpu.window_fault == Some(WindowFault::IgnoreWrite) {
                return;
            }
        }
        let value = if field == 0x4000 {
            cpu.pin_writes += 1;
            // The model lets the SDK retain its host timer independently of
            // client policy writes. Both visible and hidden modes are tested.
            (value & !(1 << 6)) | (cpu.vmcs.get(&field).copied().unwrap_or(0) & (1 << 6))
        } else {
            value
        };
        cpu.vmcs.insert(field, value);
        if field == 0x6822 && cpu.data_debug_fault == Some(DataDebugFault::PendingWriteAfter) {
            rejected = true;
        }
        if field == 0x4002 && cpu.window_exits != 0 {
            if cpu.window_fault == Some(WindowFault::ChangeOtherBit) {
                *cpu.vmcs.get_mut(&field).unwrap() ^= 1 << 27;
            }
            rejected = cpu.window_fault == Some(WindowFault::WriteAfter);
        }
    });
    if rejected { -1 } else { result }
}

#[unsafe(no_mangle)]
pub extern "C" fn hv_vcpu_run(id: u32) -> i32 {
    access(id, "run", |cpu| {
        cpu.raw_entries += 1;
        let reason = cpu.exits.pop_front().unwrap_or(12);
        cpu.vmcs.insert(0x4402, u64::from(reason));
        model_event_slot_after_exit(cpu, reason);
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn hv_vcpu_run_until(id: u32, deadline: u64) -> i32 {
    let mut unsupported = false;
    let mut window_budget_exhausted = false;
    let mut run_gate = None;
    let result = access(id, "run", |cpu| {
        run_gate = cpu.run_gate.take();
        cpu.deadlines.push(deadline);
        if deadline != u64::MAX && cpu.finite_unsupported {
            unsupported = true;
            return;
        }
        let control = cpu.vmcs.entry(0x4000).or_default();
        if deadline != u64::MAX && cpu.timer_visible {
            *control |= 1 << 6;
        } else {
            *control &= !(1 << 6);
        }
        // Model a guest that opens a window after STI and its shadow, then
        // closes it before the next ordinary exit. Only window exiting can
        // expose that intermediate interruptible boundary to the caller.
        if std::mem::take(&mut cpu.brief_irq_window)
            && cpu.vmcs.get(&0x4002).copied().unwrap_or(0) & 4 != 0
        {
            *cpu.registers.entry(1).or_default() |= 0x200;
            *cpu.vmcs.entry(0x4824).or_default() &= !3;
        }
        // Intel SDM Vol.3C Table26-6: window exits occur before an instruction
        // when primary bit2, RFLAGS.IF and the STI/MOV-SS blocking state admit.
        let window = cpu.vmcs.get(&0x4002).copied().unwrap_or(0) & 4 != 0
            && cpu.registers.get(&1).copied().unwrap_or(0) & 0x200 != 0
            && cpu.vmcs.get(&0x4824).copied().unwrap_or(0) & 3 == 0;
        let virtual_nmis = cpu.vmcs.get(&0x4000).copied().unwrap_or(0) & (1 << 5) != 0;
        let failed_entry = cpu
            .exits
            .front()
            .is_some_and(|reason| reason & (1 << 31) != 0);
        if virtual_nmis && !failed_entry {
            if cpu.vmcs.get(&0x4016) == Some(&0x8000_0202) {
                *cpu.vmcs.entry(0x4824).or_default() |= 8;
            }
            if std::mem::take(&mut cpu.iret_before_exit) {
                *cpu.vmcs.entry(0x4824).or_default() &= !8;
            }
        }
        let nmi_window = virtual_nmis
            && !failed_entry
            && cpu.vmcs.get(&0x4002).copied().unwrap_or(0) & (1 << 22) != 0
            && cpu.vmcs.get(&0x4824).copied().unwrap_or(0) & 11 == 0;
        let reason = if nmi_window {
            if cpu.consecutive_windows == 4 {
                window_budget_exhausted = true;
                return;
            }
            cpu.nmi_window_exits += 1;
            cpu.consecutive_windows += 1;
            8
        } else if window {
            // Bound a defective backend's consecutive reentries. Legitimate
            // independent window notifications have no cumulative limit.
            if cpu.consecutive_windows == 4 {
                window_budget_exhausted = true;
                return;
            }
            cpu.window_exits += 1;
            cpu.consecutive_windows += 1;
            if cpu.auto_ack_window {
                *cpu.vmcs.get_mut(&0x4002).unwrap() &= !4;
            }
            7
        } else {
            cpu.consecutive_windows = 0;
            cpu.exits
                .pop_front()
                .unwrap_or(if deadline == u64::MAX { 12 } else { 52 })
        };
        cpu.vmcs.insert(0x4402, u64::from(reason));
        model_event_slot_after_exit(cpu, reason);
        if std::mem::take(&mut cpu.delay_return) {
            std::thread::sleep(std::time::Duration::from_millis(30));
        }
    });
    // Wait outside the model's register lock so independent owners can enter
    // the SDK and announce their arrival before any gate is released.
    if let Some((entered, release)) = run_gate
        && (entered.send(id).is_err()
            || release
                .recv_timeout(std::time::Duration::from_secs(5))
                .is_err())
    {
        return -1;
    }
    if result == 0 && window_budget_exhausted {
        -1
    } else if result == 0 && unsupported {
        0xfae9_400fu32 as i32
    } else {
        result
    }
}
// SDM Vol.3C29.2 normal VM exits clear the entry-event valid bit.
// Section28.8 failed entries preserve it. The model does not execute a guest
// instruction or implement general delivery/vectoring semantics.
fn model_event_slot_after_exit(cpu: &mut Cpu, reason: u32) {
    if reason & (1 << 31) == 0 {
        *cpu.vmcs.entry(0x4016).or_default() &= !(1 << 31);
    }
}

fn initial_fpstate(mxcsr_mask: u32) -> Vec<u8> {
    // The model follows the executing host's CPUID layout used by production.
    // SAFETY: CPUID has no memory preconditions on this Intel test target.
    let size = unsafe { std::arch::x86_64::__cpuid_count(0x0d, 0).ecx } as usize;
    let mut image = vec![0; size.max(576)];
    image[0..2].copy_from_slice(&0x037fu16.to_le_bytes());
    image[24..28].copy_from_slice(&0x1f80u32.to_le_bytes());
    image[28..32].copy_from_slice(&mxcsr_mask.to_le_bytes());
    image[512..520].copy_from_slice(&3u64.to_le_bytes());
    image
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hv_vcpu_read_fpstate(id: u32, buffer: *mut c_void, size: usize) -> i32 {
    if buffer.is_null() || buffer as usize % 64 != 0 {
        return -1;
    }
    let Ok(mut sdk) = SDK.lock() else { return -1 };
    let Ok(cpu) = sdk.cpu(id, "fp-read") else {
        return -1;
    };
    if size != cpu.fpstate.len() {
        return -1;
    }
    // SAFETY: the production caller supplies an aligned writable image of size.
    unsafe { std::ptr::copy_nonoverlapping(cpu.fpstate.as_ptr(), buffer.cast::<u8>(), size) };
    0
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hv_vcpu_write_fpstate(id: u32, buffer: *mut c_void, size: usize) -> i32 {
    if buffer.is_null() || buffer as usize % 64 != 0 {
        return -1;
    }
    let Ok(mut sdk) = SDK.lock() else { return -1 };
    let Ok(cpu) = sdk.cpu(id, "fp-write") else {
        return -1;
    };
    if size != cpu.fpstate.len() {
        return -1;
    }
    // SAFETY: the production caller supplies an aligned readable image of size.
    unsafe { std::ptr::copy_nonoverlapping(buffer.cast::<u8>(), cpu.fpstate.as_mut_ptr(), size) };
    if sdk.fail_after("fp-write") { -1 } else { 0 }
}
#[unsafe(no_mangle)]
pub extern "C" fn hv_tsc_clock() -> u64 {
    let (tsc, probe) = match SDK.lock() {
        Ok(mut sdk) => (sdk.tsc, sdk.clock_sample_probe.take()),
        Err(_) => return 0,
    };
    if let Some(clock) = probe {
        let before = clock.elapsed_nanos();
        std::thread::sleep(std::time::Duration::from_millis(150));
        let after = clock.elapsed_nanos();
        if let Ok(mut sdk) = SDK.lock() {
            sdk.clock_sample_window = Some((before, after));
        }
    }
    tsc
}
#[unsafe(no_mangle)]
pub extern "C" fn hv_vcpu_set_tsc_relative(id: u32, offset: i64) -> i32 {
    access(id, "set-tsc-relative", |cpu| cpu.tsc_offset = offset)
}

fn fixture() -> (Box<dyn rax::backend::Vm>, GuestMemoryWrapper) {
    fixture_with_ioapic(Arc::new(Mutex::new(rax::devices::ioapic::IoApic::new())))
}

fn fixture_with_ioapic(
    ioapic: Arc<Mutex<rax::devices::ioapic::IoApic>>,
) -> (Box<dyn rax::backend::Vm>, GuestMemoryWrapper) {
    std::hint::black_box(hv_tsc_clock as extern "C" fn() -> u64);
    std::hint::black_box(hv_vcpu_set_tsc_relative as extern "C" fn(u32, i64) -> i32);
    *SDK.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Sdk::new();
    SDK.clear_poison();
    let backend = HvfBackend::new().unwrap();
    let vm = backend.create_vm().unwrap();
    vm.bind_software_ioapic(ioapic).unwrap();
    let memory = GuestMemoryWrapper::new(0x4000).unwrap();
    vm.as_any()
        .downcast_ref::<HvfVm>()
        .unwrap()
        .register_memory(&memory)
        .unwrap();
    (vm, memory)
}

#[test]
fn moving_public_vcpu_between_callers_preserves_sdk_thread_ownership() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (vm, memory) = fixture();
    let cpu = vm
        .create_vcpu(0, Arc::new(memory.memory().clone()))
        .unwrap();
    let cpu = thread::spawn(move || {
        let state = cpu.get_state();
        assert!(state.is_ok(), "moved vCPU SDK access: {state:?}");
        cpu
    })
    .join()
    .unwrap();
    thread::spawn(move || drop(cpu)).join().unwrap();
    let (wrong_owner, empty) = {
        let sdk = SDK.lock().unwrap();
        (sdk.wrong_owner, sdk.cpus.is_empty())
    };
    assert_eq!(wrong_owner, 0);
    assert!(empty);
    drop(vm);
}

#[test]
fn dropping_vm_wrapper_retains_native_vm_until_all_cpu_owners_finish() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (vm, memory) = fixture();
    let cpu = vm
        .create_vcpu(0, Arc::new(memory.memory().clone()))
        .unwrap();
    drop(vm);
    let (premature, live) = {
        let sdk = SDK.lock().unwrap();
        (sdk.premature_vm_destroy, sdk.live)
    };
    assert_eq!(premature, 0);
    assert!(live);
    drop(cpu);
    let sdk = SDK.lock().unwrap();
    assert!(sdk.cpus.is_empty());
    assert!(!sdk.live);
    assert_eq!(sdk.trace.last().unwrap(), "vm-destroy");
}

#[test]
fn multiple_cpu_owners_execute_and_destroy_independently() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (vm, memory) = fixture();
    let mut cpus = Vec::new();
    for id in 0..4 {
        let mut cpu = vm
            .create_vcpu(id, Arc::new(memory.memory().clone()))
            .unwrap();
        assert_eq!(cpu.id(), id);
        let mut state = cpu.get_state().unwrap();
        if let rax::vm::vcpu::CpuState::X86_64(state) = &mut state {
            state.regs.rax = 0x100 + u64::from(id);
        }
        cpu.set_state(&state).unwrap();
        cpus.push(cpu);
    }
    let owners: Vec<_> = SDK
        .lock()
        .unwrap()
        .cpus
        .values()
        .map(|cpu| cpu.owner)
        .collect();
    for (index, owner) in owners.iter().enumerate() {
        assert!(!owners[..index].contains(owner));
    }
    drop(vm);
    for mut cpu in cpus {
        thread::spawn(move || {
            assert!(matches!(cpu.run().unwrap(), rax::vm::vcpu::VcpuExit::Hlt));
            let rax::vm::vcpu::CpuState::X86_64(state) = cpu.get_state().unwrap() else {
                panic!("wrong native architecture");
            };
            assert_eq!(state.regs.rax, 0x100 + u64::from(cpu.id()));
        })
        .join()
        .unwrap();
    }
    let sdk = SDK.lock().unwrap();
    assert!(sdk.cpus.is_empty());
    assert_eq!(sdk.wrong_owner, 0);
    assert_eq!(sdk.premature_vm_destroy, 0);
    assert!(!sdk.live);
}

#[test]
fn duplicate_id_rejects_before_sdk_creation_and_released_id_can_be_reused() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (vm, memory) = fixture();
    let cpu = vm
        .create_vcpu(7, Arc::new(memory.memory().clone()))
        .unwrap();
    let before = SDK.lock().unwrap().next_id;
    assert!(
        vm.create_vcpu(7, Arc::new(memory.memory().clone()))
            .is_err()
    );
    let after = SDK.lock().unwrap().next_id;
    assert_eq!(before, after);
    drop(cpu);
    let cpu = vm
        .create_vcpu(7, Arc::new(memory.memory().clone()))
        .unwrap();
    assert_eq!(cpu.id(), 7);
    drop(cpu);
    drop(vm);
}

#[test]
fn failed_initialization_destroys_the_handle_on_owner_and_releases_the_slot() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (vm, memory) = fixture();
    SDK.lock().unwrap().fail_capability = true;
    assert!(
        vm.create_vcpu(3, Arc::new(memory.memory().clone()))
            .is_err()
    );
    let empty = SDK.lock().unwrap().cpus.is_empty();
    assert!(empty);
    SDK.lock().unwrap().fail_capability = false;
    let cpu = vm
        .create_vcpu(3, Arc::new(memory.memory().clone()))
        .unwrap();
    drop(cpu);
    drop(vm);
    let sdk = SDK.lock().unwrap();
    assert_eq!(sdk.wrong_owner, 0);
    assert!(!sdk.live);
}

#[test]
fn failed_owner_teardown_fences_peer_execution_and_new_creation() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (vm, memory) = fixture();
    let cpu = vm
        .create_vcpu(0, Arc::new(memory.memory().clone()))
        .unwrap();
    let mut peer = vm
        .create_vcpu(1, Arc::new(memory.memory().clone()))
        .unwrap();
    SDK.lock().unwrap().fail_cpu_destroy = true;
    drop(cpu);
    SDK.lock().unwrap().fail_cpu_destroy = false;
    let calls = SDK.lock().unwrap().trace.len();
    assert!(peer.run().is_err());
    assert!(peer.get_state().is_err());
    assert!(
        vm.create_vcpu(2, Arc::new(memory.memory().clone()))
            .is_err()
    );
    let after = SDK.lock().unwrap().trace.len();
    assert_eq!(calls, after);
    drop(peer);
    drop(vm);
}

#[test]
fn owner_requests_bind_each_callers_clock_and_restore_unbound_state() {
    use rax::vm::timing::{ClockMode, TimingContext};
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (vm, memory) = fixture();
    let cpu = vm
        .create_vcpu(0, Arc::new(memory.memory().clone()))
        .unwrap();
    let first = Arc::new(TimingContext::with_mode(ClockMode::Retired));
    let second = Arc::new(TimingContext::with_mode(ClockMode::Retired));
    let observe = |expected: u64| {
        SDK.lock().unwrap().clock_history.clear();
        cpu.get_state().unwrap();
        let history = SDK.lock().unwrap().clock_history.clone();
        assert!(!history.is_empty());
        assert!(
            history.iter().all(|&actual| actual == expected),
            "{history:?}"
        );
    };
    {
        let _first = first.enter();
        for _ in 0..3 {
            rax::vm::timing::tick();
        }
        observe(3);
        {
            let _second = second.enter();
            for _ in 0..7 {
                rax::vm::timing::tick();
            }
            observe(7);
        }
        observe(3);
    }
    observe(rax::vm::timing::instruction_count());
    drop(cpu);
    drop(vm);
}

#[test]
fn held_checkpoint_boundary_captures_and_restores_without_recursive_locking() {
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};
    const CHILD: &str = "RAX_HVF_OWNER_BOUNDARY_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let (vm, memory) = fixture();
        let mut cpu = vm
            .create_vcpu(0, Arc::new(memory.memory().clone()))
            .unwrap();
        let mut initial = cpu.get_state().unwrap();
        if let rax::vm::vcpu::CpuState::X86_64(state) = &mut initial {
            state.regs.rax = 42;
            state.sregs.star = 0x0023_0010_0000_0000;
            state.sregs.lstar = 0xffff_8000_0000_1234;
            state.sregs.cstar = 0xffff_8000_0000_5678;
            state.sregs.fmask = 0x0004_7700;
        }
        cpu.set_state(&initial).unwrap();
        let boundary = vm.checkpoint_boundary().unwrap();
        let (saved, context) = cpu.capture_checkpoint_record(&boundary, None).unwrap();
        let calls = SDK.lock().unwrap().trace.len();
        assert!(
            cpu.capture_checkpoint_record(&rax::backend::CheckpointBoundary::empty(), None)
                .is_err()
        );
        assert_eq!(SDK.lock().unwrap().trace.len(), calls);
        drop(boundary);
        if let rax::vm::vcpu::CpuState::X86_64(state) = &mut initial {
            state.regs.rax = 99;
            state.sregs.star = 0;
            state.sregs.lstar = 0;
            state.sregs.cstar = 0;
            state.sregs.fmask = 0;
        }
        cpu.set_state(&initial).unwrap();
        let boundary = vm.checkpoint_boundary().unwrap();
        cpu.restore_checkpoint_record(&boundary, &saved.state, &saved.emulator, context.as_ref())
            .unwrap();
        let (restored, _) = cpu.capture_checkpoint_record(&boundary, None).unwrap();
        let rax::vm::vcpu::CpuState::X86_64(state) = restored.state else {
            panic!("wrong architecture")
        };
        assert_eq!(state.regs.rax, 42);
        assert_eq!(state.sregs.star, 0x0023_0010_0000_0000);
        assert_eq!(state.sregs.lstar, 0xffff_8000_0000_1234);
        assert_eq!(state.sregs.cstar, 0xffff_8000_0000_5678);
        assert_eq!(state.sregs.fmask, 0x0004_7700);
        drop(boundary);
        drop(cpu);
        drop(vm);
        return;
    }
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "held_checkpoint_boundary_captures_and_restores_without_recursive_locking",
            "--test-threads=1",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut expired = false;
    while child.try_wait().unwrap().is_none() {
        if Instant::now() >= deadline {
            // This is only the explicitly spawned test child, never a guest
            // or an unrelated compiler/runtime process.
            child.kill().unwrap();
            expired = true;
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    let output = child.wait_with_output().unwrap();
    assert!(
        !expired && output.status.success(),
        "checkpoint child: {:?}\n{}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
