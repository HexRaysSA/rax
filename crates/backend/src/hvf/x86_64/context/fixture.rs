//! Synthetic Intel CPU record shared by codec and VM checkpoint tests.

use super::*;
use crate::checkpoint::xsave::Component;

/// Build a stopped CPU whose public projection matches its native registers.
pub fn context() -> Context {
    let layout = Layout {
        mask: 7,
        size: 832,
        components: vec![Component {
            bit: 2,
            size: 256,
            offset: 576,
            align64: false,
        }],
        mxcsr_mask: 0xffbf,
    };
    let mut fp = vec![0; 832];
    fp[..2].copy_from_slice(&0x037fu16.to_le_bytes());
    fp[24..28].copy_from_slice(&0x1f80u32.to_le_bytes());
    fp[512..520].copy_from_slice(&3u64.to_le_bytes());
    let profile = Profile {
        identity: Identity {
            maximum_basic: 0x0d,
            maximum_extended: 0x8000_0008,
            vendor: *b"GenuineIntel",
            brand: vec![b' '; 48],
        },
        host: vec![Cpuid {
            leaf: 0,
            subleaf: 0,
            words: [0x0d, 0, 0, 0],
        }],
        xsave: layout,
        capabilities: Capabilities {
            pin: 0xffff_ffff_0000_0000,
            primary: 0xffff_ffff_0000_0000,
            secondary: 0xffff_ffff_0000_0000,
            entry: 0xffff_ffff_0000_0000,
            misc: 0,
        },
        fields: vmcs_candidates(),
        controls: policy_fields()
            .into_iter()
            .map(|id| Register { id, value: 0 })
            .collect(),
        tsc_hz: None,
    };
    let mut context = Context {
        mmio_debug_complete: false,
        deadline: None,
        id: 0,
        registers: register_ids()
            .into_iter()
            .map(|id| Register {
                id,
                value: if id == R::HV_X86_XCR0 as u32 {
                    1
                } else if id == R::HV_X86_RFLAGS as u32 {
                    2
                } else {
                    0
                },
            })
            .collect(),
        vmcs: profile
            .fields
            .iter()
            .map(|&id| Register { id, value: 0 })
            .collect(),
        msrs: MSRS.iter().map(|&id| Register { id, value: 0 }).collect(),
        profile,
        public: X86_64CpuState {
            regs: Default::default(),
            sregs: Default::default(),
        },
        emulator: EmulatorState::default(),
        fp,
        tpr: 0,
        priority_failure: None,
        apic_base: 0xfee0_0900,
        halted: false,
        shutdown: false,
        anchor: 1000,
        guest_tsc: u64::MAX - 10,
        clock: ClockBinding {
            offset: -1011,
            pending: None,
            epoch: None,
        },
        port_input: Default::default(),
        mmio_input: Default::default(),
        request: None,
        output: None,
        output_failure: None,
        execution_failure: None,
        restore_failure: None,
        debug: DebugState {
            enabled: false,
            completed: false,
            failure: None,
        },
    };
    refresh(&mut context);
    context
}

/// Recompute the public projection after editing native registers.
pub(super) fn refresh(context: &mut Context) {
    let (public, emulator) = context.projection().unwrap();
    context.public = public;
    context.emulator = emulator;
}
