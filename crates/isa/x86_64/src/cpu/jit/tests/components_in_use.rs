//! XGETBV with ECX = 1, which reports the enabled state components in use.
//!
//! The expected results are those of Intel SDM Vol. 1, 13.6 and, for R16 to R31,
//! of Intel APX specification 7.0, 3.1.4. A component is in use if its state is
//! not the initial one. Native code can have the registers in the host, in the
//! state of the region or in the CPU.

use vm_memory::{Bytes, GuestAddress};

use super::super::profile::InsnClass;
use super::census::differential::differences;
use super::census::machine::{Machine, Mode};
use crate::cpu::X86_64Vcpu;

const X87: u64 = 1 << 0;
const SSE: u64 = 1 << 1;
const AVX: u64 = 1 << 2;
const OPMASK: u64 = 1 << 5;
const ZMM_HI256: u64 = 1 << 6;
const HI16_ZMM: u64 = 1 << 7;
const PKRU: u64 = 1 << 9;
const APX: u64 = 1 << 19;
const ALL: u64 = X87 | SSE | AVX | OPMASK | ZMM_HI256 | HI16_ZMM | PKRU | APX;

const MXCSR_RESET: u32 = 0x1F80;
/// The reset value with the precision flag.
const MXCSR_CHANGED: u32 = 0x1FA0;

const CLC: &[u8] = &[0xF8];
const XGETBV: [u8; 3] = [0x0F, 0x01, 0xD0];
const HLT: u8 = 0xF4;

/// An instruction in front of XGETBV with the components that it puts in use.
type Lead = (&'static [u8], u64);

/// Leads of every mode.
const LEADS: [Lead; 5] = [
    (CLC, 0),
    (&[0x66, 0x0F, 0x76, 0xED], SSE), // pcmpeqd xmm5, xmm5
    (&[0xD9, 0xE8], X87),             // fld1
    (&[0x0F, 0xEF, 0xC0], X87),       // pxor mm0, mm0
    (&[0x0F, 0xAE, 0x13], SSE),       // ldmxcsr [rbx], in 16-bit code [bp+di]
];

/// Leads that real-address mode does not have.
const VEX_LEADS: [Lead; 3] = [
    (&[0xC5, 0xD5, 0x76, 0xED], SSE | AVX), // vpcmpeqd ymm5, ymm5, ymm5
    (&[0xC5, 0xE4, 0x46, 0xDB], OPMASK),    // kxnorw k3, k3, k3
    (
        // vpternlogd zmm5, zmm5, zmm5, 0xff
        &[0x62, 0xF3, 0x55, 0x48, 0x25, 0xED, 0xFF],
        SSE | AVX | ZMM_HI256,
    ),
];

/// Leads that only 64-bit code has.
const LONG_LEADS: [Lead; 2] = [
    // vpternlogd zmm21, zmm21, zmm21, 0xff
    (&[0x62, 0xA3, 0x55, 0x40, 0x25, 0xED, 0xFF], HI16_ZMM),
    (&[0xD5, 0x11, 0xBF, 1, 0, 0, 0], APX), // mov r31d, 1
];

/// A change of the initial state, and the components that are in use because of
/// it in 64-bit and in other code.
struct Change {
    name: &'static str,
    in_long_mode: u64,
    otherwise: u64,
    apply: fn(&mut X86_64Vcpu),
}

const fn change(
    name: &'static str,
    in_long_mode: u64,
    otherwise: u64,
    apply: fn(&mut X86_64Vcpu),
) -> Change {
    Change {
        name,
        in_long_mode,
        otherwise,
        apply,
    }
}

const CHANGES: [Change; 21] = [
    change("none", 0, 0, |_| {}),
    change("FCW", X87, X87, |cpu| cpu.fpu.control_word = 0x027F),
    change("FSW", X87, X87, |cpu| cpu.fpu.status_word = 1 << 8),
    change("FTW", X87, X87, |cpu| cpu.fpu.tag_word = 0x3FFF),
    change("FIP", X87, X87, |cpu| cpu.fpu.instr_ptr = 1),
    change("an empty x87 register", X87, X87, |cpu| {
        cpu.fpu.st[6][8] = 1
    }),
    change("XMM0", SSE, SSE, |cpu| cpu.regs.xmm[0][0] = 1),
    change("XMM7", SSE, SSE, |cpu| cpu.regs.xmm[7][1] = 1 << 63),
    change("XMM8", SSE, 0, |cpu| cpu.regs.xmm[8][0] = 1),
    change("MXCSR", SSE, SSE, |cpu| cpu.mxcsr = MXCSR_CHANGED),
    change("YMM7", AVX, AVX, |cpu| cpu.regs.ymm_high[7][1] = 1),
    change("YMM15", AVX, 0, |cpu| cpu.regs.ymm_high[15][0] = 1),
    change("K0", OPMASK, OPMASK, |cpu| cpu.regs.k[0] = 1),
    change("K7", OPMASK, OPMASK, |cpu| cpu.regs.k[7] = 1 << 63),
    change("ZMM0", ZMM_HI256, ZMM_HI256, |cpu| {
        cpu.regs.zmm_high[0][3] = 1
    }),
    change("ZMM9", ZMM_HI256, 0, |cpu| cpu.regs.zmm_high[9][0] = 1),
    change("ZMM16", HI16_ZMM, 0, |cpu| cpu.regs.zmm_ext[0][0] = 1),
    change("ZMM31", HI16_ZMM, 0, |cpu| cpu.regs.zmm_ext[15][7] = 1),
    change("PKRU", PKRU, PKRU, |cpu| cpu.pkru = 1 << 31),
    change("R16", APX, APX, |cpu| cpu.regs.r16 = 1),
    change("a selected component", AVX, AVX, |cpu| {
        cpu.set_xgetbv1_value(AVX)
    }),
];

/// Give every component its initial state, and make XGETBV report all of them
/// that `enabled` has.
fn initialize(machine: &mut Machine, enabled: u64) {
    let cpu = &mut machine.cpu;
    let regs = &mut cpu.regs;
    regs.xmm = [[0; 2]; 16];
    regs.ymm_high = [[0; 2]; 16];
    regs.zmm_high = [[0; 4]; 16];
    regs.zmm_ext = [[0; 8]; 16];
    regs.k = [0; 8];
    for register in [&mut regs.r16, &mut regs.r17, &mut regs.r18, &mut regs.r31] {
        *register = 0;
    }
    regs.rcx = if machine.mode == Mode::Long {
        0xFFFF_FFFF_0000_0001
    } else {
        1
    };
    regs.rflags |= 0x8D5;
    cpu.fpu = Default::default();
    cpu.mxcsr = MXCSR_RESET;
    cpu.pkru = 0;
    cpu.xcr0 = enabled;
    cpu.set_xgetbv1_value(0);
}

/// Run `lead` and XGETBV natively and in the interpreter.
fn compare(machines: &mut [Machine; 2], lead: Lead, change: &Change, enabled: u64) {
    let [native, direct] = machines;
    let mode = native.mode;
    let code = [lead.0, &XGETBV, &[HLT]].concat();
    let name = format!(
        "{} {:02x?} {} XCR0={enabled:#x}",
        mode.name(),
        lead.0,
        change.name
    );
    let mut start = 0;
    for machine in [&mut *native, &mut *direct] {
        start = machine.load(&code);
        initialize(machine, enabled);
        (change.apply)(&mut machine.cpu);
        let regs = &machine.cpu.regs;
        let operand = if mode.is_16_bit() {
            (regs.rbp + regs.rdi) & 0xFFFF
        } else {
            regs.rbx
        };
        let operand = GuestAddress(operand);
        machine.memory.write_obj(MXCSR_CHANGED, operand).unwrap();
    }
    let pc = start + lead.0.len() as u64;
    let end = pc + XGETBV.len() as u64;

    let region = native
        .cpu
        .jit_compile_region_with_options(true, true, None)
        .unwrap()
        .unwrap_or_else(|| panic!("{name}: region"));
    if cfg!(target_arch = "x86_64") {
        let class = region.profile.class_at(pc);
        assert_eq!(class, Some(InsnClass::Native), "{name}");
    }
    // A verified run would leave the region in front of XGETBV, whose handler is
    // a function of the interpreter.
    #[cfg(target_arch = "aarch64")]
    {
        native.cpu.jit_host.verify = false;
    }
    native.cpu.jit_run_region(&region);
    for _ in 0..2 {
        assert!(matches!(direct.cpu.step(), Ok(None)), "{name}");
    }

    let of_change = if mode == Mode::Long {
        change.in_long_mode
    } else {
        change.otherwise
    };
    let expected = (of_change | lead.1) & enabled;
    for (machine, execution) in [(&*native, "native"), (&*direct, "interpreter")] {
        let regs = &machine.cpu.regs;
        assert_eq!(regs.rip, end, "{name}: {execution}");
        assert_eq!((regs.rax, regs.rdx), (expected, 0), "{name}: {execution}");
    }
    let found = differences(native, direct, 0, &[]);
    assert!(found.is_empty(), "{name}: {found:#?}");
}

#[test]
fn xgetbv_reports_the_components_in_use() {
    for mode in [
        Mode::Long,
        Mode::Protected32,
        Mode::Real16,
        Mode::Virtual8086,
    ] {
        let mut machines = [Machine::new(mode), Machine::new(mode)];
        let mut leads = LEADS.to_vec();
        if !mode.is_16_bit() {
            leads.extend(VEX_LEADS);
        }
        if mode == Mode::Long {
            leads.extend(LONG_LEADS);
        }
        for change in &CHANGES {
            for &lead in &leads {
                compare(&mut machines, lead, change, ALL);
            }
            for enabled in [X87, X87 | SSE | AVX] {
                compare(&mut machines, LEADS[0], change, enabled);
            }
        }
    }
}

/// A component can lose its use within the region.
#[test]
fn xgetbv_does_not_report_a_component_that_the_region_has_cleared() {
    let mut machines = [Machine::new(Mode::Long), Machine::new(Mode::Long)];
    let filled = change("ZMM5", 0, 0, |cpu| {
        cpu.regs.xmm[5] = [1; 2];
        cpu.regs.ymm_high[5] = [1; 2];
        cpu.regs.zmm_high[5] = [1; 4];
    });
    // VPXOR YMM5, YMM5, YMM5 clears the upper half of ZMM5 as well.
    compare(&mut machines, (&[0xC5, 0xD5, 0xEF, 0xED], 0), &filled, ALL);
}
