//! How a region treats every encoding of every revision. A packet either has
//! code in the region, or the region hands it to the vCPU and continues
//! behind it, or the packet leaves the instruction stream.
use super::encodings;
use super::samples::{self, Sample};
use super::*;
use crate::cpu::Service;
use crate::decode;
use crate::opcode::{self, opcode_min_version};
use rax_core::error::Error;
use rax_smir::lower::cross::hexagon::region::{Options, Region, System};
use std::collections::BTreeSet;

const REVISIONS: [(HexagonIsa, u16); 10] = [
    (HexagonIsa::V4, 4),
    (HexagonIsa::V5, 5),
    (HexagonIsa::V55, 55),
    (HexagonIsa::V60, 60),
    (HexagonIsa::V62, 62),
    (HexagonIsa::V65, 65),
    (HexagonIsa::V66, 66),
    (HexagonIsa::V67, 67),
    (HexagonIsa::V68, 68),
    (HexagonIsa::V69, 69),
];

/// Instructions outside of the generated opcode tables, with the first
/// revision that decodes them.
pub(super) const SYSTEM: [(&str, u32, u16); 72] = [
    ("Y2_swi", 0x6402_c000, 4),
    ("Y2_cswi", 0x6402_c020, 4),
    ("Y2_iassignw", 0x6402_c040, 4),
    ("Y2_ciad", 0x6402_c060, 4),
    ("Y4_siad", 0x6482_c060, 4),
    ("Y2_setprio", 0x6482_c120, 66),
    ("Y2_setimask", 0x6482_c100, 4),
    ("Y2_iassignr", 0x6662_c003, 4),
    ("Y2_getimask", 0x6602_c003, 4),
    ("Y2_tfrscrr", 0x6e82_c003, 4),
    ("Y4_tfrscpp", 0x6f02_c004, 4),
    ("Y2_tfrsrcr", 0x6702_c002, 4),
    ("Y4_tfrspcp", 0x6d02_c002, 4),
    ("Y2_crswap0", 0x6502_c000, 4),
    ("Y4_crswap1", 0x6522_c000, 4),
    ("Y4_crswap10", 0x6d82_c000, 4),
    ("G4_tfrgrcr", 0x6202_c002, 4),
    ("G4_tfrgpcp", 0x6302_c002, 4),
    ("G4_tfrgcrr", 0x6a22_c002, 4),
    ("G4_tfrgcpp", 0x6822_c002, 4),
    ("Y2_stop", 0x6460_c000, 4),
    ("Y2_start", 0x6462_c020, 4),
    ("Y4_nmi", 0x6462_c040, 4),
    ("Y2_wait", 0x6440_c000, 62),
    ("Y2_resume", 0x6442_c020, 4),
    ("Y5_l2gunlock", 0xa820_c800, 4),
    ("Y5_l2gclean", 0xa820_d000, 4),
    ("Y5_l2gcleaninv", 0xa820_d800, 4),
    ("Y6_l2gcleanpa", 0xa6a0_c200, 4),
    ("Y6_l2gcleaninvpa", 0xa6c0_c200, 4),
    ("Y4_l2locka", 0xa0e2_e001, 4),
    ("Y5_l2unlocka", 0xa662_c000, 4),
    ("L6_memcpy", 0x9202_c340, 66),
    ("L4_loadw_phys", 0x9202_e300, 4),
    ("Y2_ickill", 0x56c0_d000, 4),
    ("Y2_dckill", 0xa200_c000, 4),
    ("Y2_l2kill", 0xa820_c000, 4),
    ("Y2_dccleanidx", 0xa222_c000, 4),
    ("Y2_dcinvidx", 0xa242_c000, 4),
    ("Y2_dccleaninvidx", 0xa262_c000, 4),
    ("Y2_dctagw", 0xa402_c300, 4),
    ("Y2_dctagr", 0xa422_c003, 4),
    ("Y4_l2tagw", 0xa442_c300, 4),
    ("Y4_l2tagr", 0xa462_c003, 4),
    ("Y4_l2cleanidx", 0xa622_c000, 4),
    ("Y4_l2invidx", 0xa642_c000, 4),
    ("Y4_l2cleaninvidx", 0xa862_c000, 4),
    ("Y2_ictagr", 0x55e2_c003, 4),
    ("Y2_icdatar", 0x55a2_c003, 4),
    ("Y2_ictagw", 0x55c2_c300, 4),
    ("Y2_icdataw", 0x55c2_e300, 66),
    ("Y2_icinvidx", 0x56c2_c800, 4),
    ("Y2_tlbw", 0x6c02_c300, 4),
    ("Y2_tlbr", 0x6c42_c004, 4),
    ("Y2_tlbp", 0x6c82_c003, 4),
    ("Y5_tlbasidi", 0x6ca2_c000, 4),
    ("Y5_ctlbw", 0x6cc2_c303, 4),
    ("Y5_tlboc", 0x6ce2_c003, 4),
    ("Y2_tlblock", 0x6c20_c020, 4),
    ("Y2_tlbunlock", 0x6c20_c040, 4),
    ("Y2_k0lock", 0x6c20_c060, 4),
    ("Y2_k0unlock", 0x6c20_c080, 4),
    ("Y6_dmstart", 0xa602_c020, 68),
    ("Y6_dmlink", 0xa602_c340, 68),
    ("Y6_dmresume", 0xa602_c080, 68),
    ("Y6_dmwait", 0xa800_c023, 68),
    ("Y6_dmpoll", 0xa800_c043, 68),
    ("Y6_dmpause", 0xa800_c063, 68),
    ("Y4_trace", 0x6242_c000, 4),
    ("Y2_break", 0x6c20_c000, 4),
    ("J2_trap1", 0x5482_c000, 65),
    ("J2_rte", 0x57e0_c000, 4),
];

/// Packets that end the run. A breakpoint reports to the debugger, and STOP
/// and WAIT suspend the hardware thread.
const EXITS: [&str; 3] = ["Y2_break", "Y2_stop", "Y2_wait"];

/// Entries of [`SYSTEM`] with code in regions of a Monitor. They only change
/// registers. `HexagonVcpu::execute_service` has the others, and transfers of
/// G4 and later and to SYSCFG and PCYCLE.
pub(super) const NATIVE_SYSTEM: [&str; 27] = [
    "Y2_swi",
    "Y2_cswi",
    "Y2_iassignw",
    "Y2_ciad",
    "Y4_siad",
    "Y2_setprio",
    "Y2_setimask",
    "Y2_iassignr",
    "Y2_getimask",
    "Y2_tfrscrr",
    "Y4_tfrscpp",
    "Y2_tfrsrcr",
    "Y4_tfrspcp",
    "Y2_crswap0",
    "Y4_crswap1",
    "Y4_crswap10",
    "G4_tfrgrcr",
    "G4_tfrgpcp",
    "G4_tfrgcrr",
    "G4_tfrgcpp",
    "Y2_tlbr",
    "Y2_tlbp",
    "Y5_tlboc",
    "Y2_tlblock",
    "Y2_tlbunlock",
    "Y2_k0lock",
    "Y2_k0unlock",
];
/// Traps and returns from handlers, after which a region continues in another
/// mode.
const NATIVE_EVENTS: [&str; 2] = ["J2_trap1", "J2_rte"];

/// Packets of the user instruction set that `HexagonVcpu::execute_service`
/// executes between two parts of a region. New code of other processors
/// becomes visible there.
pub(super) const WITHOUT_CODE: [&str; 2] = ["Y2_icinva", "Y2_isync"];
/// The host gets this trap of a program without an operating system.
pub(super) const TRAP: &str = "J2_trap0";

/// Vector operations that run as loops over 64-bit cells instead of in the
/// SIMD registers of the host. Gathers and scatters compute their addresses in
/// these registers and then access one element after the other.
const LOOPS: [&str; 10] = [
    // Counters in the vector registers, indexed by the data.
    "V6_vhist",
    "V6_vhistq",
    "V6_vwhist128",
    "V6_vwhist128m",
    "V6_vwhist128q",
    "V6_vwhist128qm",
    "V6_vwhist256",
    "V6_vwhist256_sat",
    "V6_vwhist256q",
    "V6_vwhist256q_sat",
];

/// Packets of several instructions with the first revision that has them.
const PACKETS: [(&[u32], u16); 20] = [
    // { r1 = add(r2,r3) ; memw(r4+#0) = r1.new }
    (&[0xf302_4301, 0xa1a4_d200], 4),
    // { r1 = add(r2,r3) ; if (cmp.eq(r1.new,#0)) jump:t . }
    (&[0xf302_4301, 0x2402_e000], 4),
    // { p0 = cmp.eq(r2,r3) ; if (p0.new) r1 = add(r2,r3)
    //   if (p0.new) memw(r4+#0) = r5 }
    (&[0xf202_4300, 0xfb02_6301, 0x4284_c500], 4),
    // { memw(r4+#0) = r5 ; memw(r4+#4) = r6 } as a duplex
    (&[0xa045_0146], 4),
    // { r1 = memw(r4+#0) ; memw(r4+#4) = r6 } as a duplex
    (&[0x8041_0146], 4),
    // { r1 = memw(r4+#0) ; r2 = memw(r4+#8) } as a duplex
    (&[0x0041_0242], 4),
    // { if (p0) jump .+16 ; jump .+32 }
    (&[0x5c00_4008, 0x5800_c010], 4),
    // { p0 = cmp.eq(r2,#0) ; if (p0.new) jump:nt .+16 ; if (p1) jump .+32 }
    (&[0x1002_4008, 0x5c00_c110], 4),
    // { r1 = add(r1,#1) ; nop }:endloop0
    (&[0xb001_8021, 0x7f00_c000], 4),
    // { r1 = add(r1,#1) ; nop ; nop }:endloop1
    (&[0xb001_4021, 0x7f00_8000, 0x7f00_c000], 4),
    // { r1 = add(r1,#1) ; nop ; nop }:endloop01
    (&[0xb001_8021, 0x7f00_8000, 0x7f00_c000], 4),
    // { r1 = memw(r4+#0) ; r2 = add(r2,#1) ; memw(r0+#0) = r1 ; r3 = r4 }
    (&[0xb002_4022, 0x7064_4003, 0x8041_0001], 4),
    // { r1:0 = vaddw(r3:2,r5:4) ; r7:6 = mpy(r8,r9)
    //   r10 = memw(r11+r12<<#2) ; memw(r13++#4) = r14 }
    (&[0xe508_4906, 0xd302_44a0, 0x3a8b_6c0a, 0xab8d_ce08], 4),
    // { r1 = add(r2,r3) ; r4 = add(r5,r6) ; r7 = memw(r8+#0)
    //   r9 = memw(r10+#0) }
    (&[0xf302_4301, 0xf305_4604, 0x9188_4007, 0x918a_c009], 4),
    // { v0 = vmem(r0+#0) ; v1.w = vadd(v2.w,v3.w)
    //   v5:4.w = vmpy(v6.h,r7.h) ; vmem(r8+#0) = v1.new }
    (&[0x1947_4604, 0x1c43_4201, 0x2800_4000, 0x2828_c024], 60),
    // { v0.tmp = vmem(r0+#0) ; v1.w = vadd(v0.w,v3.w) }
    (&[0x1c43_4001, 0x2800_c040], 60),
    // { q0 = vcmp.gt(v0.w,v1.w) ; v2 = vmux(q1,v3,v4)
    //   if (q2) vmem(r0+#0) = v5 }
    (&[0x1f81_4018, 0x1ee4_6322, 0x2880_d005], 60),
    // { loop0(.+8,#4) ; r1 = r2 }
    (&[0x6900_4030, 0x7062_c001], 4),
    // { r31 = add(r31,#0) ; jumpr r30 }
    (&[0xb01f_401f, 0x529e_c000], 4),
    // { call .+64 ; r0 = r1 }
    (&[0x5a00_4020, 0x7061_c000], 4),
];

/// What a region does with a packet. The vCPU has a function for a helper, and
/// needs its packet transaction for a callout. `services` compares these
/// functions with the transaction.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Class {
    Native,
    Helper,
    Callout,
    Reject,
}

/// The only thread of a processor.
const MONITOR: System = System::Monitor {
    thread: 0,
    threads: 1,
};

/// Compile the packet for a processor with a Monitor.
pub(super) fn classify(isa: HexagonIsa, words: &[u32]) -> (Class, usize) {
    classify_in(MONITOR, isa, words)
}

/// Compile the packet behind a NOP. Also returns its number of cell loops.
fn classify_in(system: System, isa: HexagonIsa, words: &[u32]) -> (Class, usize) {
    const NOP: u32 = 0x7f00_c000;
    let mut regs = HexagonRegisters::default();
    regs.set_pc(CODE);
    let packet = std::array::from_fn(|index| words.get(index).copied());
    let mut fetch = |pc| match pc {
        CODE => Some([Some(NOP), None, None, None]),
        _ if pc == CODE + 4 => Some(packet),
        _ => None,
    };
    let options = Options {
        system,
        ..Options::default()
    };
    let region =
        Region::compile(isa, CODE, &regs, options, 0, &mut fetch).expect("region of the NOP");
    match region.index(CODE + 4) {
        Some(index) if region.callout(index) => match Service::of_packet(&packet, isa) {
            Some(_) => (Class::Helper, 0),
            None => (Class::Callout, 0),
        },
        Some(index) => (Class::Native, region.loops(index)),
        None => (Class::Reject, 0),
    }
}

fn table_samples() -> Vec<Sample> {
    let mut samples = samples::scalar();
    samples.extend(samples::hvx());
    samples
}

#[test]
pub(super) fn every_encoding_has_a_place_in_regions() {
    let samples = table_samples();
    let host = std::env::consts::ARCH;
    let mut loops = BTreeSet::new();
    for (isa, version) in REVISIONS {
        let known = |name: &str| {
            let system = SYSTEM.iter().find(|entry| entry.0 == name);
            let since = system.map(|entry| entry.2);
            since.unwrap_or_else(|| {
                let sample = samples.iter().find(|sample| sample.name() == name);
                sample.expect("sample of the name").since()
            }) <= version
        };
        let mut helpers = BTreeSet::new();
        let mut callouts = BTreeSet::new();
        let mut exits = BTreeSet::new();
        let mut rejected = Vec::new();
        let mut later = 0;
        let mut native = 0;
        let mut total = 0;
        let table = samples
            .iter()
            .map(|sample| (sample.name(), &sample.words[..], sample.since()));
        let system = SYSTEM
            .iter()
            .map(|(name, word, since)| (*name, std::slice::from_ref(word), *since));
        for (name, words, since) in table.chain(system) {
            if since > version {
                later += 1;
                continue;
            }
            total += 1;
            let (class, cell_loops) = classify(isa, words);
            if cell_loops != 0 {
                loops.insert(name);
            }
            match class {
                Class::Native => native += 1,
                Class::Reject => rejected.push(name),
                Class::Helper | Class::Callout if EXITS.contains(&name) => {
                    exits.insert(name);
                }
                Class::Helper => {
                    helpers.insert(name);
                }
                Class::Callout => {
                    callouts.insert(name);
                }
            }
        }
        println!(
            "[census] guest=hexagon-v{version} host={host} total={total} native={native} \
             helper={} callout={} exit={} reject={}",
            helpers.len(),
            callouts.len(),
            exits.len(),
            rejected.len(),
        );
        println!("[census] guest=hexagon-v{version} host={host} not in this revision={later}");
        assert_eq!(rejected, [""; 0], "{isa:?}");
        assert_eq!(callouts, BTreeSet::new(), "{isa:?}");
        assert_eq!(total, native + helpers.len() + exits.len());
        let system = SYSTEM.iter().map(|(name, ..)| *name);
        let others = [&EXITS[..], &NATIVE_SYSTEM, &NATIVE_EVENTS].concat();
        let expected = system
            .chain(WITHOUT_CODE)
            .filter(|name| known(name) && !others.contains(name))
            .collect();
        assert_eq!(helpers, expected, "{isa:?}");
        let expected = EXITS.into_iter().filter(|name| known(name)).collect();
        assert_eq!(exits, expected, "{isa:?}");
    }
    assert_eq!(loops, BTreeSet::from(LOOPS));
}

/// Check that the vCPU refuses a packet itself. The fault of an access would
/// not explain why the packet has no code.
pub(super) fn assert_not_valid(words: &[u32], random: &mut Random) {
    let ram = memory();
    load(&ram, CODE, words);
    let mut cpu = cpu(&ram, HexagonIsa::V69, &registers(random, true));
    cpu.jit.enabled = false;
    let result = cpu.step_insn();
    let refused = match &result {
        // A user process has no event for an invalid packet.
        Err(Error::Emulator(_)) => true,
        Ok(Some(VcpuExit::Exception(cause))) => *cause == decode::MULTIPLE_REGISTER_WRITES,
        _ => false,
    };
    let names: Vec<_> = (words.iter())
        .filter_map(|word| opcode::decode_word(*word))
        .map(|decoded| opcode::opcode_name(decoded.opcode))
        .collect();
    assert!(refused, "{result:?} of {words:08x?} {names:?}");
}

/// The census counts every encoding with one choice of its operands. With
/// other ones, only packets that are not valid need the vCPU.
#[test]
fn operands_do_not_send_an_encoding_to_the_vcpu() {
    let mut random = Random(0x1f83_d9ab_fb41_bd6b);
    let mut packets = 0;
    let mut invalid = 0;
    for sample in table_samples() {
        let name = sample.name();
        if sample.since() > 69 || WITHOUT_CODE.contains(&name) {
            continue;
        }
        for _ in 0..64 {
            let words = samples::vary(&sample, &mut random);
            packets += 1;
            let (class, _) = classify(HexagonIsa::V69, &words);
            if class == Class::Native {
                continue;
            }
            assert_not_valid(&words, &mut random);
            invalid += 1;
        }
    }
    println!("[census] other operands={packets} not valid={invalid}");
    assert!(invalid < packets / 100);
}

/// The vCPU has no function for a write of a counter, so the packets with one
/// must have code.
#[test]
fn writes_of_every_control_register_are_native() {
    const ADD: u32 = 0xf303_c202; // { r2 = add(r3,r2) }
    for (isa, version) in REVISIONS {
        for index in 0..32 {
            // { Cn = r4 } and { Cn+1:n = r5:4 }
            for word in [0x6224_c000 | index, 0x6324_c000 | index] {
                let pair = word & 0x0100_0000 != 0;
                let known = match index {
                    // Reserved numbers, and an odd one for a pair.
                    20..30 => false,
                    _ if pair && index % 2 != 0 => false,
                    14 | 15 => version >= 55,
                    16..20 | 30 | 31 => version >= 62,
                    _ => true,
                };
                for words in [&[word][..], &[word & !0x8000, ADD]] {
                    let native = classify(isa, words).0 == Class::Native;
                    assert_eq!(native, known, "C{index}, {words:08x?} on {isa:?}");
                }
            }
        }
    }
}

#[test]
fn packets_of_several_instructions_are_native() {
    for (isa, version) in REVISIONS {
        for (words, _) in PACKETS.iter().filter(|(_, since)| *since <= version) {
            let (class, loops) = classify(isa, words);
            let native = class == Class::Native && loops == 0;
            assert!(native, "{words:#x?} on {isa:?}");
        }
    }
}

/// Packets of several instructions, of which some need many registers and
/// spill cells at once.
#[test]
fn random_packets_are_native() {
    let mut samples = table_samples();
    samples.retain(|sample| sample.name() != TRAP && !WITHOUT_CODE.contains(&sample.name()));
    let mut random = Random(0x510e_527f_ade6_82d1);
    let (mut native, mut invalid) = (0, 0);
    for _ in 0..40_000 {
        let words = encodings::group(&samples, &mut random);
        if classify(HexagonIsa::V69, &words).0 == Class::Native {
            native += 1;
            continue;
        }
        assert_not_valid(&words, &mut random);
        invalid += 1;
    }
    println!("[census] random packets={native} not valid={invalid}");
    assert!(native > 10_000);
}

/// Regions read all supervisor registers and write those that do not belong to
/// the translation and the clocks.
#[test]
fn transfers_of_supervisor_registers_are_native() {
    // SYSCFG and PCYCLE
    const REFUSED: [u32; 3] = [18, 30, 31];
    for index in 0..128 {
        let class = |word| classify(HexagonIsa::V68, &[word]).0 == Class::Native;
        // { r3 = Sn }, { r5:4 = Sn+1:n }, { Sn = r2 } and { Sn+1:n = r3:2 }
        let pair = index & !1;
        assert!(class(0x6e80_c003 | index << 16), "S{index}");
        assert!(class(0x6f00_c004 | pair << 16), "S{pair}");
        let writes = !REFUSED.contains(&index);
        assert_eq!(class(0x6702_c000 | index), writes, "S{index}");
        let writes = !REFUSED.contains(&pair) && !REFUSED.contains(&(pair + 1));
        assert_eq!(class(0x6d02_c000 | pair), writes, "S{pair}");
    }
}

/// TRAP1 with one of these numbers only moves registers on a virtual
/// processor, or reads its time. The others change the memory map, the
/// interrupt controller or the timers, or leave the instruction stream.
#[test]
fn services_that_move_registers_are_native() {
    // vmversion, vmrte, vmsetie, vmgetie, vmgettime, vmvpid, vmsetregs and
    // vmgetregs
    const NATIVE: [u8; 8] = [0, 1, 3, 4, 14, 20, 21, 22];
    for (isa, _) in REVISIONS {
        for number in 0..=u8::MAX {
            let trap = crate::hvm::trap_word(0, number);
            let expected = if NATIVE.contains(&number) {
                Class::Native
            } else {
                Class::Helper
            };
            let (class, _) = classify_in(System::Virtual, isa, &[trap]);
            assert!(class == expected, "service {number} on {isa:?}");
            let (class, _) = classify(isa, &[trap]);
            assert!(class == Class::Native, "trap1({number}) on {isa:?}");
        }
    }
}

/// A trap of a program without an operating system leaves the instruction
/// stream.
#[test]
fn the_host_gets_the_traps_of_its_programs() {
    // { trap0(#0) }, { trap0(#255) } and { trap1(r2,#0) }
    for trap in [0x5400_c000, 0x5400_df1c, 0x5482_c000] {
        for system in [System::Virtual, MONITOR] {
            let known = trap >> 23 & 1 == 0 || system == MONITOR;
            let (class, _) = classify_in(system, HexagonIsa::V68, &[trap]);
            assert!((class == Class::Native) == known, "{trap:#x}, {system:?}");
        }
        let (class, _) = classify_in(System::Host, HexagonIsa::V68, &[trap]);
        assert!(class == Class::Helper, "{trap:#x}");
    }
}

/// Encodings of V73, which no public revision of the vCPU has.
#[test]
fn encodings_of_later_revisions_are_known() {
    let later: Vec<_> = table_samples()
        .iter()
        .filter(|sample| opcode_min_version(sample.opcode) > 69)
        .map(Sample::name)
        .collect();
    assert_eq!(later, ["J2_callrh", "J2_jumprh"]);
}
