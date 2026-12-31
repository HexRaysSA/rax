//! LDRT, STRT and their relatives behind an MMU. They access memory with the
//! permissions of User mode in every mode (`MemU_unpriv` of the Arm
//! pseudocode).

use super::native::{
    FIRST_LEVEL, RAM_SIZE, SECOND_LEVEL, assert_mostly_native, compare, memory, write_tables,
    write_words,
};
use super::*;
use rax_core::guest::Aarch32Isa;

/// The page of the accesses.
const PAGE: u32 = 0x1_2000;
const SYSTEM_MODE: u32 = 0x1f;
/// The base register of the accesses is R4 and the other register R7.
const WORD: u32 = 0x1234_5678;

/// What a page allows. Privileged modes may read and write in each case.
#[derive(Clone, Copy, Debug, PartialEq)]
enum UserPermission {
    None,
    Read,
    Write,
}

impl UserPermission {
    const ALL: [Self; 3] = [Self::None, Self::Read, Self::Write];

    /// AP[1:0].
    fn field(self) -> u32 {
        match self {
            Self::None => 0b01,
            Self::Read => 0b10,
            Self::Write => 0b11,
        }
    }

    fn permits(self, is_store: bool) -> bool {
        match self {
            Self::None => false,
            Self::Read => !is_store,
            Self::Write => true,
        }
    }

    /// The descriptor of the small page at `page`, whose first quarter has
    /// its own permission before ARMv6.
    fn small_page(self, page: u32) -> u32 {
        page | self.field() << 4 | 0b10
    }
}

/// An instruction with the permissions of User mode, or an ordinary one.
struct Access {
    name: &'static str,
    /// The instruction in A32 code, or 0.
    arm: u32,
    /// Its two halfwords in T32 code, or 0.
    thumb: [u16; 2],
    is_store: bool,
    as_user: bool,
}

const fn access(
    name: &'static str,
    arm: u32,
    thumb: [u16; 2],
    is_store: bool,
    as_user: bool,
) -> Access {
    Access {
        name,
        arm,
        thumb,
        is_store,
        as_user,
    }
}

const ACCESSES: [Access; 17] = [
    access("ldrt", 0xe4b4_7000, [0xf854, 0x7e00], false, true),
    access("ldrt, down", 0xe434_7000, [0; 2], false, true),
    access("ldrt, register", 0xe6b4_7005, [0; 2], false, true),
    access("ldrbt", 0xe4f4_7000, [0xf814, 0x7e00], false, true),
    access("ldrht", 0xe0f4_70b0, [0xf834, 0x7e00], false, true),
    access("ldrsbt", 0xe0f4_70d0, [0xf914, 0x7e00], false, true),
    access("ldrsht", 0xe0f4_70f0, [0xf934, 0x7e00], false, true),
    access("strt", 0xe4a4_7000, [0xf844, 0x7e00], true, true),
    access("strt, register", 0xe6a4_7005, [0; 2], true, true),
    access("strbt", 0xe4e4_7000, [0xf804, 0x7e00], true, true),
    access("strht", 0xe0e4_70b0, [0xf824, 0x7e00], true, true),
    access("ldr", 0xe594_7000, [0xf8d4, 0x7000], false, false),
    access("ldr, post", 0xe494_7000, [0; 2], false, false),
    access("ldrh, post", 0xe0d4_70b0, [0; 2], false, false),
    access("str", 0xe584_7000, [0xf8c4, 0x7000], true, false),
    // ldr r7, [r4, #-0] and str r7, [r4], #0
    access("ldr, negative", 0xe514_7000, [0xf854, 0x7c00], false, false),
    access("str, post", 0xe484_7000, [0xf844, 0x7b00], true, false),
];

/// ARMv5 and ARMv6 have no LDRHT, LDRSBT, LDRSHT and STRHT in A32 code.
fn has(isa: Aarch32Isa, access: &Access, is_thumb: bool) -> bool {
    let is_v7 = isa == Aarch32Isa::V7A;
    let is_halfword_form = access.as_user && access.arm >> 25 & 7 == 0;
    if is_thumb {
        is_v7 && access.thumb[0] != 0
    } else {
        is_v7 || !is_halfword_form
    }
}

/// Every instruction in every mode at every page, one step at a time.
#[test]
fn unprivileged_instructions_have_the_permissions_of_user_mode() {
    let mut cases = 0;
    for isa in [Aarch32Isa::V5TEJ, Aarch32Isa::V6K, Aarch32Isa::V7A] {
        for (access, is_thumb) in ACCESSES
            .iter()
            .flat_map(|access| [(access, false), (access, true)])
            .filter(|(access, is_thumb)| has(isa, access, *is_thumb))
        {
            for permission in UserPermission::ALL {
                for mode in [USER_MODE, SVC_MODE, SYSTEM_MODE] {
                    let label = format!(
                        "{isa:?} {}, Thumb: {is_thumb}, {permission:?}, mode {mode:#x}",
                        access.name
                    );
                    check_step(isa, access, is_thumb, permission, mode, &label);
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 9 * (13 + 13 + 17 + 12));
}

fn check_step(
    isa: Aarch32Isa,
    access: &Access,
    is_thumb: bool,
    permission: UserPermission,
    mode: u32,
    label: &str,
) {
    // The ordinary load after it has the permissions of the mode again.
    let load = if is_thumb {
        [0xf8d4u16, 0x8000]
    } else {
        [0x8000, 0xe594] // ldr r8, [r4]
    };
    let first = if is_thumb {
        access.thumb
    } else {
        [access.arm as u16, (access.arm >> 16) as u16]
    };
    let words = [first, load].map(|[low, high]| u32::from(high) << 16 | u32::from(low));
    let mem = memory(&words);
    write_tables(&mem);
    write_words(
        &mem,
        SECOND_LEVEL + (PAGE >> 12) * 4,
        &[permission.small_page(PAGE)],
    );
    write_words(&mem, PAGE, &[WORD]);
    let mut vcpu = Aarch32Vcpu::new(0, mem.clone());
    vcpu.configure_isa(isa);
    let mut st = state(&vcpu);
    st.sregs.ttbr0 = FIRST_LEVEL;
    st.sregs.dacr = 1;
    st.sregs.sctlr |= 1;
    st.regs.cpsr = mode | u32::from(is_thumb) << 5;
    st.regs.pc = CODE as u32;
    st.regs.r[4] = PAGE;
    st.regs.r[5] = 0;
    st.regs.r[7] = 0x5a5a_a5a5;
    vcpu.set_state(&CpuState::Aarch32(st)).unwrap();

    let is_privileged = mode != USER_MODE;
    let is_permitted =
        |is_store: bool, as_user: bool| is_privileged && !as_user || permission.permits(is_store);
    let word_in_page = || -> u32 { mem.read_obj(GuestAddress(PAGE.into())).unwrap() };
    let result = vcpu.step_insn();
    if is_permitted(access.is_store, access.as_user) {
        assert!(matches!(result, Ok(None)), "{label}: {result:?}");
        assert_eq!(vcpu.current_pc(), CODE + 4, "{label}");
        assert_eq!(state(&vcpu).regs.r[4], PAGE, "{label}");
    } else {
        assert_eq!(fault(result).address, u64::from(PAGE), "{label}");
        assert_eq!(vcpu.current_pc(), CODE, "{label}");
        let mut st = state(&vcpu);
        assert_eq!(st.regs.r[7], 0x5a5a_a5a5, "{label}");
        assert_eq!(word_in_page(), WORD, "{label}");
        st.regs.pc = CODE as u32 + 4;
        vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
    }
    let result = vcpu.step_insn();
    if is_permitted(false, false) {
        assert!(matches!(result, Ok(None)), "{label}, then ldr: {result:?}");
        assert_eq!(state(&vcpu).regs.r[8], word_in_page(), "{label}");
    } else {
        assert_eq!(fault(result).address, u64::from(PAGE), "{label}, then ldr");
    }
}

/// T32 code encodes a literal load where LDRT would have the PC as its base.
/// The kernel's own code can load its literals.
#[test]
fn literal_loads_have_the_permissions_of_the_mode() {
    let program = [
        0x7e04_f85f, // ldr.w r7, [pc, #-0xe04], which is no LDRT
        0xe7fe_bf00, // nop; b .
    ];
    let mem = memory(&program);
    write_tables(&mem);
    let code = SECOND_LEVEL + (CODE as u32 >> 12) * 4;
    write_words(&mem, code, &[UserPermission::None.small_page(CODE as u32)]);
    let literal = CODE as u32 + 4 - 0xe04;
    let page = literal & !0xfff;
    write_words(
        &mem,
        SECOND_LEVEL + (page >> 12) * 4,
        &[UserPermission::None.small_page(page)],
    );
    write_words(&mem, literal, &[WORD]);
    let mut vcpu = Aarch32Vcpu::new(0, mem);
    let mut st = state(&vcpu);
    st.sregs.ttbr0 = FIRST_LEVEL;
    st.sregs.dacr = 1;
    st.sregs.sctlr |= 1;
    st.regs.cpsr = SVC_MODE | 1 << 5;
    st.regs.pc = CODE as u32;
    vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
    let result = vcpu.step_insn();
    assert!(matches!(result, Ok(None)), "{result:?}");
    assert_eq!(state(&vcpu).regs.r[7], WORD);
}

/// A kernel changes what User mode may do with a page and ends its
/// translation. Its own accesses to the page go on in native code, and the
/// next one that User mode may not make faults.
#[test]
fn native_accesses_follow_the_permissions_of_user_mode() {
    const ROUNDS: u32 = 0x200;
    let instructions = [
        (0xe4b4_7000, false), // ldrt r7, [r4], #0
        (0xe0f4_70b0, false), // ldrht r7, [r4], #0
        (0xe4a4_7000, true),  // strt r7, [r4], #0
        (0xe4e4_7000, true),  // strbt r7, [r4], #0
    ];
    for (word, is_store) in instructions {
        for permission in UserPermission::ALL {
            let program = [
                0xe594_7004, // ldr r7, [r4, #4]
                0xe088_8007, // add r8, r8, r7
                0xe584_8008, // str r8, [r4, #8]
                word,
                0xe088_8007, // add r8, r8, r7
                0xe256_6001, // subs r6, r6, #1
                0x1aff_fff8, // bne to the ldr
                0xe589_a000, // str r10, [r9]
                0xee08_4f37, // mcr p15, 0, r4, c8, c7, 1
                0xe3a0_6c02, // mov r6, #0x200
                0xe25c_c001, // subs r12, r12, #1
                0x5aff_fff3, // bpl to the ldr
                WFI,
            ];
            let (vcpu, _) = compare(None, &program, |mem, st| {
                write_tables(mem);
                write_words(mem, PAGE, &[WORD, 3, 0, 0]);
                st.sregs.ttbr0 = FIRST_LEVEL;
                st.sregs.dacr = 1;
                st.sregs.sctlr |= 1;
                st.regs.cpsr = SVC_MODE;
                st.regs.r[4] = PAGE;
                st.regs.r[6] = ROUNDS;
                st.regs.r[9] = SECOND_LEVEL + (PAGE >> 12) * 4;
                st.regs.r[10] = permission.small_page(PAGE);
                st.regs.r[12] = 1;
            });
            let label = format!("{word:#010x} {permission:?}");
            let regs = state(&vcpu).regs;
            if permission.permits(is_store) {
                assert_eq!(regs.pc, CODE as u32 + 13 * 4, "{label}");
                assert_eq!(regs.r[12], u32::MAX, "{label}");
            } else {
                assert_eq!(regs.pc, CODE as u32 + 3 * 4, "{label}");
                assert_eq!((regs.r[12], regs.r[6]), (0, ROUNDS), "{label}");
            }
            assert_mostly_native(&vcpu);
        }
    }
}

/// STRT ends a reservation of its own CPU exactly when STR does, also if
/// native code has the reservation and a translation for the store.
#[test]
fn stores_with_the_permissions_of_user_mode_end_reservations() {
    const ROUNDS: u32 = 300;
    // strt r8, [r5], #0 and str r8, [r5]
    let stores = [0xe4a5_8000, 0xe585_8000];
    // A reservation covers some bytes around the word.
    for (distance, expected) in [(0, ROUNDS), (4, ROUNDS), (0x800, 0), (0x1000, 0)] {
        let failures = stores.map(|store| {
            let program = [
                // While nothing is reserved, this gives the page a
                // translation for stores.
                store,
                0xe194_7f9f, // ldrex r7, [r4]
                store,
                0xe184_3f97, // strex r3, r7, [r4]
                0xe08b_b003, // add r11, r11, r3
                0xe288_8001, // add r8, r8, #1
                0xe256_6001, // subs r6, r6, #1
                0x1aff_fff7, // bne to the first store
                WFI,
            ];
            let (vcpu, _) = compare(None, &program, |mem, st| {
                write_tables(mem);
                st.sregs.ttbr0 = FIRST_LEVEL;
                st.sregs.dacr = 1;
                st.sregs.sctlr |= 1;
                st.regs.cpsr = SVC_MODE;
                st.regs.r[4] = PAGE;
                st.regs.r[5] = PAGE + distance;
                st.regs.r[6] = ROUNDS;
                st.regs.r[11] = 0;
            });
            state(&vcpu).regs.r[11]
        });
        assert_eq!(failures, [expected; 2], "distance {distance:#x}");
    }
}

/// The page can be reached at two addresses, one of which User mode can use.
#[test]
fn translations_for_user_mode_are_those_of_the_same_address() {
    let alias = PAGE + 0x1000;
    let program = [
        0xe595_7000, // ldr r7, [r5]
        0xe4b4_8000, // ldrt r8, [r4], #0
        0xe088_8007, // add r8, r8, r7
        0xe4a4_8000, // strt r8, [r4], #0
        0xe585_6004, // str r6, [r5, #4]
        0xe256_6001, // subs r6, r6, #1
        0x1aff_fff8, // bne to the ldr
        0xe4b5_7000, // ldrt r7, [r5], #0
        WFI,
    ];
    let (vcpu, mem) = compare(None, &program, |mem, st| {
        write_tables(mem);
        write_words(mem, PAGE, &[1]);
        write_words(
            mem,
            SECOND_LEVEL + (alias >> 12) * 4,
            &[UserPermission::None.small_page(PAGE)],
        );
        st.sregs.ttbr0 = FIRST_LEVEL;
        st.sregs.dacr = 1;
        st.sregs.sctlr |= 1;
        st.regs.cpsr = SVC_MODE;
        st.regs.r[4] = PAGE;
        st.regs.r[5] = alias;
        st.regs.r[6] = 1000;
    });
    // The value doubles in each round.
    assert_eq!(mem.read_obj::<u32>(GuestAddress(PAGE.into())).unwrap(), 0);
    assert_eq!(vcpu.current_pc(), CODE + 7 * 4);
    assert_mostly_native(&vcpu);
    assert!(PAGE as usize + 0x2000 <= RAM_SIZE);
}
