//! x86-64 processors.
use super::*;
use crate::arch::RAX_MODE_USER;
use crate::run::RAX_STOP_SYSCALL;

const RAX: i32 = 0x0100;
const RCX: i32 = RAX + 1;
const RBX: i32 = RAX + 3;
const RSP: i32 = RAX + 4;
const RSI: i32 = RAX + 6;
const RDI: i32 = RAX + 7;
const R8: i32 = RAX + 8;

pub(super) const GUESTS: &[Guest] = &[
    Guest {
        arch: RaxArch::X86,
        mode: RAX_MODE_64,
        // hlt
        end: 0xf4f4_f4f4,
        reason: RAX_STOP_HLT,
    },
    Guest {
        arch: RaxArch::X86,
        mode: RAX_MODE_64 | RAX_MODE_USER,
        // syscall
        end: 0x0000_050f,
        reason: RAX_STOP_SYSCALL,
    },
];

#[test]
fn processors_share_a_counter_and_stop_after_exact_counts() {
    // loop: mov eax, [rsi]; lea edx, [rax + 1]; lock cmpxchg [rsi], edx;
    // jne loop; mov r8d, [rdi]; add r9d, r8d; mov [rdi + 4], r9d; dec ecx;
    // jne loop
    let counting = Counting {
        program: &[
            0x8d00_468b,
            0x0ff0_0150,
            0x7500_56b1,
            0x478b_44f3,
            0xc101_4500,
            0x044f_8944,
            0xe475_c9ff,
        ],
        round: 9,
        retry: 4,
    };
    for setup in Setup::all(GUESTS) {
        counting.check(setup, |vm, id, private, rounds| {
            let registers = [(RCX, u64::from(rounds)), (RSI, COUNTER), (RDI, private)];
            vm.set(id, &registers);
        });
    }
}

/// Intel SDM volume 3A, section 10.1.3: the reader executes a serializing
/// instruction before it calls code that another processor has modified.
#[test]
fn a_serializing_instruction_shows_code_of_another_processor() {
    let patching = Patching {
        // wait: mov eax, [rsi]; cmp eax, r12d; jne wait; xor eax, eax; cpuid;
        // mov r13d, 64;
        // call: call r8; cmp eax, r12d; je same; inc r14d;
        // same: dec r13d; jne call; mov [rsi + 4], r12d; inc r12d;
        // cmp r12d, r15d; jne wait; nop
        reader: &[
            0x3944_068b,
            0x31f9_75e0,
            0x41a2_0fc0,
            0x0000_40bd,
            0xd0ff_4100,
            0x74e0_3944,
            0xc6ff_4103,
            0x75cd_ff41,
            0x6689_44f0,
            0xc4ff_4104,
            0x75fc_3945,
            0x001f_0fd3,
        ],
        // patch: mov eax, r12d; shl eax, 8; or eax, r9d; mov [r8], eax;
        // mov [rsi], r12d;
        // acknowledge: mov eax, [rsi + 4]; cmp eax, r12d; jne acknowledge;
        // inc r12d; cmp r12d, r15d; jne patch; nop
        writer: &[
            0xc1e0_8944,
            0x0944_08e0,
            0x0089_41c8,
            0x8b26_8944,
            0x3944_0446,
            0x41f8_75e0,
            0x3945_c4ff,
            0x90e1_75fc,
        ],
        // mov eax, 0; ret
        function: [0x0000_00b8, 0x9090_c300],
    };
    for setup in Setup::all(GUESTS) {
        patching.check(setup, RAX + 14, |vm, id| {
            let registers = [
                (RSP, 0x8000 + 0x1000 * u64::from(id)),
                (RSI, COUNTER),
                (R8, Patching::FUNCTION_CODE),
                (RAX + 9, u64::from(patching.function[0])),
                (RAX + 12, 1),
                (RAX + 14, 0),
                (RAX + 15, u64::from(Patching::VERSIONS)),
            ];
            vm.set(id, &registers);
        });
    }
}

/// Intel SDM volume 3A, section 10.2.3.2: other processors see the stores of a
/// processor in program order, and loads are not reordered with other loads.
/// AArch64 hosts only guarantee this if the accesses ask for it.
#[test]
fn a_flag_becomes_visible_after_the_data() {
    const MESSAGES: u64 = 3_000_000;
    const FLAG: u64 = COUNTER + 0x400;
    // send: inc eax; mov [rdi], eax; mov [rsi], eax; cmp eax, ecx; jne send;
    // nop
    const PRODUCER: &[u32] = &[0x0789_c0ff, 0xc839_0689, 0x9066_f675];
    // receive: mov eax, [rsi]; mov edx, [rdi]; cmp edx, eax; adc ebx, 0;
    // cmp eax, ecx; jne receive; nop
    const CONSUMER: &[u32] = &[0x178b_068b, 0xd383_c239, 0x75c8_3900, 0x001f_0ff3];
    for guest in GUESTS {
        let setup = Setup {
            guest,
            threading_mode: RAX_THREADING_PARALLEL,
        };
        let vm = Vm::open(setup);
        vm.load(CODE, CONSUMER);
        vm.load(CODE + 0x100, PRODUCER);
        for id in 0..VCPUS {
            let entry = if id == 0 { CODE + 0x100 } else { CODE };
            let registers = [
                (RAX, 0),
                (RBX, 0),
                (RCX, MESSAGES),
                (RSI, FLAG),
                (RDI, COUNTER),
                (guest.pc(), entry),
            ];
            vm.set(id, &registers);
        }
        vm.finish();
        for id in 1..VCPUS {
            assert_eq!(vm.register(id, RBX), 0, "{setup:?} vCPU {id}");
        }
    }
}
