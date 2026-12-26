//! End-to-end T16/T32 instruction -> SMIR -> native x86-64 regressions and
//! production [`Aarch32Vcpu`] Thumb & interworking JIT differential tests.
#![cfg(all(feature = "smir-jit", target_arch = "x86_64"))]

use std::collections::HashMap;
use std::sync::Arc;

use rax::backend::emulator::aarch32::Aarch32Vcpu;
use rax::isa::arm::ExecutionState;
use rax::isa::arm::aarch32::cpu::{ArmMemory, Armv7Cpu, FlatMemory, MemoryError, Psr};
use rax::isa::arm::aarch32::instructions::{ExecResult, Executor};
use rax::isa::arm::decoder::Decoder;
use rax::smir::ir::memory::MemoryError as SmirMemoryError;
use rax::smir::ir::types::{BlockId, FunctionId, SourceArch};
use rax::smir::ir::{FunctionBuilder, SmirBlock, SmirFunction, Terminator};
use rax::smir::lift::thumb::ThumbLifter;
use rax::smir::lift::{LiftContext, MemoryReader, SmirLifter};
use rax::smir::lower::SmirLowerer;
use rax::smir::lower::cross::aarch32_guest_to_x86_64_host::Aarch32X86_64Lowerer;
use rax::smir::lower::runtime::{
    A64LoadRet, Aarch32GuestRegs, Aarch32MemHelpers, ExecMem,
    is_aarch32_x86_64_native_safe_excluding_with_mem,
};
use rax::smir::optimize::{OptLevel, optimize_function};
use rax::vm::vcpu::{CpuState, VCpu, VcpuExit};
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

#[derive(Clone, Copy)]
struct ThumbInsn<'a> {
    bytes: &'a [u8],
    asm: &'a str,
}

fn insn(bytes: &'static [u8], asm: &'static str) -> ThumbInsn<'static> {
    ThumbInsn { bytes, asm }
}

const PROGRAM: &[ThumbInsn<'static>] = &[
    ThumbInsn {
        bytes: &[0x88, 0x18],
        asm: "adds r0,r1,r2",
    },
    ThumbInsn {
        bytes: &[0x63, 0x1f],
        asm: "subs r3,r4,#5",
    },
    ThumbInsn {
        bytes: &[0x75, 0x41],
        asm: "adcs r5,r6",
    },
    ThumbInsn {
        bytes: &[0x87, 0x41],
        asm: "sbcs r7,r0",
    },
    ThumbInsn {
        bytes: &[0x80, 0x29],
        asm: "cmp r1,#128",
    },
    ThumbInsn {
        bytes: &[0xda, 0x42],
        asm: "cmn r2,r3",
    },
    ThumbInsn {
        bytes: &[0x6c, 0x42],
        asm: "rsbs r4,r5,#0",
    },
    ThumbInsn {
        bytes: &[0xc8, 0x44],
        asm: "add r8,r9",
    },
    ThumbInsn {
        bytes: &[0xda, 0x46],
        asm: "mov r10,r11",
    },
    ThumbInsn {
        bytes: &[0x08, 0xba],
        asm: "rev r0,r1",
    },
    ThumbInsn {
        bytes: &[0x85, 0x44],
        asm: "add sp,r0",
    },
    ThumbInsn {
        bytes: &[0xec, 0x46],
        asm: "mov r12,sp",
    },
    ThumbInsn {
        bytes: &[0x01, 0xeb, 0xc2, 0x00],
        asm: "add.w r0,r1,r2,lsl #3",
    },
    ThumbInsn {
        bytes: &[0xa4, 0xf2, 0x23, 0x13],
        asm: "subw r3,r4,#0x123",
    },
    ThumbInsn {
        bytes: &[0x46, 0xeb, 0x07, 0x05],
        asm: "adc.w r5,r6,r7",
    },
    ThumbInsn {
        bytes: &[0x69, 0xeb, 0x0a, 0x08],
        asm: "sbc.w r8,r9,r10",
    },
    ThumbInsn {
        bytes: &[0x0c, 0xea, 0x70, 0x1b],
        asm: "and.w r11,r12,r0,ror #5",
    },
    ThumbInsn {
        bytes: &[0x42, 0xf0, 0x00, 0x41],
        asm: "orr r1,r2,#0x80000000",
    },
    ThumbInsn {
        bytes: &[0x84, 0xea, 0x05, 0x03],
        asm: "eor.w r3,r4,r5",
    },
    ThumbInsn {
        bytes: &[0x27, 0xea, 0x08, 0x06],
        asm: "bic.w r6,r7,r8",
    },
    ThumbInsn {
        bytes: &[0x6f, 0xea, 0x0a, 0x09],
        asm: "mvn.w r9,r10",
    },
    ThumbInsn {
        bytes: &[0x4f, 0xea, 0xcc, 0x1b],
        asm: "lsl.w r11,r12,#7",
    },
    ThumbInsn {
        bytes: &[0x09, 0xfb, 0x0a, 0xf8],
        asm: "mul r8,r9,r10",
    },
    ThumbInsn {
        bytes: &[0x04, 0xfb, 0x05, 0x63],
        asm: "mla r3,r4,r5,r6",
    },
    ThumbInsn {
        bytes: &[0x08, 0xfb, 0x19, 0xa7],
        asm: "mls r7,r8,r9,r10",
    },
    ThumbInsn {
        bytes: &[0xa2, 0xfb, 0x03, 0x01],
        asm: "umull r0,r1,r2,r3",
    },
    ThumbInsn {
        bytes: &[0x86, 0xfb, 0x07, 0x45],
        asm: "smull r4,r5,r6,r7",
    },
    ThumbInsn {
        bytes: &[0xb9, 0xfb, 0xfa, 0xf8],
        asm: "udiv r8,r9,r10",
    },
    ThumbInsn {
        bytes: &[0x9c, 0xfb, 0xf0, 0xfb],
        asm: "sdiv r11,r12,r0",
    },
    ThumbInsn {
        bytes: &[0xb2, 0xfa, 0x82, 0xf1],
        asm: "clz r1,r2",
    },
    ThumbInsn {
        bytes: &[0x94, 0xfa, 0xa4, 0xf3],
        asm: "rbit r3,r4",
    },
    ThumbInsn {
        bytes: &[0x96, 0xfa, 0x86, 0xf5],
        asm: "rev.w r5,r6",
    },
    ThumbInsn {
        bytes: &[0x4b, 0xf6, 0xef, 0x67],
        asm: "movw r7,#0xbeef",
    },
    ThumbInsn {
        bytes: &[0xcc, 0xf6, 0xfe, 0x27],
        asm: "movt r7,#0xcafe",
    },
    ThumbInsn {
        bytes: &[0x6f, 0xf3, 0x0b, 0x18],
        asm: "bfc r8,#4,#8",
    },
    ThumbInsn {
        bytes: &[0x6a, 0xf3, 0x0f, 0x29],
        asm: "bfi r9,r10,#8,#8",
    },
    ThumbInsn {
        bytes: &[0xcc, 0xf3, 0x06, 0x3b],
        asm: "ubfx r11,r12,#12,#7",
    },
    ThumbInsn {
        bytes: &[0x41, 0xf3, 0x07, 0x40],
        asm: "sbfx r0,r1,#16,#8",
    },
    ThumbInsn {
        bytes: &[0x4f, 0xfa, 0x83, 0xf2],
        asm: "sxtb.w r2,r3",
    },
    ThumbInsn {
        bytes: &[0x0f, 0xfa, 0x85, 0xf4],
        asm: "sxth.w r4,r5",
    },
    ThumbInsn {
        bytes: &[0x5f, 0xfa, 0x87, 0xf6],
        asm: "uxtb.w r6,r7",
    },
    ThumbInsn {
        bytes: &[0x1f, 0xfa, 0x89, 0xf8],
        asm: "uxth.w r8,r9",
    },
];

fn initial_state() -> Aarch32GuestRegs {
    let mut r = [0u32; 16];
    for (index, value) in r.iter_mut().enumerate() {
        *value = 0x1020_3040u32
            .wrapping_mul(index as u32 + 1)
            .rotate_left(index as u32);
    }
    r[15] = 0x8000;
    Aarch32GuestRegs {
        r,
        cpsr: 0xa80f_03f3,
    }
}

fn reference(program: &[ThumbInsn<'_>], initial: Aarch32GuestRegs) -> Aarch32GuestRegs {
    let mut cpu = Armv7Cpu::new();
    cpu.regs = initial.r;
    cpu.cpsr = Psr::from_u32(initial.cpsr);
    let mut memory = FlatMemory::new(0x10_000, 0);
    let mut executor = Executor::new(&mut cpu, &mut memory);
    let decoder = Decoder::new(ExecutionState::Thumb);
    for item in program {
        let decoded = decoder
            .decode(item.bytes)
            .unwrap_or_else(|e| panic!("decode {}: {e}", item.asm));
        assert!(matches!(executor.execute(&decoded), ExecResult::Continue));
    }
    Aarch32GuestRegs {
        r: executor.cpu.regs,
        cpsr: executor.cpu.cpsr.to_u32(),
    }
}

fn lower_configured_at(
    program: &[ThumbInsn<'_>],
    allow_mem: bool,
    level: OptLevel,
) -> (ExecMem, usize) {
    let mut lifter = ThumbLifter::new();
    let mut context = LiftContext::new(SourceArch::Thumb);
    let mut builder = FunctionBuilder::new(FunctionId(0), 0x8000);
    let mut pc = 0x8000;
    for item in program {
        let result = lifter
            .lift_insn(pc, item.bytes, &mut context)
            .unwrap_or_else(|e| panic!("lift {}: {e}", item.asm));
        assert_eq!(result.bytes_consumed, item.bytes.len());
        assert!(!result.control_flow.ends_block());
        for op in result.ops {
            builder.push_op(pc, op.kind);
        }
        pc += result.bytes_consumed as u64;
    }
    builder.set_terminator(Terminator::Return { values: Vec::new() });
    let mut function = builder.finish();
    optimize_function(&mut function, level);
    assert!(
        is_aarch32_x86_64_native_safe_excluding_with_mem(&function, &HashMap::new(), allow_mem),
        "Thumb program at {level:?} must pass x86-64 native gate: {:?}",
        function.blocks
    );

    let mut lowerer = Aarch32X86_64Lowerer::new();
    lowerer.set_mem_helpers(allow_mem);
    let lowered = lowerer.lower_function(&function).expect("Thumb->x86 lower");
    let code = lowerer.finalize().expect("finalize");
    (ExecMem::new(&code).expect("ExecMem"), lowered.entry_offset)
}

const TEST_MEM_SIZE: usize = 256;

#[repr(C)]
#[derive(Clone, Debug, PartialEq, Eq)]
struct TestMemory {
    data: [u8; TEST_MEM_SIZE],
    fault_addr: u32,
    fault_enabled: u64,
    last_helper_addr: u64,
    helper_loads: u64,
    helper_stores: u64,
}

impl TestMemory {
    fn patterned() -> Self {
        let mut data = [0u8; TEST_MEM_SIZE];
        for (index, byte) in data.iter_mut().enumerate() {
            *byte = index as u8 ^ 0x80;
        }
        Self {
            data,
            fault_addr: 0,
            fault_enabled: 0,
            last_helper_addr: u64::MAX,
            helper_loads: 0,
            helper_stores: 0,
        }
    }

    fn check(&self, addr: u32) -> Result<(), MemoryError> {
        if self.fault_enabled != 0 && addr == self.fault_addr {
            Err(MemoryError::BusError(addr))
        } else {
            Ok(())
        }
    }

    fn byte(&self, addr: u32) -> u8 {
        self.data[addr as usize & (TEST_MEM_SIZE - 1)]
    }

    fn set_byte(&mut self, addr: u32, value: u8) {
        self.data[addr as usize & (TEST_MEM_SIZE - 1)] = value;
    }
}

impl ArmMemory for TestMemory {
    fn read_word(&self, addr: u32) -> Result<u32, MemoryError> {
        self.check(addr)?;
        Ok(u32::from_le_bytes([
            self.byte(addr),
            self.byte(addr.wrapping_add(1)),
            self.byte(addr.wrapping_add(2)),
            self.byte(addr.wrapping_add(3)),
        ]))
    }

    fn write_word(&mut self, addr: u32, value: u32) -> Result<(), MemoryError> {
        self.check(addr)?;
        for (offset, byte) in value.to_le_bytes().into_iter().enumerate() {
            self.set_byte(addr.wrapping_add(offset as u32), byte);
        }
        Ok(())
    }

    fn read_halfword(&self, addr: u32) -> Result<u16, MemoryError> {
        self.check(addr)?;
        Ok(u16::from_le_bytes([
            self.byte(addr),
            self.byte(addr.wrapping_add(1)),
        ]))
    }

    fn write_halfword(&mut self, addr: u32, value: u16) -> Result<(), MemoryError> {
        self.check(addr)?;
        for (offset, byte) in value.to_le_bytes().into_iter().enumerate() {
            self.set_byte(addr.wrapping_add(offset as u32), byte);
        }
        Ok(())
    }

    fn read_byte(&self, addr: u32) -> Result<u8, MemoryError> {
        self.check(addr)?;
        Ok(self.byte(addr))
    }

    fn write_byte(&mut self, addr: u32, value: u8) -> Result<(), MemoryError> {
        self.check(addr)?;
        self.set_byte(addr, value);
        Ok(())
    }
}

extern "C" fn test_load(ctx: *mut TestMemory, addr: u64, size: u32, signed: u32) -> A64LoadRet {
    let memory = unsafe { &mut *ctx };
    memory.last_helper_addr = addr;
    memory.helper_loads += 1;
    let Ok(addr) = u32::try_from(addr) else {
        return A64LoadRet { value: 0, ok: 0 };
    };
    let value = match size {
        1 => memory.read_byte(addr).map(|v| {
            if signed != 0 {
                (v as i8) as i64 as u64
            } else {
                u64::from(v)
            }
        }),
        2 => memory.read_halfword(addr).map(|v| {
            if signed != 0 {
                (v as i16) as i64 as u64
            } else {
                u64::from(v)
            }
        }),
        4 => memory.read_word(addr).map(u64::from),
        _ => Err(MemoryError::BusError(addr)),
    };
    match value {
        Ok(value) => A64LoadRet { value, ok: 1 },
        Err(_) => A64LoadRet { value: 0, ok: 0 },
    }
}

extern "C" fn test_store(ctx: *mut TestMemory, addr: u64, value: u64, size: u32) -> u64 {
    let memory = unsafe { &mut *ctx };
    memory.last_helper_addr = addr;
    memory.helper_stores += 1;
    let Ok(addr) = u32::try_from(addr) else {
        return 0;
    };
    let result = match size {
        1 => memory.write_byte(addr, value as u8),
        2 => memory.write_halfword(addr, value as u16),
        4 => memory.write_word(addr, value as u32),
        _ => Err(MemoryError::BusError(addr)),
    };
    u64::from(result.is_ok())
}

fn reference_memory(
    program: &[ThumbInsn<'_>],
    initial: Aarch32GuestRegs,
    mut memory: TestMemory,
) -> (Aarch32GuestRegs, TestMemory, Option<usize>) {
    let mut cpu = Armv7Cpu::new();
    cpu.regs = initial.r;
    cpu.cpsr = Psr::from_u32(initial.cpsr);
    let decoder = Decoder::new(ExecutionState::Thumb);
    let mut fault_index = None;
    {
        let mut executor = Executor::new(&mut cpu, &mut memory);
        let mut pc = initial.r[15];
        for (index, item) in program.iter().enumerate() {
            executor.cpu.regs[15] = pc;
            let decoded = decoder.decode(item.bytes).unwrap();
            match executor.execute(&decoded) {
                ExecResult::Continue => {}
                ExecResult::MemoryFault(_) => {
                    fault_index = Some(index);
                    break;
                }
                other => panic!("unexpected {other:?}"),
            }
            pc = pc.wrapping_add(item.bytes.len() as u32);
        }
        executor.cpu.regs[15] = initial.r[15];
    }
    (
        Aarch32GuestRegs {
            r: cpu.regs,
            cpsr: cpu.cpsr.to_u32(),
        },
        memory,
        fault_index,
    )
}

fn run_memory_native_at(
    program: &[ThumbInsn<'_>],
    initial: Aarch32GuestRegs,
    mut memory: TestMemory,
    level: OptLevel,
) -> (Aarch32GuestRegs, TestMemory, u64) {
    let (exec, entry) = lower_configured_at(program, true, level);
    let mut regs = initial;
    let helpers = Aarch32MemHelpers {
        ctx: (&mut memory as *mut TestMemory) as u64,
        load_fn: test_load as usize as u64,
        store_fn: test_store as usize as u64,
    };
    let exit_pc = exec.run_aarch32_with_mem(entry, &mut regs, helpers);
    (regs, memory, exit_pc)
}

#[test]
fn mixed_t16_t32_scalar_program_executes_natively_on_x86_64() {
    let initial = initial_state();
    let expected = reference(PROGRAM, initial);
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        let (exec, entry) = lower_configured_at(PROGRAM, false, level);
        let mut actual = initial;
        exec.run_aarch32(entry, &mut actual);
        assert_eq!(actual, expected, "{level:?}");
        assert_eq!(actual.cpsr & (1 << 5), 1 << 5, "CPSR.T preserved");
    }
}

#[test]
fn t32_register_shifts_and_t16_selective_flags_match_interpreter() {
    fn encode(kind: u16, setflags: bool, dst: u8, src: u8, amount: u8) -> [u8; 4] {
        let op1 = (kind << 1) | u16::from(setflags);
        let hw1 = 0xfa00_u16 | (op1 << 4) | u16::from(src);
        let hw2 = 0xf000_u16 | (u16::from(dst) << 8) | u16::from(amount);
        let [a, b] = hw1.to_le_bytes();
        let [c, d] = hw2.to_le_bytes();
        [a, b, c, d]
    }

    for kind in 0_u16..4 {
        for setflags in [false, true] {
            for &(dst, src, amount) in &[(12usize, 13usize, 14usize), (13, 13, 14), (13, 13, 13)] {
                let bytes = encode(kind, setflags, dst as u8, src as u8, amount as u8);
                let program = [ThumbInsn {
                    bytes: &bytes,
                    asm: "T32 shift",
                }];
                let (exec, entry) = lower_configured_at(&program, false, OptLevel::O2);
                for &(val, count) in &[
                    (0x8000_0001u32, 0u32),
                    (0x8000_0001, 1),
                    (0x8000_0001, 31),
                    (0x8000_0001, 32),
                    (0x8000_0001, 33),
                    (0x8000_0001, 255),
                    (0x8000_0001, 256),
                    (0x7fff_ffff, 257),
                ] {
                    for nzcv in 0_u32..16 {
                        let mut initial = initial_state();
                        initial.r[src] = val;
                        initial.r[amount] = count;
                        initial.cpsr = (initial.cpsr & !0xf000_0000) | (nzcv << 28);
                        let expected = reference(&program, initial);
                        let mut actual = initial;
                        exec.run_aarch32(entry, &mut actual);
                        assert_eq!(
                            actual, expected,
                            "kind={kind} S={setflags} count={count} nzcv={nzcv:#x}"
                        );
                    }
                }
            }
        }
    }

    // T16 MVNS (AndNot with Imm(-1)), LSRS #32, ASRS #32, MULS (SF|ZF only).
    let t16_flags = [
        insn(&[0xc8, 0x43], "mvns r0,r1"),
        insn(&[0x12, 0x08], "lsrs r2,r2,#32"),
        insn(&[0x1b, 0x10], "asrs r3,r3,#32"),
        insn(&[0x64, 0x43], "muls r4,r4,r4"),
    ];
    for nzcv in 0_u32..16 {
        let mut init = initial_state();
        init.cpsr = (init.cpsr & !0xf000_0000) | (nzcv << 28);
        let expected = reference(&t16_flags, init);
        let (exec, entry) = lower_configured_at(&t16_flags, false, OptLevel::O2);
        let mut actual = init;
        exec.run_aarch32(entry, &mut actual);
        assert_eq!(actual, expected, "t16 selective flags nzcv={nzcv:#x}");
    }
}

#[test]
fn mixed_t16_t32_memory_ldm_stm_ldrd_strd_and_faults_match_interpreter() {
    let program = [
        insn(&[0x88, 0x56], "ldrsb r0,[r1,r2]"),
        insn(&[0x63, 0x5f], "ldrsh r3,[r4,r5]"),
        insn(&[0x01, 0x9e], "ldr r6,[sp,#4]"),
        insn(&[0xf8, 0x70], "strb r0,[r7,#3]"),
        insn(&[0xbb, 0x80], "strh r3,[r7,#4]"),
        insn(&[0xbe, 0x60], "str r6,[r7,#8]"),
        insn(&[0x59, 0xf8, 0x04, 0x8f], "ldr.w r8,[r9,#4]!"),
        insn(&[0x4a, 0xf8, 0x08, 0x89], "str.w r8,[r10],#-8"),
        insn(&[0x00, 0x48], "ldr r0,[pc,#0]"),
        insn(&[0x30, 0xb5], "push {r4,r5,lr}"),
        insn(&[0xbd, 0xe8, 0x30, 0x40], "pop.w {r4,r5,lr}"),
        insn(&[0xd8, 0xe9, 0x02, 0x01], "ldrd r0,r1,[r8,#8]"),
        insn(&[0xe9, 0xe9, 0x02, 0x01], "strd r0,r1,[r9,#8]!"),
    ];
    let mut initial = initial_state();
    initial.r[1] = 0x10;
    initial.r[2] = 1;
    initial.r[4] = 0x20;
    initial.r[5] = 2;
    initial.r[7] = 0x40;
    initial.r[8] = 0x20;
    initial.r[9] = 0x50;
    initial.r[10] = 0x70;
    initial.r[13] = 0x90;
    let memory = TestMemory::patterned();
    let (exp_r, exp_m, fault) = reference_memory(&program, initial, memory.clone());
    assert_eq!(fault, None);
    for level in [OptLevel::O0, OptLevel::O2] {
        let (act_r, act_m, exit_pc) =
            run_memory_native_at(&program, initial, memory.clone(), level);
        assert_eq!(act_r, exp_r, "{level:?}");
        assert_eq!(act_m.data, exp_m.data, "{level:?}");
        assert_eq!(exit_pc, 0, "{level:?}");
    }

    // Second-word fault on T32 LDRD preserves dst1, dst2, and writeback base.
    let ldrd = [insn(&[0xf8, 0xe9, 0x02, 0x01], "ldrd r0,r1,[r8,#8]!")];
    let mut init = initial_state();
    init.r[8] = 0x18;
    let mut m = TestMemory::patterned();
    m.fault_enabled = 1;
    m.fault_addr = 0x24;
    let (exp_r, exp_m, fault) = reference_memory(&ldrd, init, m.clone());
    assert_eq!(fault, Some(0));
    let (act_r, act_m, exit_pc) = run_memory_native_at(&ldrd, init, m, OptLevel::O2);
    assert_eq!(act_r, exp_r);
    assert_eq!(act_m.data, exp_m.data);
    assert_eq!(exit_pc, 0x8000);
}

struct ThumbCode {
    base: u64,
    bytes: Vec<u8>,
}

impl MemoryReader for ThumbCode {
    fn read(&self, addr: u64, size: usize) -> Result<Vec<u8>, SmirMemoryError> {
        let offset = addr
            .checked_sub(self.base)
            .and_then(|o| usize::try_from(o).ok())
            .ok_or(SmirMemoryError::OutOfBounds { addr })?;
        let end = offset
            .checked_add(size)
            .ok_or(SmirMemoryError::OutOfBounds { addr })?;
        self.bytes
            .get(offset..end)
            .map(<[u8]>::to_vec)
            .ok_or(SmirMemoryError::OutOfBounds { addr })
    }
}

fn thumb_native_cfg(bytes: &[u8], level: OptLevel) -> (ExecMem, usize) {
    const BASE: u64 = 0x8000;
    let memory = ThumbCode {
        base: BASE,
        bytes: bytes.to_vec(),
    };
    let mut lifter = ThumbLifter::new();
    let mut context = LiftContext::new(SourceArch::Thumb);
    let entry_block = lifter.lift_block(BASE, &memory, &mut context).unwrap();
    let entry = entry_block.id;
    let successors = entry_block.successors();
    let mut function = SmirFunction::new(FunctionId(0), entry, BASE);
    function.add_block(entry_block);
    let mut exits = HashMap::<BlockId, u64>::new();
    for successor in successors {
        if successor == entry || exits.contains_key(&successor) {
            continue;
        }
        let guest_pc = context
            .block_cache
            .iter()
            .find_map(|(&pc, &id)| (id == successor).then_some(pc))
            .unwrap();
        let mut exit = SmirBlock::new(successor, guest_pc);
        exit.set_terminator(Terminator::Return { values: Vec::new() });
        function.add_block(exit);
        exits.insert(successor, guest_pc);
    }
    optimize_function(&mut function, level);
    assert!(is_aarch32_x86_64_native_safe_excluding_with_mem(
        &function, &exits, false
    ));
    let mut lowerer = Aarch32X86_64Lowerer::new();
    lowerer.set_native_exits(exits);
    let lowered = lowerer.lower_function(&function).unwrap();
    let code = lowerer.finalize().unwrap();
    (ExecMem::new(&code).unwrap(), lowered.entry_offset)
}

#[test]
fn thumb_branches_cbz_cbnz_bl_blx_bx_and_loop_match_interpreter() {
    const NZCV_MASK: u32 = 0xf000_0000;
    // T16 conditional branches across all 14 conds and 16 NZCV states.
    for cond in 0_u16..14 {
        let bytes = (0xd001 | (cond << 8)).to_le_bytes();
        let (exec, entry) = thumb_native_cfg(&bytes, OptLevel::O2);
        for nzcv in 0_u32..16 {
            let mut initial = initial_state();
            initial.cpsr = (initial.cpsr & !NZCV_MASK) | (nzcv << 28);
            let mut cpu = Armv7Cpu::new();
            cpu.regs = initial.r;
            cpu.cpsr = Psr::from_u32(initial.cpsr);
            let mut mem = FlatMemory::new(0x10_000, 0);
            let mut ex = Executor::new(&mut cpu, &mut mem);
            let dec = Decoder::new(ExecutionState::Thumb).decode(&bytes).unwrap();
            let exp_exit = match ex.execute(&dec) {
                ExecResult::Continue => 0x8002,
                ExecResult::Branch(t) => u64::from(t),
                other => panic!("unexpected {other:?}"),
            };
            let mut act = initial;
            assert_eq!(exec.run_aarch32_until_exit(entry, &mut act), exp_exit);
            assert_eq!(act, initial);
        }
    }

    // T16 CBZ / CBNZ across r0..r7 and zero/nonzero values.
    for rn in 0_u16..8 {
        for base in [0xb100_u16, 0xb900_u16] {
            let bytes = (base | (1 << 3) | rn).to_le_bytes();
            let (exec, entry) = thumb_native_cfg(&bytes, OptLevel::O2);
            for val in [0_u32, 1, u32::MAX] {
                let mut init = initial_state();
                init.r[rn as usize] = val;
                let mut cpu = Armv7Cpu::new();
                cpu.regs = init.r;
                cpu.cpsr = Psr::from_u32(init.cpsr);
                let mut mem = FlatMemory::new(0x10_000, 0);
                let mut ex = Executor::new(&mut cpu, &mut mem);
                let dec = Decoder::new(ExecutionState::Thumb).decode(&bytes).unwrap();
                let exp_exit = match ex.execute(&dec) {
                    ExecResult::Continue => 0x8002,
                    ExecResult::Branch(t) => u64::from(t),
                    other => panic!("unexpected {other:?}"),
                };
                let mut act = init;
                assert_eq!(exec.run_aarch32_until_exit(entry, &mut act), exp_exit);
                assert_eq!(act, init);
            }
        }
    }

    // T32 BL, T32 BLX imm (Thumb->ARM), T16 BLX LR, T16 BX r2.
    let cases: &[&[u8]] = &[
        &[0x00, 0xf0, 0x00, 0xf8], // bl +0
        &[0x00, 0xf0, 0x00, 0xe8], // blx (Thumb->ARM)
        &[0xf0, 0x47],             // blx lr
        &[0x10, 0x47],             // bx r2
    ];
    for &bytes in cases {
        let (exec, entry) = thumb_native_cfg(bytes, OptLevel::O2);
        for target in [0_u32, 1, 0x9000, 0x9001] {
            let mut init = initial_state();
            init.r[2] = target;
            init.r[14] = target;
            let mut cpu = Armv7Cpu::new();
            cpu.regs = init.r;
            cpu.cpsr = Psr::from_u32(init.cpsr);
            let mut mem = FlatMemory::new(0x10_000, 0);
            let mut ex = Executor::new(&mut cpu, &mut mem);
            let dec = Decoder::new(ExecutionState::Thumb).decode(bytes).unwrap();
            let exp_pc = match ex.execute(&dec) {
                ExecResult::Branch(t) => u64::from(t),
                other => panic!("unexpected {other:?}"),
            };
            let exp = Aarch32GuestRegs {
                r: ex.cpu.regs,
                cpsr: ex.cpu.cpsr.to_u32(),
            };
            let mut act = init;
            let act_exit = exec.run_aarch32_exit(entry, &mut act);
            assert!(act_exit.exited);
            assert_eq!(act_exit.pc, exp_pc);
            assert_eq!(act, exp);
        }
    }

    // Countdown loop: subs r0, r0, #1; bne 0x8000
    let (exec, entry) = thumb_native_cfg(&[0x40, 0x1e, 0xfd, 0xd1], OptLevel::O2);
    let mut act = initial_state();
    act.r[0] = 6;
    assert_eq!(exec.run_aarch32_until_exit(entry, &mut act), 0x8004);
    assert_eq!(act.r[0], 0);
}

#[test]
fn aarch32_vcpu_thumb_hot_loop_and_arm_interworking_match_interpreter() {
    // Thumb loop at 0x1000 calling an ARM helper at 0x1100 via `blx r4` and
    // returning to Thumb via `bx lr` (`lr` has bit 0 set):
    //   0x1000: blx r4        (0x47a0) -> enters ARM at 0x1100
    //   0x1002: subs r0, #1   (0x3801)
    //   0x1004: bne 0x1000    (0xd1fc) -> -4 from pc+4(0x1008) = 0x1004? wait:
    //           PC at 0x1004 => PC+4 = 0x1008; offset = -8 => imm8 = -4 = 0xfc => 0xd1fc!
    //   0x1006: wfi           (0xbf30)
    // ARM helper at 0x1100:
    //   0x1100: add r1, r1, r0 (0xe081_1000)
    //   0x1104: bx lr          (0xe12f_ff1e)
    let thumb_code: [u8; 8] = [
        0xa0, 0x47, // blx r4
        0x01, 0x38, // subs r0, #1
        0xfc, 0xd1, // bne 0x1000
        0x30, 0xbf, // wfi
    ];
    let arm_code: [u32; 2] = [0xe081_1000, 0xe12f_ff1e];

    let run = |jit: bool| -> (CpuState, u64, u64) {
        let mem =
            Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
        mem.write_slice(&thumb_code, GuestAddress(0x1000)).unwrap();
        for (i, &w) in arm_code.iter().enumerate() {
            mem.write_slice(&w.to_le_bytes(), GuestAddress(0x1100 + 4 * i as u64))
                .unwrap();
        }
        let mut vcpu = Aarch32Vcpu::new(0, mem);
        vcpu.set_jit_enabled(jit);
        let mut st = match vcpu.get_state().unwrap() {
            CpuState::Aarch32(s) => s,
            _ => unreachable!(),
        };
        st.regs.pc = 0x1000;
        st.regs.cpsr |= 1 << 5; // Thumb state
        st.regs.r[0] = 150;
        st.regs.r[1] = 0;
        st.regs.r[4] = 0x1100; // ARM target (bit 0 == 0)
        vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
        let exit = vcpu.run().unwrap();
        assert!(matches!(exit, VcpuExit::Hlt));
        (
            vcpu.get_state().unwrap(),
            vcpu.instruction_count(),
            vcpu.jit_hits(),
        )
    };

    let (interp_s, interp_c, interp_h) = run(false);
    let (jit_s, jit_c, jit_h) = run(true);
    assert_eq!(interp_h, 0);
    assert!(
        jit_h >= 400,
        "expected hot Thumb<->ARM interworking loop to hit JIT, got {jit_h}"
    );
    assert_eq!(jit_c, interp_c);
    let (CpuState::Aarch32(js), CpuState::Aarch32(is)) = (&jit_s, &interp_s) else {
        unreachable!();
    };
    assert_eq!(js.regs.r, is.regs.r);
    assert_eq!(js.regs.sp, is.regs.sp);
    assert_eq!(js.regs.lr, is.regs.lr);
    assert_eq!(js.regs.pc, is.regs.pc);
    assert_eq!(js.regs.cpsr, is.regs.cpsr);
    assert_eq!(js.regs.spsr, is.regs.spsr);
    assert_eq!(js.regs.r[1], 150 * 151 / 2);
    assert_ne!(js.regs.cpsr & (1 << 5), 0, "must end in Thumb state");
}
