//! End-to-end A32 instruction -> SMIR -> native x86-64 regressions and
//! production [`Aarch32Vcpu`] JIT differential tests.
#![cfg(all(feature = "smir-jit", target_arch = "x86_64"))]

use std::collections::HashMap;
use std::sync::Arc;

use rax::backend::emulator::aarch32::Aarch32Vcpu;
use rax::error::{Error, MemoryAccessKind};
use rax::isa::arm::aarch32::cpu::{ArmMemory, Armv7Cpu, FlatMemory, MemoryError, Psr};
use rax::isa::arm::aarch32::instructions::{ExecResult, Executor};
use rax::isa::arm::decoder::Aarch32Decoder;
use rax::smir::ir::memory::MemoryError as SmirMemoryError;
use rax::smir::ir::types::{BlockId, FunctionId, SourceArch};
use rax::smir::ir::{FunctionBuilder, SmirBlock, SmirFunction, Terminator};
use rax::smir::lift::aarch32::Aarch32Lifter;
use rax::smir::lift::{LiftContext, MemoryReader, SmirLifter};
use rax::smir::lower::SmirLowerer;
use rax::smir::lower::cross::aarch32_guest_to_x86_64_host::Aarch32X86_64Lowerer;
use rax::smir::lower::runtime::{
    A64LoadRet, Aarch32GuestRegs, Aarch32MemHelpers, ExecMem,
    is_aarch32_x86_64_native_safe_excluding, is_aarch32_x86_64_native_safe_excluding_with_mem,
};
use rax::smir::optimize::{OptLevel, optimize_function};
use rax::vm::vcpu::{CpuState, VCpu, VcpuExit};
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

const PROGRAM: [u32; 29] = [
    0xe081_0002, // add   r0,r1,r2
    0xe054_3385, // subs  r3,r4,r5,lsl #7
    0xe2a7_60ff, // adc   r6,r7,#255
    0xe0d9_800a, // sbcs  r8,r9,r10
    0xe26c_b007, // rsb   r11,r12,#7
    0xe002_14e3, // and   r1,r2,r3,ror #9
    0xe385_4102, // orr   r4,r5,#0x80000000
    0xe027_6008, // eor   r6,r7,r8
    0xe1ca_900b, // bic   r9,r10,r11
    0xe1a0_0241, // mov   r0,r1,asr #4
    0xe1e0_2003, // mvn   r2,r3
    0xe004_0695, // mul   r4,r5,r6
    0xe027_a998, // mla   r7,r8,r9,r10
    0xe06b_109c, // mls   r11,r12,r0,r1
    0xe081_0392, // umull r0,r1,r2,r3
    0xe0c5_4796, // smull r4,r5,r6,r7
    0xe16f_2f13, // clz   r2,r3
    0xe6bf_4f35, // rev   r4,r5
    0xe6ff_8f39, // rbit  r8,r9
    0xe7cb_021f, // bfc   r0,#4,#8
    0xe7cf_1412, // bfi   r1,r2,#8,#8
    0xe7e6_3654, // ubfx  r3,r4,#12,#7
    0xe7a7_5856, // sbfx  r5,r6,#16,#8
    0xe730_fa11, // udiv  r0,r1,r10
    0xe713_fb14, // sdiv  r3,r4,r11
    0xe30b_aeef, // movw  r10,#0xbeef
    0xe34c_aafe, // movt  r10,#0xcafe
    0xe15a_000b, // cmp   r10,r11
    0xe37c_0001, // cmn   r12,#1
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
        cpsr: 0xa80f_03d3,
    }
}

fn reference(program: &[u32], initial: Aarch32GuestRegs) -> Aarch32GuestRegs {
    let mut cpu = Armv7Cpu::new();
    cpu.regs = initial.r;
    cpu.cpsr = Psr::from_u32(initial.cpsr);
    let mut memory = FlatMemory::new(0x10_000, 0);
    let mut executor = Executor::new(&mut cpu, &mut memory);
    for &raw in program {
        let insn = Aarch32Decoder::decode(raw).expect("reference decode");
        assert!(
            matches!(executor.execute(&insn), ExecResult::Continue),
            "reference execution failed for {raw:#010x}"
        );
    }
    Aarch32GuestRegs {
        r: executor.cpu.regs,
        cpsr: executor.cpu.cpsr.to_u32(),
    }
}

fn lift_program(program: &[u32]) -> SmirFunction {
    let mut lifter = Aarch32Lifter::new();
    let mut context = LiftContext::new(SourceArch::Aarch32);
    let mut builder = FunctionBuilder::new(FunctionId(0), 0x8000);
    for (index, &raw) in program.iter().enumerate() {
        let pc = 0x8000 + index as u64 * 4;
        let result = lifter
            .lift_insn(pc, &raw.to_le_bytes(), &mut context)
            .unwrap_or_else(|error| panic!("lift {raw:#010x}: {error}"));
        assert!(!result.control_flow.ends_block());
        for op in result.ops {
            builder.push_op(pc, op.kind);
        }
    }
    builder.set_terminator(Terminator::Return { values: Vec::new() });
    builder.finish()
}

fn lower_at(program: &[u32], level: OptLevel) -> (ExecMem, usize) {
    let mut function = lift_program(program);
    optimize_function(&mut function, level);
    assert!(
        is_aarch32_x86_64_native_safe_excluding(&function, &HashMap::new()),
        "A32 scalar program at {level:?} must satisfy x86-64 native gate"
    );
    let mut lowerer = Aarch32X86_64Lowerer::new();
    let lowered = lowerer.lower_function(&function).expect("A32->x86 lower");
    let code = lowerer.finalize().expect("finalize");
    (ExecMem::new(&code).expect("ExecMem"), lowered.entry_offset)
}

fn lower_with_mem_at(program: &[u32], level: OptLevel) -> (ExecMem, usize) {
    let mut function = lift_program(program);
    optimize_function(&mut function, level);
    assert!(
        is_aarch32_x86_64_native_safe_excluding_with_mem(&function, &HashMap::new(), true),
        "A32 memory program at {level:?} must satisfy x86-64 memory gate"
    );
    let mut lowerer = Aarch32X86_64Lowerer::new();
    lowerer.set_mem_helpers(true);
    let lowered = lowerer.lower_function(&function).expect("A32->x86 lower");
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
            *byte = (index as u8) ^ 0x80;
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
    program: &[u32],
    initial: Aarch32GuestRegs,
    mut memory: TestMemory,
) -> (Aarch32GuestRegs, TestMemory, Option<usize>) {
    let mut cpu = Armv7Cpu::new();
    cpu.regs = initial.r;
    cpu.cpsr = Psr::from_u32(initial.cpsr);
    let mut fault_index = None;
    {
        let mut executor = Executor::new(&mut cpu, &mut memory);
        for (index, &raw) in program.iter().enumerate() {
            executor.cpu.regs[15] = initial.r[15].wrapping_add(4 * index as u32);
            let insn = Aarch32Decoder::decode(raw).expect("reference decode");
            match executor.execute(&insn) {
                ExecResult::Continue => {}
                ExecResult::MemoryFault(_) => {
                    fault_index = Some(index);
                    break;
                }
                other => panic!("reference memory failed for {raw:#010x}: {other:?}"),
            }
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
    program: &[u32],
    initial: Aarch32GuestRegs,
    mut memory: TestMemory,
    level: OptLevel,
) -> (Aarch32GuestRegs, TestMemory, u64) {
    let (exec, entry) = lower_with_mem_at(program, level);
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
fn a32_scalar_integer_program_executes_natively_on_x86_64() {
    let initial = initial_state();
    let expected = reference(&PROGRAM, initial);
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        let (exec, entry) = lower_at(&PROGRAM, level);
        let mut actual = initial;
        exec.run_aarch32(entry, &mut actual);
        assert_eq!(actual, expected, "scalar parity at {level:?}");
        assert_eq!(actual.r[15], initial.r[15]);
        assert_eq!(actual.cpsr & 0x0fff_ffff, initial.cpsr & 0x0fff_ffff);
    }
}

fn encode_a32_dp_register_shift(
    opcode: u8,
    set_flags: bool,
    rd: u8,
    rn: u8,
    rm: u8,
    rs: u8,
    shift: u8,
) -> u32 {
    0xe000_0000
        | (u32::from(opcode) << 21)
        | (u32::from(set_flags) << 20)
        | (u32::from(rn) << 16)
        | (u32::from(rd) << 12)
        | (u32::from(rs) << 8)
        | (u32::from(shift) << 5)
        | (1 << 4)
        | u32::from(rm)
}

#[test]
fn a32_data_processing_register_shift_matrix_matches_interpreter_at_o0_and_o2() {
    const NZCV_MASK: u32 = 0xf000_0000;
    let boundaries = [
        (0x8000_0001_u32, 0_u32),
        (0x8000_0001, 1),
        (0x7fff_ffff, 31),
        (0x8000_0000, 32),
        (u32::MAX, 33),
        (0x4000_0001, 255),
        (0x8000_0001, 256),
        (0x7fff_ffff, 257),
    ];

    for opcode in 0_u8..16 {
        let writes_result = !matches!(opcode, 8..=11);
        let uses_rn = !matches!(opcode, 13 | 15);
        let flag_modes: &[bool] = if writes_result {
            &[false, true]
        } else {
            &[true]
        };
        for &set_flags in flag_modes {
            for shift in 0_u8..4 {
                let rd = 0;
                let rn = if uses_rn { 1 } else { 0 };
                let raw = encode_a32_dp_register_shift(opcode, set_flags, rd, rn, 2, 3, shift);
                for level in [OptLevel::O0, OptLevel::O2] {
                    let (exec, entry) = lower_at(&[raw], level);
                    for &(rm, count) in &boundaries {
                        for nzcv in 0_u32..16 {
                            let mut initial = initial_state();
                            initial.r[0] = 0xaaaa_aaaa;
                            initial.r[1] = 0x7fff_ffff;
                            initial.r[2] = rm;
                            initial.r[3] = count;
                            initial.cpsr = (initial.cpsr & !NZCV_MASK) | (nzcv << 28);
                            let expected = reference(&[raw], initial);
                            let mut actual = initial;
                            exec.run_aarch32(entry, &mut actual);
                            assert_eq!(
                                actual, expected,
                                "opcode={opcode:#x} shift={shift} S={set_flags} rm={rm:#x} count={count:#x} NZCV={nzcv:#x} {level:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    for &(encoded_rd, encoded_rn, rm, rs) in &[
        (0_u8, 1_u8, 2_u8, 3_u8),
        (0, 0, 2, 3),
        (0, 1, 0, 3),
        (0, 1, 2, 0),
        (0, 1, 1, 3),
        (0, 1, 2, 1),
        (0, 1, 2, 2),
        (0, 0, 0, 0),
        (14, 13, 12, 11),
    ] {
        for opcode in 0_u8..16 {
            let writes_result = !matches!(opcode, 8..=11);
            let uses_rn = !matches!(opcode, 13 | 15);
            let rd = if writes_result { encoded_rd } else { 0 };
            let rn = if uses_rn { encoded_rn } else { 0 };
            let raw = encode_a32_dp_register_shift(opcode, true, rd, rn, rm, rs, 3);
            for level in [OptLevel::O0, OptLevel::O2] {
                let (exec, entry) = lower_at(&[raw], level);
                for nzcv in 0_u32..16 {
                    let mut initial = initial_state();
                    initial.r[rm as usize] = 0x8000_0021;
                    initial.r[rs as usize] = 33;
                    initial.cpsr = (initial.cpsr & !NZCV_MASK) | (nzcv << 28);
                    let expected = reference(&[raw], initial);
                    let mut actual = initial;
                    exec.run_aarch32(entry, &mut actual);
                    assert_eq!(
                        actual, expected,
                        "opcode={opcode:#x} aliases=({rd},{rn},{rm},{rs}) NZCV={nzcv:#x} {level:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn a32_bitfield_and_division_edge_cases_match_interpreter() {
    let bitfields = [
        0xe7cf_1411, // bfi  r1,r1,#8,#8
        0xe7df_701f, // bfc  r7,#0,#32
        0xe7ff_3054, // ubfx r3,r4,#0,#32
        0xe7bf_5056, // sbfx r5,r6,#0,#32
    ];
    let initial = initial_state();
    let expected = reference(&bitfields, initial);
    let (exec, entry) = lower_at(&bitfields, OptLevel::O2);
    let mut actual = initial;
    exec.run_aarch32(entry, &mut actual);
    assert_eq!(actual, expected);

    let divs = [
        0xe300_4000, // movw r4,#0
        0xe348_4000, // movt r4,#0x8000
        0xe30f_afff, // movw r10,#0xffff
        0xe34f_afff, // movt r10,#0xffff
        0xe713_fa14, // sdiv r3,r4,r10 -> INT32_MIN
        0xe3a0_a000, // mov  r10,#0
        0xe730_fa11, // udiv r0,r1,r10 -> 0
        0xe715_fa14, // sdiv r5,r4,r10 -> 0
    ];
    let expected = reference(&divs, initial);
    let (exec, entry) = lower_at(&divs, OptLevel::O2);
    let mut actual = initial;
    exec.run_aarch32(entry, &mut actual);
    assert_eq!(actual, expected);
    assert_eq!(actual.r[0], 0);
    assert_eq!(actual.r[3], i32::MIN as u32);
    assert_eq!(actual.r[5], 0);
}

#[test]
fn a32_memory_literal_writeback_wrap_and_fault_precision() {
    let mem_prog = [
        0xe591_0004, // ldr   r0,[r1,#4]
        0xe5d3_2002, // ldrb  r2,[r3,#2]
        0xe1d5_40b2, // ldrh  r4,[r5,#2]
        0xe1d7_60d1, // ldrsb r6,[r7,#1]
        0xe1d9_80f2, // ldrsh r8,[r9,#2]
        0xe59d_c004, // ldr   r12,[r13,#4]
        0xe58b_0004, // str   r0,[r11,#4]
        0xe5cb_6008, // strb  r6,[r11,#8]
        0xe1cb_80ba, // strh  r8,[r11,#10]
        0xe59f_0004, // ldr   r0,[pc,#4]
        0xe5b1_3004, // ldr   r3,[r1,#4]!
        0xe482_3004, // str   r3,[r2],#4
        0xe795_6107, // ldr   r6,[r5,r7,lsl #2]
    ];
    let mut initial = initial_state();
    initial.r[1] = 0x10;
    initial.r[2] = 0x58;
    initial.r[3] = 0x20;
    initial.r[5] = 0x30;
    initial.r[7] = 2;
    initial.r[9] = 0x50;
    initial.r[11] = 0x60;
    initial.r[13] = 0x70;
    let memory = TestMemory::patterned();
    let (expected_regs, expected_mem, fault) = reference_memory(&mem_prog, initial, memory.clone());
    assert_eq!(fault, None);
    for level in [OptLevel::O0, OptLevel::O2] {
        let (actual_regs, actual_mem, exit_pc) =
            run_memory_native_at(&mem_prog, initial, memory.clone(), level);
        assert_eq!(actual_regs, expected_regs, "{level:?}");
        assert_eq!(actual_mem.data, expected_mem.data, "{level:?}");
        assert_eq!(exit_pc, 0, "{level:?}");
    }

    // Wraparound modulo 2^32 + signed-load canonicalization into base reg.
    let wrap_prog = [
        0xe591_0008, // ldr   r0,[r1,#8]  (0xffff_fffc + 8 -> 4)
        0xe1d7_10d1, // ldrsb r1,[r7,#1]  (sign-extended negative byte)
        0xe591_2000, // ldr   r2,[r1]     (canonical 32-bit addr)
    ];
    let mut wrap_init = initial_state();
    wrap_init.r[1] = 0xffff_fffc;
    wrap_init.r[7] = 0x40;
    let (exp_r, _, fault) = reference_memory(&wrap_prog, wrap_init, memory.clone());
    assert_eq!(fault, None);
    let (act_r, act_m, exit_pc) = run_memory_native_at(&wrap_prog, wrap_init, memory, OptLevel::O2);
    assert_eq!(act_r, exp_r);
    assert_eq!(act_m.last_helper_addr, 0xffff_ffc1);
    assert_eq!(exit_pc, 0);

    // Faulting writeback load/store leaves base and dst untouched.
    for raw in [0xe5b1_0004_u32, 0xe5a1_0004] {
        let mut init = initial_state();
        init.r[1] = 0x20;
        let mut m = TestMemory::patterned();
        m.fault_enabled = 1;
        m.fault_addr = 0x24;
        let (exp_r, exp_m, fault) = reference_memory(&[raw], init, m.clone());
        assert_eq!(fault, Some(0));
        let (act_r, act_m, exit_pc) = run_memory_native_at(&[raw], init, m, OptLevel::O2);
        assert_eq!(act_r, exp_r);
        assert_eq!(act_m.data, exp_m.data);
        assert_eq!(exit_pc, 0x8000);
    }
}

#[test]
fn a32_load_writeback_index_alias_matches_direct_at_all_optimization_levels() {
    let cases = [
        (0xe7b2_0100, 3, 0, 0x4c),  // ldr r0, [r2, r0, lsl #2]!
        (0xe1a2_00d1, 0, 12, 0x50), // ldrd r0, r1, [r2, r1]!, fault on second word
    ];
    for (word, first, second, fault_addr) in cases {
        let mut initial = initial_state();
        initial.r[0] = first;
        initial.r[1] = second;
        initial.r[2] = 0x40;
        for faulting in [false, true] {
            let mut memory = TestMemory::patterned();
            memory.fault_enabled = u64::from(faulting);
            memory.fault_addr = fault_addr;
            let (expected, _, fault) = reference_memory(&[word], initial, memory.clone());
            assert_eq!(fault, faulting.then_some(0));
            assert_eq!(expected.r[2], if faulting { 0x40 } else { 0x4c });
            for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
                let (actual, _, exit_pc) =
                    run_memory_native_at(&[word], initial, memory.clone(), level);
                assert_eq!(actual, expected, "{word:#010x}, {level:?}, {fault:?}");
                assert_eq!(exit_pc, if faulting { 0x8000 } else { 0 });
            }
        }
    }
}

#[test]
fn a32_ldm_stm_push_pop_and_ldrd_strd_match_interpreter() {
    let prog = [
        0xe8a8_0015, // stmia r8!,{r0,r2,r4}
        0xe9a9_002a, // stmib r9!,{r1,r3,r5}
        0xe82a_0015, // stmda r10!,{r0,r2,r4}
        0xe92b_002a, // stmdb r11!,{r1,r3,r5}
        0xe92d_4030, // push  {r4,r5,lr}
        0xe8bd_4030, // pop   {r4,r5,lr}
        0xe1c8_00d0, // ldrd  r0,r1,[r8]
        0xe1e9_00f8, // strd  r0,r1,[r9,#8]!
        0xe0ca_20d8, // ldrd  r2,r3,[r10],#8
    ];
    let mut initial = initial_state();
    initial.r[8] = 0x20;
    initial.r[9] = 0x50;
    initial.r[10] = 0x80;
    initial.r[11] = 0xb0;
    initial.r[13] = 0xd0;
    let memory = TestMemory::patterned();
    let (exp_r, exp_m, fault) = reference_memory(&prog, initial, memory.clone());
    assert_eq!(fault, None);
    for level in [OptLevel::O0, OptLevel::O2] {
        let (act_r, act_m, exit_pc) = run_memory_native_at(&prog, initial, memory.clone(), level);
        assert_eq!(act_r, exp_r, "{level:?}");
        assert_eq!(act_m.data, exp_m.data, "{level:?}");
        assert_eq!(exit_pc, 0, "{level:?}");
    }

    // Second-word fault on LDRD preserves dst1, dst2, and writeback base.
    let mut init = initial_state();
    init.r[8] = 0x18;
    let mut m = TestMemory::patterned();
    m.fault_enabled = 1;
    m.fault_addr = 0x24;
    let ldrd = [0xe1e8_00d8]; // ldrd r0,r1,[r8,#8]!
    let (exp_r, exp_m, fault) = reference_memory(&ldrd, init, m.clone());
    assert_eq!(fault, Some(0));
    let (act_r, act_m, exit_pc) = run_memory_native_at(&ldrd, init, m, OptLevel::O2);
    assert_eq!(act_r, exp_r);
    assert_eq!(act_m.data, exp_m.data);
    assert_eq!(act_r.r[8], 0x18);
    assert_eq!(exit_pc, 0x8000);
}

struct A32Code {
    base: u64,
    bytes: Vec<u8>,
}

impl A32Code {
    fn new(base: u64, words: &[u32]) -> Self {
        Self {
            base,
            bytes: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }
}

impl MemoryReader for A32Code {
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

fn a32_native_cfg(words: &[u32], level: OptLevel) -> (ExecMem, usize) {
    const BASE: u64 = 0x8000;
    let memory = A32Code::new(BASE, words);
    let mut lifter = Aarch32Lifter::new();
    let mut context = LiftContext::new(SourceArch::Aarch32);
    let entry_block = lifter
        .lift_block(BASE, &memory, &mut context)
        .expect("lift A32 CFG");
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
            .expect("successor PC");
        let mut exit = SmirBlock::new(successor, guest_pc);
        exit.set_terminator(Terminator::Return { values: Vec::new() });
        function.add_block(exit);
        exits.insert(successor, guest_pc);
    }
    optimize_function(&mut function, level);
    assert!(is_aarch32_x86_64_native_safe_excluding(&function, &exits));

    let mut lowerer = Aarch32X86_64Lowerer::new();
    lowerer.set_native_exits(exits);
    let lowered = lowerer.lower_function(&function).expect("lower A32 CFG");
    let code = lowerer.finalize().expect("finalize");
    (ExecMem::new(&code).expect("ExecMem"), lowered.entry_offset)
}

#[test]
fn a32_branches_calls_interworking_and_countdown_loop_match_interpreter() {
    const NZCV_MASK: u32 = 0xf000_0000;
    // All 14 conditions across all 16 NZCV states.
    for condition in 0_u32..14 {
        let raw = (condition << 28) | 0x0a00_0000;
        let (exec, entry) = a32_native_cfg(&[raw], OptLevel::O2);
        for nzcv in 0_u32..16 {
            let mut initial = initial_state();
            initial.cpsr = (initial.cpsr & !NZCV_MASK) | (nzcv << 28);
            let mut cpu = Armv7Cpu::new();
            cpu.regs = initial.r;
            cpu.cpsr = Psr::from_u32(initial.cpsr);
            let mut mem = FlatMemory::new(0x10_000, 0);
            let mut ex = Executor::new(&mut cpu, &mut mem);
            let dec = Aarch32Decoder::decode(raw).unwrap();
            let expected_exit = match ex.execute(&dec) {
                ExecResult::Continue => 0x8004,
                ExecResult::Branch(t) => u64::from(t),
                other => panic!("unexpected {other:?}"),
            };
            let mut actual = initial;
            let actual_exit = exec.run_aarch32_until_exit(entry, &mut actual);
            assert_eq!(actual_exit, expected_exit);
            assert_eq!(actual, initial);
        }
    }

    // Direct BL, BLX imm (ARM->Thumb), BLX reg (incl. BLX LR), BX reg.
    for raw in [
        0xeb00_0002_u32, // bl +8
        0xfa00_0000,     // blx (thumb)
        0xfbff_dffe,     // blx to 2
        0xe12f_ff3e,     // blx lr
        0xe12f_ff12,     // bx r2
    ] {
        let (exec, entry) = a32_native_cfg(&[raw], OptLevel::O2);
        for target in [0_u32, 1, 0x9000, 0x9001] {
            let mut initial = initial_state();
            initial.r[2] = target;
            initial.r[14] = target;
            let mut cpu = Armv7Cpu::new();
            cpu.regs = initial.r;
            cpu.cpsr = Psr::from_u32(initial.cpsr);
            let mut mem = FlatMemory::new(0x10_000, 0);
            let mut ex = Executor::new(&mut cpu, &mut mem);
            let dec = Aarch32Decoder::decode(raw).unwrap();
            let exp_pc = match ex.execute(&dec) {
                ExecResult::Branch(t) => u64::from(t),
                other => panic!("unexpected {other:?}"),
            };
            let exp = Aarch32GuestRegs {
                r: ex.cpu.regs,
                cpsr: ex.cpu.cpsr.to_u32(),
            };
            let mut act = initial;
            let act_exit = exec.run_aarch32_exit(entry, &mut act);
            assert!(act_exit.exited);
            assert_eq!(act_exit.pc, exp_pc);
            assert_eq!(act, exp);
        }
    }

    // Countdown loop: subs r0, r0, #1; bne 0x8000
    let loop_words = [0xe250_0001_u32, 0x1aff_fffd];
    let (exec, entry) = a32_native_cfg(&loop_words, OptLevel::O2);
    let mut act = initial_state();
    act.r[0] = 5;
    let exit_pc = exec.run_aarch32_until_exit(entry, &mut act);
    assert_eq!(exit_pc, 0x8008);
    assert_eq!(act.r[0], 0);
}

#[test]
fn aarch32_vcpu_hot_loop_jit_matches_interpreter_and_handles_smc_faults_and_context() {
    // Hot A32 loop computing sum + memory store/load + LDRD/STRD, ending in WFI.
    let prog: [u32; 7] = [
        0xe081_1000, // add   r1, r1, r0
        0xe582_1000, // str   r1, [r2]
        0xe592_3000, // ldr   r3, [r2]
        0xe1c2_40d0, // ldrd  r4, r5, [r2]
        0xe250_0001, // subs  r0, r0, #1
        0x1aff_fff9, // bne   0x1000 (pc+8 - 28 = -20 = -5 words -> back to idx 0)
        0xe320_f003, // wfi
    ];

    let run_vcpu = |jit: bool| -> (CpuState, u64, u64, Vec<u8>) {
        let mem =
            Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
        for (i, &w) in prog.iter().enumerate() {
            mem.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
                .unwrap();
        }
        mem.write_slice(&0x1234_5678u32.to_le_bytes(), GuestAddress(0x2004))
            .unwrap();
        let mut vcpu = Aarch32Vcpu::new(0, mem);
        vcpu.set_jit_enabled(jit);
        let mut st = match vcpu.get_state().unwrap() {
            CpuState::Aarch32(s) => s,
            _ => unreachable!(),
        };
        st.regs.pc = 0x1000;
        st.regs.r[0] = 200; // exceeds threshold=64 so hot loop runs on JIT
        st.regs.r[1] = 0;
        st.regs.r[2] = 0x2000;
        vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
        let exit = vcpu.run().unwrap();
        assert!(matches!(exit, VcpuExit::Hlt));
        let ctx = vcpu.save_context().unwrap();
        (
            vcpu.get_state().unwrap(),
            vcpu.instruction_count(),
            vcpu.jit_hits(),
            ctx,
        )
    };

    let (interp_state, interp_cnt, interp_hits, interp_ctx) = run_vcpu(false);
    let (jit_state, jit_cnt, jit_hits, jit_ctx) = run_vcpu(true);

    assert_eq!(interp_hits, 0);
    assert!(
        jit_hits >= 600,
        "expected hot A32 loop to retire mostly on JIT, got {jit_hits}"
    );
    assert_eq!(jit_cnt, interp_cnt);
    let (CpuState::Aarch32(js), CpuState::Aarch32(is)) = (&jit_state, &interp_state) else {
        unreachable!();
    };
    assert_eq!(js.regs.r, is.regs.r);
    assert_eq!(js.regs.sp, is.regs.sp);
    assert_eq!(js.regs.lr, is.regs.lr);
    assert_eq!(js.regs.pc, is.regs.pc);
    assert_eq!(js.regs.cpsr, is.regs.cpsr);
    assert_eq!(js.regs.spsr, is.regs.spsr);
    assert_eq!(
        jit_ctx, interp_ctx,
        "serialized Aarch32 context must match byte-for-byte"
    );

    // Verify self-modifying code / external RAM mutation invalidates cached entry.
    let mem = Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
    // Loop: add r1, r1, #1 ; subs r0, r0, #1 ; bne 0x1000 ; wfi
    let smc_prog: [u32; 4] = [0xe281_1001, 0xe250_0001, 0x1aff_fffc, 0xe320_f003];
    for (i, &w) in smc_prog.iter().enumerate() {
        mem.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
            .unwrap();
    }
    let mut vcpu = Aarch32Vcpu::new(0, mem.clone());
    vcpu.set_jit_enabled(true);
    let mut st = match vcpu.get_state().unwrap() {
        CpuState::Aarch32(s) => s,
        _ => unreachable!(),
    };
    st.regs.pc = 0x1000;
    st.regs.r[0] = 100;
    st.regs.r[1] = 0;
    vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
    assert!(matches!(vcpu.run().unwrap(), VcpuExit::Hlt));
    assert!(vcpu.jit_hits() > 0);
    // Patch instruction at 0x1000 to `add r1, r1, #2` without calling clear_jit_cache!
    mem.write_slice(&0xe281_1002u32.to_le_bytes(), GuestAddress(0x1000))
        .unwrap();
    let mut st2 = match vcpu.get_state().unwrap() {
        CpuState::Aarch32(s) => s,
        _ => unreachable!(),
    };
    st2.regs.pc = 0x1000;
    st2.regs.r[0] = 10;
    st2.regs.r[1] = 0;
    // Wake and run without calling set_state (which clears cache): use wake + set_current_pc
    vcpu.wake();
    vcpu.set_current_pc(0x1000).unwrap();
    // Run 100 iterations by running 1 step of patched 0x1000 directly!
    let prev_r1 = match vcpu.get_state().unwrap() {
        CpuState::Aarch32(s) => s.regs.r[1],
        _ => unreachable!(),
    };
    vcpu.step_insn().unwrap();
    let next_r1 = match vcpu.get_state().unwrap() {
        CpuState::Aarch32(s) => s.regs.r[1],
        _ => unreachable!(),
    };
    assert_eq!(
        next_r1,
        prev_r1 + 2,
        "byte verification must detect patched code RAM immediately"
    );

    // Verify hot JIT memory fault reports exact GuestAccess fault without advancing PC or insn_count.
    let mem_f = Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
    // Loop: ldr r3, [r2] ; subs r0, r0, #1 ; bne 0x1000 ; mov r2, #0x5000 ; ldr r3, [r2]
    let fault_prog: [u32; 5] = [
        0xe592_3000, // ldr r3, [r2]
        0xe250_0001, // subs r0, r0, #1
        0x1aff_fffc, // bne 0x1000
        0xe3a0_2a05, // mov r2, #0x5000 (unmapped!)
        0xeaff_fffa, // b 0x1000 (re-executes hot compiled `ldr r3, [r2]` at 0x1000!)
    ];
    for (i, &w) in fault_prog.iter().enumerate() {
        mem_f
            .write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
            .unwrap();
    }
    let mut vcpu_f = Aarch32Vcpu::new(0, mem_f);
    vcpu_f.set_jit_enabled(true);
    let mut sf = match vcpu_f.get_state().unwrap() {
        CpuState::Aarch32(s) => s,
        _ => unreachable!(),
    };
    sf.regs.pc = 0x1000;
    sf.regs.r[0] = 80;
    sf.regs.r[2] = 0x2000;
    vcpu_f.set_state(&CpuState::Aarch32(sf)).unwrap();
    let err = vcpu_f.run().unwrap_err();
    match err {
        Error::GuestAccess(f) => {
            assert_eq!(f.address, 0x5000);
            assert_eq!(f.access, MemoryAccessKind::Read);
        }
        other => panic!("expected GuestAccess fault at 0x5000, got {other:?}"),
    }
    assert_eq!(
        vcpu_f.current_pc(),
        0x1000,
        "faulting PC must stay at 0x1000"
    );
    assert!(
        vcpu_f.jit_hits() > 0,
        "hot LDR must have executed on JIT before faulting"
    );
}

#[test]
fn prev6_arm926ejs_vcpu_jit_preserves_unaligned_rotation_and_rejects_post_v5() {
    use rax::config::Aarch32Isa;

    let mem_jit =
        Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x8000)]).unwrap());
    let mem_int =
        Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x8000)]).unwrap());

    // Write sentinel word `0x1122_3344` at `0x2000`; unaligned `LDR` from `0x2001` on ARM926EJ-S
    // (`SCTLR.A = 0`) MUST rotate right by 8 bits -> `0x4411_2233`!
    // Hot loop (`120` iterations > `A32_JIT_HOT_THRESHOLD = 64`) mixes:
    // - JIT-compiled ARMv5 `CLZ`, `ADD`, `EOR`, `SUBS`, `BNE`
    // - Interpreter-routed pre-v6 unaligned `LDR r4, [r2]` (`0x2001` -> `0x4411_2233`)
    // - `MRC p15, 0, r5, c0, c0, 0` (`MIDR = 0x4106_9265`)
    // - `MCR p15, 0, r0, c7, c0, 4` (ARMv5 `WFI` -> `VcpuExit::Hlt`)
    let prog: [u32; 8] = [
        0xE16F_3F11, // 0x1000: clz  r3, r1
        0xE081_1083, // 0x1004: add  r1, r1, r3, lsl #1
        0xE592_4000, // 0x1008: ldr  r4, [r2]        (unaligned 0x2001 -> rotated 0x4411_2233!)
        0xE021_1004, // 0x100C: eor  r1, r1, r4
        0xE250_0001, // 0x1010: subs r0, r0, #1
        0x1AFF_FFF9, // 0x1014: bne  0x1000
        0xEE10_5F10, // 0x1018: mrc  p15, 0, r5, c0, c0, 0 (MIDR)
        0xEE07_0F90, // 0x101C: mcr  p15, 0, r0, c7, c0, 4 (ARMv5 WFI)
    ];
    for m in [&mem_jit, &mem_int] {
        m.write_slice(&0x1122_3344u32.to_le_bytes(), GuestAddress(0x2000))
            .unwrap();
        m.write_slice(&0x5566_7788u32.to_le_bytes(), GuestAddress(0x2004))
            .unwrap();
        for (idx, &w) in prog.iter().enumerate() {
            m.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + (idx as u64) * 4))
                .unwrap();
        }
    }

    let mut vcpu_jit = Aarch32Vcpu::new(0, mem_jit);
    vcpu_jit.configure_isa(Aarch32Isa::V5TEJ);
    vcpu_jit.set_jit_enabled(true);

    let mut vcpu_int = Aarch32Vcpu::new(0, mem_int);
    vcpu_int.configure_isa(Aarch32Isa::V5TEJ);
    vcpu_int.set_jit_enabled(false);

    for v in [&mut vcpu_jit, &mut vcpu_int] {
        let CpuState::Aarch32(mut st) = v.get_state().unwrap() else {
            unreachable!()
        };
        st.regs.pc = 0x1000;
        st.regs.r[0] = 120;
        st.regs.r[1] = 0x00AB_CDEF;
        st.regs.r[2] = 0x2001; // Unaligned (+1)!
        v.set_state(&CpuState::Aarch32(st)).unwrap();
    }

    assert!(matches!(vcpu_jit.run().unwrap(), VcpuExit::Hlt));
    assert!(matches!(vcpu_int.run().unwrap(), VcpuExit::Hlt));
    assert!(
        vcpu_jit.jit_hits() > 0,
        "ARM926EJ-S hot CLZ/ALU/branch loop must execute natively on x86-64 JIT"
    );

    let (CpuState::Aarch32(sj), CpuState::Aarch32(si)) =
        (vcpu_jit.get_state().unwrap(), vcpu_int.get_state().unwrap())
    else {
        unreachable!()
    };
    assert_eq!(sj.regs.r, si.regs.r);
    assert_eq!(sj.regs.pc, si.regs.pc);
    assert_eq!(sj.regs.cpsr, si.regs.cpsr);
    assert_eq!(
        sj.regs.r[4], 0x4411_2233,
        "pre-v6 unaligned LDR rotation preserved"
    );
    assert_eq!(sj.regs.r[5], 0x4106_9265, "ARM926EJ-S MIDR preserved");

    // Verify fail-closed post-v5 rejection even after warming past hot threshold:
    // Place Undefined vector handler `MCR p15, 0, r0, c7, c0, 4` (`WFI`) at `0x0000_0004`,
    // and execute `MOVW r0, #0x1234` (`0xE301_0234`, ARMv6T2+) 80 times on `V5TEJ`:
    let mem_u = Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
    mem_u
        .write_slice(&0xEE07_0F90u32.to_le_bytes(), GuestAddress(0x0004))
        .unwrap(); // Undefined vector -> WFI!
    mem_u
        .write_slice(&0xE301_0234u32.to_le_bytes(), GuestAddress(0x1000))
        .unwrap(); // movw r0, #0x1234 (UNDEFINED on ARM926EJ-S!)
    let mut vcpu_u = Aarch32Vcpu::new(0, mem_u);
    vcpu_u.configure_isa(Aarch32Isa::V5TEJ);
    vcpu_u.set_jit_enabled(true);
    for _ in 0..80 {
        vcpu_u.wake();
        let CpuState::Aarch32(mut st) = vcpu_u.get_state().unwrap() else {
            unreachable!()
        };
        st.regs.pc = 0x1000;
        st.regs.r[0] = 0xCAFE_BABE;
        // Use set_current_pc rather than set_state so the JIT hotness table is NOT cleared!
        let _ = st;
        vcpu_u.set_current_pc(0x1000).unwrap();
        assert!(matches!(vcpu_u.run().unwrap(), VcpuExit::Hlt));
        assert_eq!(
            vcpu_u.current_pc(),
            0x0008,
            "must vector to Undefined 0x04 -> WFI -> 0x08"
        );
    }
    assert_eq!(
        vcpu_u.jit_compiles(),
        0,
        "ARMv6T2 MOVW must never compile into native code on ARM926EJ-S"
    );
}
