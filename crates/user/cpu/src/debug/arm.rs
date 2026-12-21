//! GDB register packets for AArch32 and AArch64.

pub fn pack_a64_user(cpu: &crate::aarch64::A64UserCpu) -> Vec<u8> {
    use rax_model_arm::common::cpu::ArmCpu;
    let core = cpu.core();
    let mut out = Vec::with_capacity(33 * 8 + 4);
    for i in 0..31u8 {
        out.extend_from_slice(&core.get_x(i).to_le_bytes());
    }
    out.extend_from_slice(&core.get_sp().to_le_bytes());
    out.extend_from_slice(&core.get_pc().to_le_bytes());
    out.extend_from_slice(&(core.get_pstate().to_pstate() as u32).to_le_bytes());
    out
}

pub fn unpack_a64_user(cpu: &mut crate::aarch64::A64UserCpu, data: &[u8]) -> bool {
    use rax_model_arm::common::cpu::{ArmCpu, ProcessorState};
    if data.len() < 33 * 8 + 4 {
        return false;
    }
    let core = cpu.core_mut();
    for i in 0..31usize {
        let val = u64::from_le_bytes(data[i * 8..(i + 1) * 8].try_into().unwrap());
        core.set_x(i as u8, val);
    }
    let sp = u64::from_le_bytes(data[31 * 8..32 * 8].try_into().unwrap());
    let pc = u64::from_le_bytes(data[32 * 8..33 * 8].try_into().unwrap());
    let cpsr = u32::from_le_bytes(data[33 * 8..33 * 8 + 4].try_into().unwrap());
    core.set_current_sp(sp);
    core.set_pc(pc);
    core.set_pstate(ProcessorState::from_pstate(u64::from(cpsr)));
    true
}

pub fn pack_a32_user(cpu: &crate::aarch32::A32UserCpu) -> Vec<u8> {
    let mut out = Vec::with_capacity(17 * 4);
    for r in cpu.core().regs {
        out.extend_from_slice(&r.to_le_bytes());
    }
    out.extend_from_slice(&cpu.core().cpsr.to_u32().to_le_bytes());
    out
}

pub fn unpack_a32_user(cpu: &mut crate::aarch32::A32UserCpu, data: &[u8]) -> bool {
    if data.len() < 17 * 4 {
        return false;
    }
    for i in 0..16 {
        cpu.core_mut().regs[i] = u32::from_le_bytes(data[i * 4..(i + 1) * 4].try_into().unwrap());
    }
    let cpsr = u32::from_le_bytes(data[16 * 4..17 * 4].try_into().unwrap());
    cpu.core_mut().cpsr = rax_isa_arm::aarch32::cpu::Psr::from_u32(cpsr);
    true
}
