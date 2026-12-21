//! GDB register packets for RV64.

pub fn pack_rv64_user(cpu: &crate::riscv64::RvUserCpu) -> Vec<u8> {
    let mut out = Vec::with_capacity(33 * 8);
    for i in 0..32u8 {
        out.extend_from_slice(&cpu.core().x(i).to_le_bytes());
    }
    out.extend_from_slice(&cpu.pc().to_le_bytes());
    out
}

pub fn unpack_rv64_user(cpu: &mut crate::riscv64::RvUserCpu, data: &[u8]) -> bool {
    if data.len() < 33 * 8 {
        return false;
    }
    for i in 1..32usize {
        let val = u64::from_le_bytes(data[i * 8..(i + 1) * 8].try_into().unwrap());
        cpu.core_mut().set_x(i as u8, val);
    }
    let pc = u64::from_le_bytes(data[32 * 8..33 * 8].try_into().unwrap());
    cpu.core_mut().set_pc(pc);
    true
}
