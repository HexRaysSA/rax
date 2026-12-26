//! Checked memory access for V registers and register pairs on AArch64 hosts.
//!
//! Guest V registers are identity-mapped, so an inline fast-TLB hit is one host
//! load, store, `LDP`, or `STP` of the same registers. A miss, or a build
//! without the fast TLB, calls the helper through the state's V slots.

use super::fast_tlb::FastTlbAccess;
use super::*;

impl Aarch64Lowerer {
    pub(super) fn is_vector_register(vreg: VReg) -> bool {
        matches!(vreg, VReg::Arch(ArchReg::Arm(ArmReg::V(_))))
    }

    /// Lower a `VLoad` or `VStore` with MMU-translated access.
    pub(super) fn lower_checked_vector_access(
        &mut self,
        guest_pc: u64,
        register: VReg,
        addr: &Address,
        width: VecWidth,
        is_load: bool,
    ) -> Result<(), LowerError> {
        if !self.wide_fast_tlb_supported(addr) {
            return if is_load {
                self.emit_jit_vload_op(guest_pc, register, addr, width)
            } else {
                self.emit_jit_vstore_op(guest_pc, register, addr, width)
            };
        }
        let rt = Self::fp_reg(register)?;
        let bytes = Self::vec_width_bytes(width)?;
        // LDR/STR (unsigned offset): D has size=11 with opc=0L, and Q has
        // size=00 with opc=1L.
        let (size, opc) = if bytes == 16 {
            (0b00, 0b10)
        } else {
            (0b11, 0b00)
        };
        let probe = self.emit_fast_tlb_probe(guest_pc, addr, &[], bytes, 1, is_load)?;
        let opc = opc | u32::from(is_load);
        self.emit_simd_ldst_unsigned(rt, probe.host_addr(), size, opc, probe.offset());
        let access = if is_load {
            FastTlbAccess::VectorLoad {
                dst: register,
                width,
            }
        } else {
            FastTlbAccess::VectorStore {
                src: register,
                width,
            }
        };
        self.finish_fast_tlb_access(guest_pc, addr, probe, access);
        Ok(())
    }

    /// Lower a `LoadPair` or `StorePair` with MMU-translated access.
    pub(super) fn lower_checked_pair_access(
        &mut self,
        guest_pc: u64,
        registers: [VReg; 2],
        addr: &Address,
        width: MemWidth,
        is_load: bool,
    ) -> Result<(), LowerError> {
        if registers.into_iter().any(Self::is_vector_register) {
            return self.lower_checked_vector_pair(guest_pc, registers, addr, width, is_load);
        }
        let [first, second] = registers;
        if !self.atomic_pair_helpers {
            return if is_load {
                self.emit_jit_mem_load_pair_op(guest_pc, first, second, addr, width)
            } else {
                self.emit_jit_mem_store_pair_op(guest_pc, first, second, addr, width)
            };
        }
        if self.try_emit_fast_tlb_gpr_pair(guest_pc, registers, addr, width, is_load)? {
            return Ok(());
        }
        if is_load {
            self.emit_jit_atomic_pair_load(guest_pc, first, second, addr, width)
        } else {
            self.emit_jit_atomic_pair_store(guest_pc, first, second, addr, width)
        }
    }

    pub(super) fn lower_checked_vector_pair(
        &mut self,
        guest_pc: u64,
        registers: [VReg; 2],
        addr: &Address,
        width: MemWidth,
        is_load: bool,
    ) -> Result<(), LowerError> {
        let rt = Self::fp_reg(registers[0])?;
        let rt2 = Self::fp_reg(registers[1])?;
        // LDP/STP (signed offset) of S, D, and Q registers, without the L bit.
        let (opcode, bytes): (u32, u32) = match width {
            MemWidth::B4 => (0x2d00_0000, 4),
            MemWidth::B8 => (0x6d00_0000, 8),
            MemWidth::B16 => (0xad00_0000, 16),
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 vector pair width {other:?}"),
                });
            }
        };
        if is_load && rt == rt2 {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 LoadPair with equal destinations V{rt}"),
            });
        }
        // Only the pair helper checks both halves before it accesses either.
        if !self.atomic_pair_helpers {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 V-register pair without fault-atomic pair helpers".into(),
            });
        }
        if !self.wide_fast_tlb_supported(addr) {
            return self.emit_jit_vector_pair_op(guest_pc, registers, addr, width, is_load);
        }
        let probe = self.emit_fast_tlb_probe(guest_pc, addr, &[], 2 * bytes, 2, is_load)?;
        self.emit(
            opcode
                | (u32::from(is_load) << 22)
                | (probe.offset() << 15)
                | (u32::from(rt2) << 10)
                | (u32::from(probe.host_addr()) << 5)
                | u32::from(rt),
        );
        self.finish_fast_tlb_access(
            guest_pc,
            addr,
            probe,
            FastTlbAccess::VectorPair {
                registers,
                width,
                is_load,
            },
        );
        Ok(())
    }

    /// Call `vec_pair_load_fn` or `vec_pair_store_fn`
    /// `(state, addr, first, second, size) -> ok`. The spill publishes every V
    /// register to its slot, and the reload picks up what a load wrote there.
    pub(super) fn emit_jit_vector_pair_op(
        &mut self,
        guest_pc: u64,
        registers: [VReg; 2],
        addr: &Address,
        width: MemWidth,
        is_load: bool,
    ) -> Result<(), LowerError> {
        let first = Self::fp_reg(registers[0])?;
        let second = Self::fp_reg(registers[1])?;
        let size = width.bytes();
        let callback = if is_load {
            Aarch64GuestRegs::VEC_PAIR_LOAD_FN_OFFSET
        } else {
            Aarch64GuestRegs::VEC_PAIR_STORE_FN_OFFSET
        };

        self.emit_mem_helper_spill()?;
        if !self.mem_helper_fp_state {
            self.emit_simd_spill_all();
        }
        self.emit_push_scratch(30);
        self.emit_mem_helper_addr(addr)?; // x1 = addr
        self.emit_mov_reg(0, A64_STATE_REG, OpWidth::W64)?; // x0 = state
        self.emit_mov_imm(2, i64::from(first), OpWidth::W32)?;
        self.emit_mov_imm(3, i64::from(second), OpWidth::W32)?;
        self.emit_mov_imm(4, i64::from(size), OpWidth::W32)?;
        self.emit_ldst_unsigned(9, A64_STATE_REG, 3, 0b01, callback as u32 / 8);
        let null_fn = self.code.position();
        self.emit(0xb400_0000 | 9); // cbz x9, <null_fn>
        self.emit_blr_reg(9); // -> x0 = ok
        self.emit_pop_scratch(30);
        let refused = self.code.position();
        self.emit(0xb400_0000); // cbz x0, <refused>
        self.emit_vector_helper_reload()?;
        let done = self.code.position();
        self.emit(0x1400_0000); // b <done>

        self.patch_compare_branch_to_current(null_fn, 9, false)?;
        self.emit_pop_scratch(30);
        self.patch_compare_branch_to_current(refused, 0, false)?;
        self.emit_vector_helper_reload()?;
        self.emit_mem_fault_exit(guest_pc)?;
        self.patch_branch_to_current(done)
    }

    fn emit_vector_helper_reload(&mut self) -> Result<(), LowerError> {
        self.emit_mem_helper_reload()?;
        if !self.mem_helper_fp_state {
            self.emit_simd_reload_all();
        }
        Ok(())
    }
}
