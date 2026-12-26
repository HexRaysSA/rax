//! RVV execution with borrowed SMIR memory and explicitly forwarded scalar state.

use super::{ArchRegState, ExitReason, RvVectorState, SmirContext, SmirMemory};
use rax_model_riscv::vector::{VectorMemory, VectorUnit};
use rax_model_riscv::{Isa, Trap, Xlen, cause, decode};

struct VectorBus<'a>(&'a mut dyn SmirMemory);

impl VectorMemory for VectorBus<'_> {
    fn load(&mut self, address: u64, data: &mut [u8]) -> Result<(), Trap> {
        self.0.read(address, data).map_err(|_| Trap {
            cause: cause::LOAD_ACCESS_FAULT,
            tval: address,
        })
    }

    fn store(&mut self, address: u64, data: &[u8]) -> Result<(), Trap> {
        self.0.write(address, data).map_err(|_| Trap {
            cause: cause::STORE_ACCESS_FAULT,
            tval: address,
        })
    }
}

fn forward_rv_vector_scalar_state(ctx: &mut SmirContext, state: &RvVectorState) {
    let x: [u64; 32] = std::array::from_fn(|i| ctx.read_vreg(state.x_srcs[i]));
    let f: [u64; 32] = std::array::from_fn(|i| ctx.read_vreg(state.f_srcs[i]));
    let fcsr = ctx.read_vreg(state.fcsr_src);
    let vl = ctx.read_vreg(state.vl_src);
    let vtype = ctx.read_vreg(state.vtype_src);
    let vstart = ctx.read_vreg(state.vstart_src);
    let vcsr = ctx.read_vreg(state.vcsr_src);

    for i in 1..32usize {
        ctx.write_vreg(state.x_dsts[i], x[i]);
    }
    for i in 0..32usize {
        ctx.write_vreg(state.f_dsts[i], f[i]);
    }
    ctx.write_vreg(state.fcsr_dst, fcsr);
    ctx.write_vreg(state.vl_dst, vl);
    ctx.write_vreg(state.vtype_dst, vtype);
    ctx.write_vreg(state.vstart_dst, vstart);
    ctx.write_vreg(state.vcsr_dst, vcsr);
}

/// Illegal operations preserve input state. Vector memory faults publish the
/// completed elements and restart index before exiting at the guest PC.
pub(super) fn exec_rv_vector(
    ctx: &mut SmirContext,
    memory: &mut dyn SmirMemory,
    insn: u32,
    xlen: u8,
    guest_pc: u64,
    state: &RvVectorState,
) {
    let ArchRegState::RiscV(rv) = &ctx.arch_regs else {
        return;
    };
    let mut v_out = rv.v;
    let undefined = ExitReason::Undefined {
        addr: guest_pc,
        opcode: insn,
    };
    let width = match xlen {
        32 => Xlen::Rv32,
        64 => Xlen::Rv64,
        _ => {
            forward_rv_vector_scalar_state(ctx, state);
            ctx.request_exit(undefined);
            return;
        }
    };
    // The lifter has checked the extensions of the hart.
    let isa = Isa {
        xthead: true,
        ..Isa::rv64gc()
    };
    let decoded = decode(insn, width, &isa);
    if decoded.is_illegal() {
        forward_rv_vector_scalar_state(ctx, state);
        ctx.request_exit(undefined);
        return;
    }

    let mut x_out = std::array::from_fn(|i| ctx.read_vreg(state.x_srcs[i]) & width.mask());
    x_out[0] = 0;
    let mut f_out = std::array::from_fn(|i| ctx.read_vreg(state.f_srcs[i]));
    let vcsr = ctx.read_vreg(state.vcsr_src);
    let mut unit = VectorUnit {
        xlen: width,
        x: &mut x_out,
        f: &mut f_out,
        v: v_out
            .as_flattened_mut()
            .try_into()
            .expect("fixed RVV register file"),
        fcsr: ctx.read_vreg(state.fcsr_src) as u32 & 0xff,
        vl: ctx.read_vreg(state.vl_src),
        vtype: ctx.read_vreg(state.vtype_src),
        vstart: ctx.read_vreg(state.vstart_src),
        vxrm: (vcsr >> 1) & 3,
        vxsat: vcsr & 1,
        memory: &mut VectorBus(memory),
    };

    if let Err(trap) = unit.execute(&decoded) {
        let restart = unit.vstart;
        forward_rv_vector_scalar_state(ctx, state);
        if matches!(
            trap.cause,
            cause::LOAD_MISALIGNED
                | cause::LOAD_ACCESS_FAULT
                | cause::STORE_MISALIGNED
                | cause::STORE_ACCESS_FAULT
        ) {
            ctx.write_vreg(state.vstart_dst, restart);
            if let ArchRegState::RiscV(rv) = &mut ctx.arch_regs {
                rv.v = v_out;
                rv.vstart = restart;
            }
        }
        ctx.request_exit(undefined);
        return;
    }

    let fcsr_out = unit.fcsr;
    let vl_out = unit.vl;
    let vtype_out = unit.vtype;
    let vstart_out = unit.vstart;
    let vcsr_out = (unit.vxrm << 1) | unit.vxsat;

    for i in 1..32usize {
        ctx.write_vreg(state.x_dsts[i], x_out[i]);
    }
    for i in 0..32usize {
        ctx.write_vreg(state.f_dsts[i], f_out[i]);
    }
    ctx.write_vreg(state.fcsr_dst, fcsr_out as u64);
    ctx.write_vreg(state.vl_dst, vl_out);
    ctx.write_vreg(state.vtype_dst, vtype_out);
    ctx.write_vreg(state.vstart_dst, vstart_out);
    ctx.write_vreg(state.vcsr_dst, vcsr_out);

    if let ArchRegState::RiscV(rv) = &mut ctx.arch_regs {
        for i in 1..32u8 {
            rv.x[i as usize] = x_out[i as usize];
        }
        for i in 0..32u8 {
            rv.f[i as usize] = f_out[i as usize];
        }
        rv.fcsr = fcsr_out;
        rv.v = v_out;
        rv.vl = vl_out;
        rv.vtype = vtype_out;
        rv.vstart = vstart_out;
        rv.vcsr = vcsr_out;
    }
}
