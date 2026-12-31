//! Operations of the host against the shared model, with operands at every
//! boundary and in every state of USR.
use super::super::super::float::{EVALUATED, OPERATIONS, ROUNDING};
use super::super::*;
use super::*;
use FloatOp::{Fused, Scalar};
use rax_model_hexagon::fp::FpStatus;

/// `{ r1:0 = op(r3:2,r5:4) ; jumpr r31 }` for each of `OPERATIONS`, as LLVM
/// 23 encodes it. Singles are in R0, R2 and R4, a comparison writes P0, and a
/// fused operation accumulates in R0.
const PACKETS: [u32; OPERATIONS.len()] = [
    0xeb024400, 0xeb024420, 0xeb424400, 0xe8024460, 0xe8824460, 0xef024480, 0xef0244a0, 0xef0244c0,
    0xef0244e0, 0xc7e24460, 0xc7e24480, 0xc7e24400, 0xd2e24400, 0xd2e24420, 0xd2e24440, 0xeb824420,
    0xeb824400, 0xe8c24460, 0xe8224460, 0x88024020, 0x84824000, 0x8b424000, 0x8b224000, 0x88424020,
    0x88224020, 0x84824040, 0x84824020, 0x80e24060, 0x80e24040, 0x8b824000, 0x8b824020, 0x8b624000,
    0x8b624020, 0x84824080, 0x848240c0, 0x84824060, 0x848240a0, 0x88824020, 0x88e24020, 0x88624020,
    0x88a24020, 0x80e24000, 0x80e240c0, 0x80e24020, 0x80e240e0,
];
const RETURN: u32 = 0x529f_c000;

/// Zeros, subnormals, the first normal exponents, numbers around one, odd
/// numbers whose products round, the limits of integers, the largest number,
/// infinities, and quiet and signaling NaNs.
const SINGLES: [u32; 38] = [
    0,
    1 << 31,
    1,
    0x807f_ffff,
    0x0080_0000,
    0x0080_0001,
    0x80ff_ffff,
    0x0100_0000,
    0x3dcc_cccd,
    0x3eff_ffff,
    0x3f00_0000,
    0xbf00_0001,
    0x3f7f_ffff,
    0x3f80_0000,
    0xbf80_0000,
    0x3f80_0001,
    0x3fc0_0000,
    0xc020_0000,
    0x4b00_0001,
    0xcb80_0000,
    0x4eff_ffff,
    0x4f00_0000,
    0xcf00_0000,
    0x4f7f_ffff,
    0x4f80_0000,
    0x5eff_ffff,
    0x5f00_0000,
    0xdf00_0000,
    0x5f7f_ffff,
    0x5f80_0000,
    0x7e80_0000,
    0x7f7f_ffff,
    0xff7f_ffff,
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_0000,
    0xffa0_0000,
    0x7f80_0001,
];

const DOUBLES: [u64; 37] = [
    0,
    1 << 63,
    1,
    0x800f_ffff_ffff_ffff,
    0x0010_0000_0000_0000,
    0x801f_ffff_ffff_ffff,
    0x0020_0000_0000_0000,
    0x3690_0000_0000_0001, // around the smallest single
    0x380f_ffff_ffff_ffff, // around the smallest normal single
    0x3810_0000_0000_0000,
    0x3820_0000_0000_0000,
    0x3fb9_9999_9999_999a,
    0x3fdf_ffff_ffff_ffff,
    0xbfe0_0000_0000_0000,
    0x3ff0_0000_0000_0000,
    0xbff0_0000_0000_0001,
    0x3ff0_0000_1000_0000, // between two singles
    0x3ff8_0000_0000_0000,
    0x4330_0000_0000_0001,
    0x41df_ffff_ffbf_ffff, // around 2^31
    0x41df_ffff_ffe0_0000,
    0x41e0_0000_0000_0000,
    0xc1e0_0000_0000_0000,
    0xc1e0_0000_0010_0000,
    0x41ef_ffff_ffe0_0000, // around 2^32
    0x41ef_ffff_fff0_0000,
    0x43df_ffff_ffff_ffff, // around 2^63
    0xc3e0_0000_0000_0000,
    0x43ef_ffff_ffff_ffff, // around 2^64
    0x47ef_ffff_e000_0000, // around the largest single
    0x47ef_ffff_f000_0000,
    0x7fef_ffff_ffff_ffff,
    0x7ff0_0000_0000_0000,
    0xfff0_0000_0000_0000,
    0x7ff8_0000_0000_0000,
    0xfff4_0000_0000_0000,
    0x7ff0_0000_0000_0001,
];

const INTEGERS: [u64; 16] = [
    0,
    1,
    u64::MAX,
    0x0100_0001,
    0x0100_0003,
    0x7fff_ffff,
    0x7fff_ffbf,
    0x8000_0000,
    0xffff_ffff,
    0x0020_0000_0000_0001,
    0xffdf_ffff_ffff_fffd,
    0x7fff_ffff_ffff_ffff,
    0x7fff_fdff_ffff_ffff,
    0x8000_0000_0000_0000,
    0x8000_0000_0000_0400,
    0x5555_5555_5555_5555,
];

struct Machine {
    region: Region,
    frame: RegionFrame,
    registers: HexagonRegisters,
}

impl Machine {
    const PC: u32 = 0x1000;

    fn new(number: usize) -> Self {
        let packet = [Some(PACKETS[number]), Some(RETURN), None, None];
        let mut registers = HexagonRegisters::default();
        registers.r[31] = 0x2000;
        let region = Region::compile(
            HexagonIsa::V68,
            Self::PC,
            &registers,
            Options::default(),
            0,
            &mut |pc| (pc == Self::PC).then_some(packet),
        );
        Self {
            region: region.expect("region"),
            frame: RegionFrame::default(),
            registers,
        }
    }

    /// The result and USR behind the operation.
    fn run(&mut self, op: FloatOp, operands: [u64; 3], usr: u32) -> (u64, u32) {
        let registers = &mut self.registers;
        for (first, value) in [2, 4, 0].into_iter().zip(operands) {
            registers.r[first] = value as u32;
            registers.r[first + 1] = (value >> 32) as u32;
        }
        registers.c[8] = usr;
        self.frame.load(registers);
        let end = self.region.run(&mut self.frame, 0, 10);
        assert_eq!(end, Some((1, RegionExit::Leave { pc: 0x2000 })));
        self.frame.store(registers, self.region.changed());
        let result = match op.shape().0 {
            Kind::Compare(_) => registers.p[0].into(),
            _ if op.wide() => u64::from(registers.r[1]) << 32 | u64::from(registers.r[0]),
            _ => registers.r[0].into(),
        };
        (result, registers.c[8])
    }
}

fn model(op: FloatOp, [a, b, c]: [u64; 3], usr: u32) -> (u64, u32) {
    let mut status = FpStatus::new(usr);
    let result = match op {
        Scalar(op) => status.eval(op, a, b),
        Fused { subtract, library } => status
            .fused(a as u32, b as u32, c as u32, subtract, library)
            .into(),
    };
    (result, usr | status.flags)
}

fn values(op: FloatOp) -> Vec<u64> {
    match op.shape() {
        (Kind::FromInteger { .. }, _) => INTEGERS.to_vec(),
        (_, true) => DOUBLES.to_vec(),
        _ => SINGLES.map(u64::from).to_vec(),
    }
}

/// USR in each rounding mode, with and without the flag of inexact results.
/// One of them has an unrelated flag.
fn states() -> impl Iterator<Item = u32> {
    [0, USR_FPINPF, USR_FPINPF | 1 << 3]
        .into_iter()
        .flat_map(|flags| (0..4).map(move |mode| flags | mode << ROUNDING.trailing_zeros()))
}

#[test]
fn every_operation_has_the_results_and_flags_of_the_model() {
    for (number, op) in OPERATIONS.into_iter().enumerate() {
        let mut machine = Machine::new(number);
        let values = values(op);
        let second = if op.operands() > 1 { &values[..] } else { &[0] };
        let third = if op.operands() > 2 { &values[..] } else { &[0] };
        for usr in states() {
            for &a in &values {
                for &b in second {
                    for &c in third {
                        let operands = [a, b, c];
                        assert_eq!(
                            machine.run(op, operands, usr),
                            model(op, operands, usr),
                            "{op:?} of {operands:#x?} with USR {usr:#x}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn only_special_operands_need_a_call() {
    if simd::Machine::select(None).is_none() {
        return;
    }
    let calls = || EVALUATED.with(|count| count.get());
    for (number, op) in OPERATIONS.into_iter().enumerate() {
        if !op.available() {
            continue;
        }
        let mut machine = Machine::new(number);
        let single = |value: f32| u64::from(value.to_bits());
        let [ordinary, zeros, special] = match op.shape() {
            (Kind::FromInteger { .. }, _) => [[1000, 0, 0]; 3],
            (_, true) => [
                [1.5, 0.1, 3.0].map(f64::to_bits),
                [0.0, -0.0, 0.0].map(f64::to_bits),
                [f64::NAN; 3].map(f64::to_bits),
            ],
            _ => [
                [1.5, 0.1, 3.0].map(single),
                [0.0, -0.0, 0.0].map(single),
                [f32::NAN; 3].map(single),
            ],
        };
        let before = calls();
        machine.run(op, ordinary, USR_FPINPF);
        assert_eq!(calls(), before, "{op:?} of ordinary numbers");
        machine.run(op, zeros, USR_FPINPF);
        let expected = before + usize::from(op.library());
        assert_eq!(calls(), expected, "{op:?} of zeros");
        machine.run(op, ordinary, 0);
        let expected = expected + usize::from(op.rounds());
        assert_eq!(calls(), expected, "{op:?} without a flag");
        if !matches!(op.shape().0, Kind::FromInteger { .. }) {
            let before = calls();
            machine.run(op, special, USR_FPINPF);
            assert_eq!(calls(), before + 1, "{op:?} of a NaN");
        }
    }
}
