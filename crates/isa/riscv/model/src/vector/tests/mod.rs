mod single_width;

use super::{VLENB, VectorMemory, VectorUnit};
use crate::{Isa, Trap, Xlen, cause, decode};

struct LoadTrace<'a> {
    addresses: &'a mut Vec<u64>,
    fault: Option<u64>,
}

impl VectorMemory for LoadTrace<'_> {
    fn load(&mut self, address: u64, data: &mut [u8]) -> Result<(), Trap> {
        self.addresses.push(address);
        if self.fault == Some(address) {
            return Err(Trap {
                cause: cause::LOAD_PAGE_FAULT,
                tval: address,
            });
        }

        data.copy_from_slice(&(address as u32).to_le_bytes());
        Ok(())
    }

    fn store(&mut self, _: u64, _: &[u8]) -> Result<(), Trap> {
        panic!("a unit-stride load must not write memory");
    }
}

#[test]
fn moves_reject_register_groups_that_are_not_aligned() {
    let execute = |word: u32, vtype: u64| {
        let mut trace = Vec::new();
        let mut memory = LoadTrace {
            addresses: &mut trace,
            fault: None,
        };
        let mut unit = VectorUnit {
            xlen: Xlen::Rv64,
            x: &mut [0; 32],
            f: &mut [0; 32],
            v: &mut [0; 32 * VLENB as usize],
            fcsr: 0,
            vl: 1,
            vtype,
            vstart: 0,
            vxrm: 0,
            vxsat: 0,
            memory: &mut memory,
        };
        unit.execute(&decode(word, Xlen::Rv64, &Isa::rv64gc()))
    };
    let move_vector = |vd: u32, vs1: u32| 0x5e00_0057 | (vs1 << 15) | (vd << 7);
    const M1: u64 = 0x10;
    const M4: u64 = 0x12;
    execute(move_vector(1, 3), M1).unwrap();
    execute(move_vector(4, 8), M4).unwrap();
    // vmv.v.i v2, 0 and vmv.v.v with an odd destination or source.
    for word in [0x5e00_3157, move_vector(5, 8), move_vector(4, 9)] {
        let trap = execute(word, M4).unwrap_err();
        assert_eq!(trap.cause, cause::ILLEGAL_INSTR, "{word:#x}");
    }
}

#[test]
fn narrowing_shifts_reject_reserved_amount_groups() {
    let execute = |vd: u32, vs2: u32, vs1: u32| {
        let mut trace = Vec::new();
        let mut memory = LoadTrace {
            addresses: &mut trace,
            fault: None,
        };
        let mut unit = VectorUnit {
            xlen: Xlen::Rv64,
            x: &mut [0; 32],
            f: &mut [0; 32],
            v: &mut [0; 32 * VLENB as usize],
            fcsr: 0,
            vl: 1,
            // SEW=8, LMUL=2
            vtype: 0x01,
            vstart: 0,
            vxrm: 0,
            vxsat: 0,
            memory: &mut memory,
        };
        // vnsrl.wv, vnsra.wv, vnclipu.wv and vnclip.wv
        [0b101100, 0b101101, 0b101110, 0b101111].map(|funct6: u32| {
            let word = (funct6 << 26) | (1 << 25) | (vs2 << 20) | (vs1 << 15) | (vd << 7) | 0x57;
            unit.execute(&decode(word, Xlen::Rv64, &Isa::rv64gc()))
                .map_err(|trap| trap.cause)
        })
    };
    assert_eq!(execute(2, 4, 8), [Ok(()); 4]);
    // An amount group that is not aligned to LMUL, and one inside the wide
    // source group.
    for vs1 in [9, 31, 4, 6] {
        let expected = [Err(cause::ILLEGAL_INSTR); 4];
        assert_eq!(execute(2, 4, vs1), expected, "vs1 = v{vs1}");
    }
}

/// Volume I, section 30.10.1: with XLEN < SEW the scalar is sign-extended.
#[test]
fn rv32_scalars_are_sign_extended_to_64_bit_elements() {
    // Opcode bits of vadd.vx, vmv.v.x, vmv.s.x and vslide1down.vx, and whether
    // the source element 1.0 is added to the scalar.
    for (word, sum) in [
        (0x0205_4057u32, true),
        (0x5e05_4057, false),
        (0x4205_6057, false),
        (0x3e05_6057, false),
    ] {
        let mut trace = Vec::new();
        let mut memory = LoadTrace {
            addresses: &mut trace,
            fault: None,
        };
        let mut x = [0; 32];
        x[10] = 0xffff_fffe;
        let mut v = [0; 32 * VLENB as usize];
        v[32..40].copy_from_slice(&5u64.to_le_bytes());
        let mut unit = VectorUnit {
            xlen: Xlen::Rv32,
            x: &mut x,
            f: &mut [0; 32],
            v: &mut v,
            fcsr: 0,
            vl: 1,
            vtype: 0x18,
            vstart: 0,
            vxrm: 0,
            vxsat: 0,
            memory: &mut memory,
        };
        // vd is v1; vadd and vslide1down read v2.
        let source = if word >> 26 == 0b010111 || word >> 26 == 0b010000 {
            0
        } else {
            2 << 20
        };
        let insn = decode(word | source | (1 << 7), Xlen::Rv32, &Isa::rv64gc());
        unit.execute(&insn).unwrap();
        let expected = if sum { 3i64 } else { -2 };
        assert_eq!(&v[16..24], expected.to_le_bytes(), "{:?}", insn.op);
    }
}

#[test]
fn retry_starts_at_the_faulting_element_without_replaying_completed_loads() {
    let mut trace = Vec::new();
    let mut memory = LoadTrace {
        addresses: &mut trace,
        fault: Some(0x108),
    };
    let mut x = [0; 32];
    x[10] = 0x100;
    let mut unit = VectorUnit {
        xlen: Xlen::Rv64,
        x: &mut x,
        f: &mut [0; 32],
        v: &mut [0xaa; 32 * VLENB as usize],
        fcsr: 0,
        vl: 4,
        vtype: 0x10,
        vstart: 0,
        vxrm: 0,
        vxsat: 0,
        memory: &mut memory,
    };

    // vle32.v v1, (a0) with SEW=32 and LMUL=1.
    let insn = decode(0x0205_6087, Xlen::Rv64, &Isa::rv64gc());
    let fault = unit.execute(&insn).unwrap_err();
    assert_eq!(fault.cause, cause::LOAD_PAGE_FAULT);
    assert_eq!(fault.tval, 0x108);
    assert_eq!(unit.vstart, 2);
    assert_eq!(&unit.v[24..32], &[0xaa; 8]);

    let mut retry_trace = Vec::new();
    let mut retry = LoadTrace {
        addresses: &mut retry_trace,
        fault: None,
    };
    unit.memory = &mut retry;
    unit.execute(&insn).unwrap();
    assert_eq!(unit.vstart, 0);
    for (element, bytes) in unit.v[16..32].chunks_exact(4).enumerate() {
        assert_eq!(bytes, (0x100 + 4 * element as u32).to_le_bytes());
    }
    assert_eq!(trace, [0x100, 0x104, 0x108]);
    assert_eq!(retry_trace, [0x108, 0x10c]);
}
