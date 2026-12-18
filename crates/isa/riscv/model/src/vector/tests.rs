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
