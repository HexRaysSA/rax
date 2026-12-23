//! Packet-entry HVX sources and checked, deferred scatter/gather effects.
use super::vec_to_bytes;
use crate::cpu::HexagonVcpu;
use crate::decode::DecodedInsn;
use crate::indexed::{Indexed, Line, Region, VMEM_ADDRESS_ERROR};
use rax_contracts::VcpuExit;
use rax_core::error::{Error, Result};

impl HexagonVcpu {
    fn indexed_vector(&self, reg: u8) -> Line {
        let i = usize::from(reg);
        vec_to_bytes(self.new_v_tmp[i].as_ref().unwrap_or(&self.old_regs().v[i]))
    }

    pub(crate) fn indexed_memory(&mut self, insn: DecodedInsn) -> Result<Option<VcpuExit>> {
        let (base, modsel, offsets, width, pair, pred, store) = match insn {
            DecodedInsn::VScatter {
                base,
                modsel,
                offsets,
                esz,
                off_pair,
                pred,
                data,
                add,
            } => (
                base,
                modsel,
                offsets,
                esz,
                off_pair,
                pred,
                Some((data, add)),
            ),
            DecodedInsn::VGather {
                base,
                modsel,
                offsets,
                esz,
                off_pair,
                pred,
            } => {
                // Vector Gather, V69 p.94. An unpaired gather is dropped,
                // including the address calculation and all memory effects.
                if !self.effects.paired_gather {
                    return Ok(None);
                }
                (base, modsel, offsets, esz, off_pair, pred, None)
            }
            _ => return Err(Error::Emulator("not an indexed HVX access".into())),
        };
        let old = self.old_regs();
        let Some(region) = Region::new(
            old.r[usize::from(base)],
            old.c[6 + usize::from(modsel)],
            width,
        ) else {
            return Ok(Some(VcpuExit::Exception(VMEM_ADDRESS_ERROR)));
        };
        self.check_indexed_region(region.base, region.limit, store.is_some())?;
        let mask = pred.map_or(u128::MAX, |q| {
            old.q[usize::from(q)]
                .iter()
                .rev()
                .fold(0u128, |bits, &word| (bits << 32) | u128::from(word))
        });
        let indexed = Indexed {
            first: self.indexed_vector(offsets),
            second: pair.then(|| self.indexed_vector(offsets ^ 1)),
            mask,
            region,
        };
        if let Some((reg, add)) = store {
            let data = self.indexed_vector(reg);
            indexed.visit(add, |addr, range| {
                if add {
                    self.stage_scatter_add(self.rmw_address(addr)?, &data[range])
                } else {
                    self.write_virtual(addr, &data[range])
                }
            })?;
        } else {
            let (data, mask) =
                indexed.gather(|addr, bytes| self.read_virtual(addr, bytes, false))?;
            self.gather_tmp = Some((data, std::array::from_fn(|i| (mask >> i) & 1 != 0)));
        }
        Ok(None)
    }
}
