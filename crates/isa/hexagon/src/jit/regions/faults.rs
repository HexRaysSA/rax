//! Exceptions of the accesses that stop a region and that `run_alone` leaves
//! to the vCPU: those of locked accesses, and those of the region of a gather
//! or a scatter. The functions of the interpreter find them.
use super::*;
use crate::decode::{DecodedInsn, packet_word};
use crate::indexed::{self, VMEM_ADDRESS_ERROR};

impl HexagonVcpu {
    /// Exception of the packet at the PC with these words, whose registers are
    /// published. It has stopped at `miss`. None if it may have another one.
    pub(super) fn refusal(
        &mut self,
        miss: Miss,
        words: &[Option<u32>; 4],
    ) -> Option<Result<Option<VcpuExit>>> {
        if !miss.first {
            return None;
        }
        let result = match miss.need {
            Need::Page(probe) if self.is_attempted(miss.address, probe) => self
                .translate_access(miss.address, probe, |_, _| ())
                .map(|()| None),
            Need::Page(_) => return None,
            Need::Range { .. } => self.check_ranges(words),
        };
        // The transaction finds out by itself whether several entries match.
        *self.effects.multiple.get_mut() = false;
        (!matches!(result, Ok(None))).then_some(result)
    }

    /// A store-conditional instruction accesses nothing if its reservation
    /// cannot match.
    fn is_attempted(&self, address: u32, probe: Probe) -> bool {
        let conditional = probe.purpose == Purpose::Exclusive && probe.access == PageAccess::Write;
        !conditional
            || self.monitor.get().is_some_and(|right| {
                u32::from(right.size) == probe.bytes
                    && (right.address as u32 ^ address).is_multiple_of(PAGE)
            })
    }

    /// The memory region of a gather or a scatter.
    fn check_ranges(&self, words: &[Option<u32>; 4]) -> Result<Option<VcpuExit>> {
        for word in words.iter().flatten() {
            // These instructions have no immediate that could be extended.
            let Ok((decoded, _)) = packet_word(*word, None, self._isa) else {
                continue;
            };
            let (base, modifier, bytes, scatter) = match decoded.insn {
                DecodedInsn::VGather {
                    base, modsel, esz, ..
                } => (base, modsel, esz, false),
                DecodedInsn::VScatter {
                    base, modsel, esz, ..
                } => (base, modsel, esz, true),
                _ => continue,
            };
            let base = self.regs.r[usize::from(base)];
            let modifier = self.regs.c[6 + usize::from(modifier)];
            let Some(region) = indexed::Region::new(base, modifier, bytes) else {
                return Ok(Some(VcpuExit::Exception(VMEM_ADDRESS_ERROR)));
            };
            self.check_indexed_region(region.base, region.limit, scatter)?;
        }
        Ok(None)
    }
}
