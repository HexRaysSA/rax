//! V69 HVX §1.2.2. A thread selects a complete V/Q file, including
//! predicates, with SSR.XA. SSR.XE controls issue independently.
use super::{Hardware, SSR};
use rax_state::hexagon::HexagonRegisters;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub const CONTEXTS: usize = 4;
/// None stands for registers that are all zero.
pub type Context = Option<Arc<Registers>>;
pub type Bank = [Context; CONTEXTS];

/// Whether two references name one register file. Other files can still have
/// the same contents.
pub fn same_context(a: &Context, b: &Context) -> bool {
    a.as_ref().map(Arc::as_ptr) == b.as_ref().map(Arc::as_ptr)
}

#[derive(Default, Debug, PartialEq, Eq, Clone, Serialize, Deserialize)]
pub struct Registers {
    pub v: [[u32; 32]; 32],
    pub q: [[u32; 4]; 4],
}

impl Registers {
    pub const ZERO: Self = Self {
        v: [[0; 32]; 32],
        q: [[0; 4]; 4],
    };

    pub fn matches(&self, regs: &HexagonRegisters) -> bool {
        self.v == regs.v && self.q == regs.q
    }
}

impl Hardware {
    pub fn has_hvx(&self) -> bool {
        self.get(29) as u8 >= 0x60
    }

    pub fn hvx_enabled(&self) -> bool {
        self.has_hvx() && self.get(SSR) & (1 << 31) != 0
    }

    pub fn vector_index(&self) -> usize {
        // The V68N profile accepts 0..3 as aliases of the documented
        // assignments 4..7. The high XA bit is still visible on readback.
        (self.get(SSR) >> 27) as usize & (CONTEXTS - 1)
    }

    /// The register file that this thread selects.
    pub fn vector_context(&self) -> &Context {
        &self.hvx[self.vector_index()]
    }

    pub fn vectors(&self, index: usize) -> &Registers {
        self.hvx[index].as_deref().unwrap_or(&Registers::ZERO)
    }

    pub fn select_vectors(&self, index: usize, regs: &mut HexagonRegisters) {
        if self.has_hvx() {
            let file = self.vectors(index);
            regs.v = file.v;
            regs.q = file.q;
        }
    }

    pub fn set_vectors(&mut self, index: usize, file: Registers) {
        if self.has_hvx() {
            self.hvx[index] = (file != Registers::ZERO).then(|| Arc::new(file));
        }
    }

    pub fn seed_vectors(&mut self, index: usize, regs: &HexagonRegisters) {
        if self.has_hvx() && !self.vectors(index).matches(regs) {
            self.set_vectors(
                index,
                Registers {
                    v: regs.v,
                    q: regs.q,
                },
            );
        }
    }

    /// The entry assignment owns this packet's writes even if it also
    /// writes SSR. A suspended device transfer may have released the core
    /// while a peer changed other registers in the same file.
    pub fn retire_vectors(
        &mut self,
        regs: &mut HexagonRegisters,
        v_writes: &[Option<[u32; 32]>; 32],
        q_writes: &[Option<[u32; 4]>; 4],
        suspended: bool,
    ) {
        if !self.has_hvx() {
            return;
        }
        let index = self.vector_index();
        if suspended {
            let live = self.vectors(index);
            for (i, dst) in regs.v.iter_mut().enumerate() {
                if v_writes[i].is_none() {
                    *dst = live.v[i];
                }
            }
            for (i, dst) in regs.q.iter_mut().enumerate() {
                if q_writes[i].is_none() {
                    *dst = live.q[i];
                }
            }
        }
        if self.hvx_enabled() {
            self.seed_vectors(index, regs);
        }
    }
}
