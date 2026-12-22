//! ARM9EJ-S debug communications channel. Each direction has one 32-bit latch.
//! The low status bits are R (debugger to core) and W (core to debugger).
use crate::aarch32::cpu::ArmMemory;
use crate::aarch32::execute::instructions::{ExecResult, Executor};
use rax_model_arm::decoder::DecodedInsn;

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub struct Dcc {
    rx: Option<u32>,
    tx: Option<u32>,
}

impl Dcc {
    pub fn status(&self) -> u32 {
        u32::from(self.rx.is_some()) | (u32::from(self.tx.is_some()) << 1)
    }
    /// Offer a debugger word. A full latch never loses unread input.
    pub fn offer_rx(&mut self, word: u32) -> bool {
        if self.rx.is_some() {
            return false;
        }
        self.rx = Some(word);
        true
    }
    pub fn take_tx(&mut self) -> Option<u32> {
        self.tx.take()
    }
}

impl<M: ArmMemory> Executor<'_, M> {
    pub(crate) fn exec_dcc(&mut self, insn: &DecodedInsn, read: bool) -> ExecResult {
        let raw = insn.raw;
        if insn.state.is_thumb()
            || raw >> 28 == 15
            || raw & 0xef != 0
            || self.cpu.core_profile().midr != 0x4106_9265
        {
            return ExecResult::Undefined;
        }
        let rt = ((raw >> 12) & 15) as usize;
        let crn = (raw >> 16) & 15;
        if !read {
            if rt == 15 || crn > 1 {
                return ExecResult::Undefined;
            }
            // Status is read-only. Choose to ignore writes to a full latch.
            if crn == 1 && self.cpu.dcc.tx.is_none() {
                self.cpu.dcc.tx = Some(self.reg(rt));
            }
            return ExecResult::Continue;
        }
        let word = match crn {
            0 => self.cpu.dcc.status(),
            1 => self.cpu.dcc.rx.take().unwrap_or(0),
            _ => return ExecResult::Undefined,
        };
        if rt == 15 {
            self.cpu.cpsr.n = word & 0x8000_0000 != 0;
            self.cpu.cpsr.z = word & 0x4000_0000 != 0;
            self.cpu.cpsr.c = word & 0x2000_0000 != 0;
            self.cpu.cpsr.v = word & 0x1000_0000 != 0;
        } else {
            self.cpu.regs[rt] = word;
        }
        ExecResult::Continue
    }
}
