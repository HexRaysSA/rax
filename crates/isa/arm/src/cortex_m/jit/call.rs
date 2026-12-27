//! Calls of handlers and returns from them.
//!
//! Native code ends in front of an SVC and of an instruction that returns from
//! an exception. The compiler has decoded the instruction and native code has
//! tested its operands, so the exception entry or return follows at once,
//! without the interpreter.

use super::emit::SP;
use super::kind::{Exit, Kind};
use crate::cortex_m::cpu::CortexMCpu;
use crate::cortex_m::exception::number;

/// An instruction that can enter or leave a handler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Call {
    Supervisor,
    /// BX to the value of a register.
    Exchange(u8),
    /// POP of the registers in a list that contains the PC.
    Pop(u16),
}

impl Call {
    pub fn of(kind: &Kind) -> Option<Self> {
        match *kind {
            Kind::Exit(Exit::Supervisor) => Some(Call::Supervisor),
            Kind::BranchExchange {
                m: Some(m),
                link: false,
            } => Some(Call::Exchange(m)),
            Kind::LoadMulti {
                n: SP,
                list,
                start: 0,
                writeback: Some(_),
            } if list & 0x8000 != 0 => Some(Call::Pop(list)),
            _ => None,
        }
    }
}

impl CortexMCpu {
    /// Executes the current instruction, which is `call`, if it enters or
    /// leaves a handler. Otherwise it returns `false`: the interpreter has to
    /// execute the instruction, and nothing has changed.
    pub(super) fn execute_call(&mut self, call: Call) -> bool {
        let it = self.it_state();
        if it & 0xF != 0 && !self.condition_passed(it >> 4) {
            return false;
        }
        let is_done = match call {
            Call::Supervisor => self.takes_calls && self.call_supervisor(),
            Call::Exchange(m) => self.return_from_handler(self.r(m.into()), |_| {}),
            Call::Pop(list) => self.pop_from_handler(list),
        };
        if is_done {
            self.add_retired(1);
            if let Some(jit) = &mut self.jit {
                jit.stats.calls += 1;
            }
        }
        is_done
    }

    fn call_supervisor(&mut self) -> bool {
        let (pc, xpsr) = (self.pc, self.xpsr);
        self.pc = pc.wrapping_add(2);
        self.it_advance();
        let is_taken = self.take_synchronous(number::SV_CALL, self.pc).is_ok();
        if !is_taken {
            (self.pc, self.xpsr) = (pc, xpsr);
        }
        is_taken
    }

    fn pop_from_handler(&mut self, list: u16) -> bool {
        let frame = self.r(SP.into());
        let Some(values) = self.load_list(frame, list) else {
            return false;
        };
        self.return_from_handler(values[15], |cpu| {
            cpu.set_r(SP.into(), frame.wrapping_add(4 * list.count_ones()));
            for (register, &value) in values.iter().enumerate().take(15) {
                if list & 1 << register != 0 {
                    cpu.set_r(register as u32, value);
                }
            }
        })
    }

    /// Returns from the exception with `target`, if it is an EXC_RETURN value,
    /// after `prepare` has completed the registers of the handler.
    fn return_from_handler(&mut self, target: u32, prepare: impl FnOnce(&mut Self)) -> bool {
        if self.thread_mode || target >> 28 != 0xF {
            return false;
        }
        let before = self.snapshot();
        prepare(self);
        let is_done = self.exception_return(target).is_ok();
        if !is_done {
            self.restore(before);
        }
        is_done
    }
}
