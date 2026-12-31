//! Execution of the instructions that native code calls the runtime for.
//!
//! Native code ends in front of an instruction that enters or leaves an
//! exception, that can stop the processor, that writes compiled code, or whose
//! access native code cannot do. The compiler has decoded the instruction, so
//! its effect follows at once, without a fetch and without the interpreter.
//! Native code goes on behind it.

use rax_model_arm::common::cpu::CpuExit;

use super::kind::{Addr, Decoded, Exit, Kind, Writeback};
use crate::cortex_m::cpu::CortexMCpu;
use crate::cortex_m::cpu::run::Stop;
use crate::cortex_m::execute::Fault;

/// The effect of an instruction.
type Effect = Result<CpuExit, Fault>;

/// The numbers of the hints.
const WAIT_FOR_EVENT: u32 = 2;
const WAIT_FOR_INTERRUPT: u32 = 3;

impl Decoded {
    /// The fault of an encoding that the processor does not have.
    fn undefined(&self, cpu: &CortexMCpu) -> Fault {
        let insn = self.insn;
        // Table A5-9: op1 is 0b01 or 0b11, and bit 6 of op2 is set.
        let is_coprocessor = self.wide && insn >> 26 & 0b11 == 0b11;
        if is_coprocessor && cpu.has_thumb2() {
            Fault::NoCoprocessor(insn)
        } else {
            Fault::Undefined(insn)
        }
    }
}

impl CortexMCpu {
    /// Executes the current instruction, which is `decoded`, and gives what
    /// [`Self::execute_next`] would.
    pub(super) fn perform(&mut self, decoded: &Decoded) -> Option<Stop> {
        let before = self.snapshot();
        let result = if decoded.kind == Kind::Exit(Exit::Breakpoint) {
            Ok(CpuExit::Breakpoint(decoded.insn & 0xFF))
        } else {
            self.complete(decoded.wide, |cpu| cpu.effect(decoded))
        };
        if result.is_err() {
            self.restore(before);
        }
        let stop = self.finish_instruction(before, result);
        let changes_handler = before.changes_handler(self);
        if let Some(jit) = &mut self.jit {
            jit.stats.performed += 1;
            jit.stats.calls += u64::from(changes_handler);
        }
        stop
    }

    fn effect(&mut self, decoded: &Decoded) -> Effect {
        match decoded.kind {
            Kind::Load {
                t,
                addr,
                size,
                signed,
                writeback,
            } => {
                let value = self.mem_u(self.data_address(addr), size.into())?;
                self.write_back(writeback);
                let unused = 32 - 8 * u32::from(size);
                let extended = if signed {
                    ((value << unused) as i32 >> unused) as u32
                } else {
                    value
                };
                self.set_r(t.into(), extended);
            }
            Kind::Store {
                t,
                addr,
                size,
                writeback,
            } => {
                let address = self.data_address(addr);
                self.set_mem_u(address, size.into(), self.r(t.into()))?;
                self.write_back(writeback);
            }
            Kind::LoadPc { addr, writeback } => {
                let address = self.data_address(addr);
                let value = self.mem_u(address, 4)?;
                self.write_back(writeback);
                if address & 3 != 0 {
                    return Err(Fault::Undefined(decoded.insn));
                }
                self.bx_write_pc(value)?;
            }
            Kind::StoreDual {
                t,
                t2,
                addr,
                writeback,
            } => {
                let address = self.data_address(addr);
                self.set_mem_a(address, 4, self.r(t.into()))?;
                self.set_mem_a(address.wrapping_add(4), 4, self.r(t2.into()))?;
                self.write_back(writeback);
            }
            Kind::LoadMulti {
                n,
                list,
                start,
                writeback,
            } => self.load_registers(n, list, start, writeback)?,
            Kind::StoreMulti {
                n,
                list,
                start,
                writeback,
            } => {
                let base = self.r(n.into());
                let mut address = base.wrapping_add_signed(start);
                for register in registers(list) {
                    self.set_mem_a(address, 4, self.r(register))?;
                    address = address.wrapping_add(4);
                }
                if let Some(end) = writeback {
                    self.set_r(n.into(), base.wrapping_add_signed(end));
                }
            }
            Kind::LoadExclusive { t, n, offset, size } => {
                let address = self.r(n.into()).wrapping_add(offset.into());
                self.load_exclusive(address, size.into(), t.into())?;
            }
            Kind::StoreExclusive {
                d,
                t,
                n,
                offset,
                size,
            } => {
                let address = self.r(n.into()).wrapping_add(offset.into());
                self.store_exclusive(address, size.into(), t.into(), d.into())?;
            }
            Kind::BranchExchange {
                m: Some(m),
                link: false,
            } => self.bx_write_pc(self.r(m.into()))?,
            Kind::Div { m, .. } if self.traps_division(m) => return Err(Fault::DivideByZero),
            Kind::WaitForEvent => return Ok(self.hint(WAIT_FOR_EVENT)),
            Kind::Exit(Exit::Sleep) => return Ok(self.hint(WAIT_FOR_INTERRUPT)),
            Kind::Exit(Exit::Supervisor) => return Ok(CpuExit::Svc(decoded.insn & 0xFF)),
            Kind::Exit(Exit::Undefined) => return Err(decoded.undefined(self)),
            // Native code does not end in front of the others.
            _ => {
                if let Some(jit) = &mut self.jit {
                    jit.stats.interpreted += 1;
                }
                return self.execute_encoding(decoded.insn, decoded.wide);
            }
        }
        Ok(CpuExit::Continue)
    }

    /// The registers are loaded in ascending order, and none changes if an
    /// access faults. The base is written before a load of the PC, so that a
    /// return from an exception finds the final registers.
    fn load_registers(
        &mut self,
        n: u8,
        list: u16,
        start: i32,
        writeback: Option<i32>,
    ) -> Result<(), Fault> {
        let base = self.r(n.into());
        let mut address = base.wrapping_add_signed(start);
        let values = match self.load_list(address, list) {
            Some(values) => values,
            None => {
                let mut values = [0; 16];
                for register in registers(list) {
                    values[register as usize] = self.mem_a(address, 4)?;
                    address = address.wrapping_add(4);
                }
                values
            }
        };
        if let Some(end) = writeback {
            self.set_r(n.into(), base.wrapping_add_signed(end));
        }
        for register in registers(list & 0x7FFF) {
            self.set_r(register, values[register as usize]);
        }
        if list & 0x8000 != 0 {
            self.bx_write_pc(values[15])?;
        }
        Ok(())
    }

    fn data_address(&self, addr: Addr) -> u32 {
        match addr {
            Addr::Const(address) => address,
            Addr::Offset { n, offset } => self.r(n.into()).wrapping_add_signed(offset),
            Addr::Index { n, m, shift } => {
                let index = self.r(m.into()) << shift;
                self.r(n.into()).wrapping_add(index)
            }
        }
    }

    fn write_back(&mut self, writeback: Option<Writeback>) {
        if let Some(Writeback { n, delta }) = writeback {
            let value = self.r(n.into()).wrapping_add_signed(delta);
            self.set_r(n.into(), value);
        }
    }

    fn traps_division(&self, m: u8) -> bool {
        self.r(m.into()) == 0 && self.scb().div_by_zero_trap()
    }
}

/// The registers in `list`, in ascending order.
fn registers(list: u16) -> impl Iterator<Item = u32> {
    (0..16).filter(move |register| list & 1 << register != 0)
}
