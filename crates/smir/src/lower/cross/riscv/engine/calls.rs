//! Calls to runtime callbacks from compiled code.

use super::analysis::RegSet;
use super::masm::{Cc, Gpr, Masm};
use super::{Engine, Place, frame};
use crate::abi::riscv::registers::RiscVGuestRegs as Regs;
use crate::ir::types::VReg;
use crate::lower::LowerError;

/// Argument of a runtime callback.
#[derive(Clone, Copy, Debug)]
pub(super) enum Argument {
    Register(Gpr),
    Immediate(u64),
    /// Pointer to the guest state.
    State,
    /// Opaque runtime context.
    Context,
    /// All 64 bits of a guest or virtual register.
    Value(VReg),
    /// Raw contents of a guest floating-point register.
    Float(usize),
    /// Address of a frame slot.
    FrameAddress(i32),
}

impl<'a, M: Masm> Engine<'a, M> {
    /// Call the function at `STATE + function`. Every register the region uses
    /// keeps its value except the scratch registers; the results are in `T0`
    /// and `T1`.
    pub(super) fn call(&mut self, function: i32, arguments: &[Argument]) -> Result<(), LowerError> {
        let integers = self.volatile_integers();
        let simd: Vec<u8> = self
            .regions
            .float_pins
            .iter()
            .chain(&self.regions.vector_pins)
            .chain([&self.regions.least_pin])
            .flatten()
            .copied()
            .collect();
        for &host in &integers {
            self.m
                .store(host, M::FRAME, frame::INTEGERS + i32::from(host) * 8, 8);
        }
        for &host in &simd {
            self.m
                .fstore(host, M::FRAME, frame::SIMD + i32::from(host) * 16, 16);
        }
        self.call_leaf(function, arguments)?;
        for &host in &simd {
            self.m
                .fload(host, M::FRAME, frame::SIMD + i32::from(host) * 16, 16);
        }
        for &host in &integers {
            self.m.load(
                host,
                M::FRAME,
                frame::INTEGERS + i32::from(host) * 8,
                8,
                false,
            );
        }
        Ok(())
    }

    /// Registers a call may change that hold region values.
    fn volatile_integers(&self) -> Vec<Gpr> {
        let mut result: Vec<Gpr> = self.regions.int_pins.iter().flatten().copied().collect();
        result.extend(self.state.places.values().filter_map(|place| match place {
            Place::Register(host) => Some(*host),
            _ => None,
        }));
        result.extend(self.lasting_translations());
        result.retain(|host| M::VOLATILE.contains(host));
        result.sort_unstable();
        result.dedup();
        result
    }

    /// Call without preserving volatile registers.
    pub(super) fn call_leaf(
        &mut self,
        function: i32,
        arguments: &[Argument],
    ) -> Result<(), LowerError> {
        if self.state.environment {
            self.m.float_suspend(frame::ENVIRONMENT);
        } else {
            self.with_sticky_flags(|e| e.m.float_save_flags(frame::ENVIRONMENT));
        }
        // Register arguments move first because the other kinds only write
        // argument registers whose old values are then no longer needed.
        let mut moves = Vec::new();
        let mut rest = Vec::new();
        for (&argument, position) in arguments.iter().zip(0..) {
            let argument = match argument {
                Argument::Value(reg) => self.settled(reg),
                other => other,
            };
            if position >= M::ARGS.len() {
                // Stack arguments are stored while every register is intact.
                let value = match argument {
                    Argument::Register(host) => host,
                    other => {
                        self.place_argument(M::SPARE, other)?;
                        M::SPARE
                    }
                };
                let slot = frame::OUTGOING + (position - M::ARGS.len()) as i32 * 8;
                self.m.store(value, M::FRAME, slot, 8);
                continue;
            }
            match argument {
                Argument::Register(host) => moves.push((M::ARGS[position], host)),
                other => rest.push((M::ARGS[position], other)),
            }
        }
        self.parallel_move(moves);
        for (dst, argument) in rest {
            self.place_argument(dst, argument)?;
        }
        self.m.call_state(function);
        if self.state.environment {
            self.m.float_resume(frame::ENVIRONMENT);
        } else {
            self.with_sticky_flags(|e| e.m.float_restore_flags(frame::ENVIRONMENT));
        }
        self.forget_translations();
        Ok(())
    }

    fn place_argument(&mut self, dst: Gpr, argument: Argument) -> Result<(), LowerError> {
        match argument {
            Argument::Immediate(value) => self.m.imm(dst, value),
            Argument::State => self.m.mov(dst, M::STATE),
            Argument::Context => self.m.load(dst, M::STATE, Regs::CTX_OFFSET, 8, false),
            Argument::Float(n) => self.raw_float(n, dst),
            Argument::FrameAddress(offset) => {
                self.m.mov(dst, M::FRAME);
                self.m.add_keep_flags(dst, dst, offset);
            }
            Argument::Value(reg) => {
                let value = self.value(reg, dst)?;
                if value != dst {
                    self.m.mov(dst, value);
                }
            }
            Argument::Register(host) => self.m.mov(dst, host),
        }
        Ok(())
    }

    /// Name the host register that already holds `reg`, if there is one.
    fn settled(&self, reg: VReg) -> Argument {
        if let Some(value) = self.constant(reg) {
            return Argument::Immediate(value);
        }
        let host = match reg {
            VReg::Virtual(id) => match self.state.places.get(&id) {
                Some(&Place::Register(host)) if !self.shared_slots.contains_key(&id) => Some(host),
                _ => None,
            },
            _ => match super::analysis::guest_register(reg) {
                Some(super::analysis::Guest::Int(n)) if n != super::analysis::FCSR => {
                    self.regions.int_pins[n]
                }
                Some(super::analysis::Guest::Float(n)) => return Argument::Float(n),
                _ => None,
            },
        };
        host.map_or(Argument::Value(reg), Argument::Register)
    }

    /// Perform register moves as if all sources were read first.
    fn parallel_move(&mut self, mut moves: Vec<(Gpr, Gpr)>) {
        moves.retain(|(dst, src)| dst != src);
        while !moves.is_empty() {
            let ready = moves
                .iter()
                .position(|&(dst, _)| moves.iter().all(|&(_, src)| src != dst));
            match ready {
                Some(position) => {
                    let (dst, src) = moves.swap_remove(position);
                    self.m.mov(dst, src);
                }
                None => {
                    // Every destination is still needed: break one cycle.
                    let (_, blocked) = moves[0];
                    self.m.mov(M::SPARE, blocked);
                    for (_, src) in &mut moves {
                        if *src == blocked {
                            *src = M::SPARE;
                        }
                    }
                }
            }
        }
    }

    /// Leave with a trap at the current instruction unless `status` is 1.
    pub(super) fn trap_unless_one(&mut self, status: Gpr) -> Result<(), LowerError> {
        let pc = self.state.pc;
        let trap = self.cold(move |e| e.emit_exit(pc, Regs::EXIT_TRAP));
        self.m.cmp_imm(true, status, 1);
        self.m.jump_if(Cc::Ne, trap);
        Ok(())
    }

    /// Store the dirty pinned registers in `set` without marking them clean.
    pub(super) fn publish(&mut self, set: RegSet) {
        self.store_pins(self.state.dirty.intersect(set));
    }
}
