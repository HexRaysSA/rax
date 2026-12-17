//! RISC-V Supervisor Binary Interface (SBI v2.0) firmware services for
//! multi-hart supervisor guests.
//!
//! Implements:
//! - **Base (`0x10`)**: spec version 2.0, implementation ID/version, extension
//!   probing, `mvendorid`/`marchid`/`mimpid`.
//! - **Timer (`0x54494D45` + legacy `0x00`)**: per-hart `mtimecmp` programming
//!   and `STIP` clearing.
//! - **sPI (`0x735049` + legacy `0x04`)**: cross-hart software IPI delivery
//!   with immediate [`VcpuKick`](crate::vm::sync::VcpuKick) wakeup.
//! - **RFENCE (`0x52464E43` + legacy `0x05`/`0x06`)**: cross-hart remote
//!   `FENCE.I` and `SFENCE.VMA` TLB/code-cache shootdowns.
//! - **HSM (`0x48534D`)**: Hart State Management (`hart_start`, `hart_stop`,
//!   `hart_get_status`, `hart_suspend`).
//! - **SRST (`0x53525354` + legacy `0x08`)**: system shutdown / reset.

use super::platform::Platform;
use crate::isa::riscv::RiscVCpu;
use crate::isa::riscv::cpu::cause;

// ---- SBI Extension IDs (EID) ------------------------------------------------

pub const EID_LEGACY_SET_TIMER: u64 = 0x00;
pub const EID_LEGACY_SEND_IPI: u64 = 0x04;
pub const EID_LEGACY_REMOTE_FENCE_I: u64 = 0x05;
pub const EID_LEGACY_REMOTE_SFENCE_VMA: u64 = 0x06;
pub const EID_LEGACY_SHUTDOWN: u64 = 0x08;

pub const EID_BASE: u64 = 0x10;
pub const EID_TIMER: u64 = 0x5449_4D45; // "TIME"
pub const EID_IPI: u64 = 0x0073_5049; // "sPI"
pub const EID_RFENCE: u64 = 0x5246_4E43; // "RFNC"
pub const EID_HSM: u64 = 0x0048_534D; // "HSM"
pub const EID_SRST: u64 = 0x5352_5354; // "SRST"

// ---- SBI Error Codes --------------------------------------------------------

pub const SBI_SUCCESS: i64 = 0;
pub const SBI_ERR_FAILED: i64 = -1;
pub const SBI_ERR_NOT_SUPPORTED: i64 = -2;
pub const SBI_ERR_INVALID_PARAM: i64 = -3;
pub const SBI_ERR_DENIED: i64 = -4;
pub const SBI_ERR_INVALID_ADDRESS: i64 = -5;
pub const SBI_ERR_ALREADY_AVAILABLE: i64 = -6;
pub const SBI_ERR_ALREADY_STARTED: i64 = -7;
pub const SBI_ERR_ALREADY_STOPPED: i64 = -8;

/// SBI specification version 2.0 (`major=2` in bits 30:24, `minor=0` in bits 23:0).
pub const SBI_SPEC_VERSION_2_0: u64 = 2 << 24;
/// RAX SBI implementation ID (allocated experimental/custom range).
pub const RAX_SBI_IMPL_ID: u64 = 0x5241_5800;
pub const RAX_SBI_IMPL_VERSION: u64 = 0x0002_0000;

/// Per-hart SBI HSM lifecycle state (SBI v2.0 Section 9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum HsmState {
    Started = 0,
    Stopped = 1,
    StartPending = 2,
    StopPending = 3,
    Suspended = 4,
    SuspendPending = 5,
    ResumePending = 6,
}

/// Startup request queued by `sbi_hart_start` for a stopped secondary hart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HartStartRequest {
    pub start_addr: u64,
    pub opaque: u64,
}

/// Outcome of handling one S-mode SBI `ECALL`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SbiOutcome {
    /// Completed normally; caller advances `pc += 4` and continues.
    Continue,
    /// Calling hart entered `Stopped` (`hart_stop`) or `Suspended` (`hart_suspend`).
    HartParked,
    /// System shutdown / reset requested (`SRST` or legacy shutdown).
    SystemShutdown,
}

/// Return value pair (`a0 = error`, `a1 = value`) per the SBI calling convention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SbiRet {
    pub error: i64,
    pub value: u64,
}

impl SbiRet {
    pub const fn ok(value: u64) -> Self {
        Self {
            error: SBI_SUCCESS,
            value,
        }
    }

    pub const fn err(error: i64) -> Self {
        Self { error, value: 0 }
    }
}

/// Dispatch an S-mode SBI call (`a7 = EID`, `a6 = FID`, `a0..a5 = args`),
/// writing `(error, value)` into `a0`/`a1` and advancing `pc` by 4 bytes.
pub(crate) fn handle_ecall(hart_id: u32, cpu: &mut RiscVCpu, platform: &Platform) -> SbiOutcome {
    let eid = cpu.x(17); // a7
    let fid = cpu.x(16); // a6
    let a0 = cpu.x(10);
    let a1 = cpu.x(11);
    let a2 = cpu.x(12);

    let (ret, outcome) = match eid {
        EID_BASE => (handle_base(fid, a0), SbiOutcome::Continue),
        EID_TIMER => {
            if fid == 0 {
                platform.sbi_set_timer(hart_id, a0);
                cpu.set_interrupt_pending(1 << cause::INT_S_TIMER, false);
                (SbiRet::ok(0), SbiOutcome::Continue)
            } else {
                (SbiRet::err(SBI_ERR_NOT_SUPPORTED), SbiOutcome::Continue)
            }
        }
        EID_LEGACY_SET_TIMER => {
            platform.sbi_set_timer(hart_id, a0);
            cpu.set_interrupt_pending(1 << cause::INT_S_TIMER, false);
            (SbiRet::ok(0), SbiOutcome::Continue)
        }
        EID_IPI => {
            if fid == 0 {
                let err = platform.sbi_send_ipi(a0, a1);
                (
                    SbiRet {
                        error: err,
                        value: 0,
                    },
                    SbiOutcome::Continue,
                )
            } else {
                (SbiRet::err(SBI_ERR_NOT_SUPPORTED), SbiOutcome::Continue)
            }
        }
        EID_LEGACY_SEND_IPI => {
            // Legacy send_ipi takes a hart_mask pointer in a0; treat direct mask
            // as fallback when invoked without virtual translation.
            let err = platform.sbi_send_ipi(a0, 0);
            (
                SbiRet {
                    error: err,
                    value: 0,
                },
                SbiOutcome::Continue,
            )
        }
        EID_RFENCE => {
            let ret = match fid {
                0 => {
                    // sbi_remote_fence_i(hart_mask, hart_mask_base)
                    let err = platform.sbi_remote_fence(a0, a1, true, false);
                    SbiRet {
                        error: err,
                        value: 0,
                    }
                }
                1 | 2 => {
                    // sbi_remote_sfence_vma / sbi_remote_sfence_vma_asid
                    let err = platform.sbi_remote_fence(a0, a1, false, true);
                    SbiRet {
                        error: err,
                        value: 0,
                    }
                }
                _ => SbiRet::err(SBI_ERR_NOT_SUPPORTED),
            };
            (ret, SbiOutcome::Continue)
        }
        EID_LEGACY_REMOTE_FENCE_I => {
            let err = platform.sbi_remote_fence(a0, 0, true, false);
            (
                SbiRet {
                    error: err,
                    value: 0,
                },
                SbiOutcome::Continue,
            )
        }
        EID_LEGACY_REMOTE_SFENCE_VMA => {
            let err = platform.sbi_remote_fence(a0, 0, false, true);
            (
                SbiRet {
                    error: err,
                    value: 0,
                },
                SbiOutcome::Continue,
            )
        }
        EID_HSM => handle_hsm(hart_id, fid, a0, a1, a2, platform),
        EID_SRST => {
            if fid == 0 {
                // reset_type: 0 = shutdown, 1 = cold reboot, 2 = warm reboot
                if a0 <= 2 {
                    platform.trigger_sbi_shutdown();
                    (SbiRet::ok(0), SbiOutcome::SystemShutdown)
                } else {
                    (SbiRet::err(SBI_ERR_INVALID_PARAM), SbiOutcome::Continue)
                }
            } else {
                (SbiRet::err(SBI_ERR_NOT_SUPPORTED), SbiOutcome::Continue)
            }
        }
        EID_LEGACY_SHUTDOWN => {
            platform.trigger_sbi_shutdown();
            (SbiRet::ok(0), SbiOutcome::SystemShutdown)
        }
        _ => (SbiRet::err(SBI_ERR_NOT_SUPPORTED), SbiOutcome::Continue),
    };

    cpu.set_x(10, ret.error as u64);
    if !matches!(
        eid,
        EID_LEGACY_SET_TIMER
            | EID_LEGACY_SEND_IPI
            | EID_LEGACY_REMOTE_FENCE_I
            | EID_LEGACY_REMOTE_SFENCE_VMA
            | EID_LEGACY_SHUTDOWN
    ) {
        cpu.set_x(11, ret.value);
    }
    cpu.set_pc(cpu.pc().wrapping_add(4));
    outcome
}

fn handle_base(fid: u64, a0: u64) -> SbiRet {
    match fid {
        0 => SbiRet::ok(SBI_SPEC_VERSION_2_0),
        1 => SbiRet::ok(RAX_SBI_IMPL_ID),
        2 => SbiRet::ok(RAX_SBI_IMPL_VERSION),
        3 => {
            let supported = matches!(
                a0,
                EID_BASE
                    | EID_TIMER
                    | EID_IPI
                    | EID_RFENCE
                    | EID_HSM
                    | EID_SRST
                    | EID_LEGACY_SET_TIMER
                    | EID_LEGACY_SEND_IPI
                    | EID_LEGACY_REMOTE_FENCE_I
                    | EID_LEGACY_REMOTE_SFENCE_VMA
                    | EID_LEGACY_SHUTDOWN
            );
            SbiRet::ok(u64::from(supported))
        }
        4..=6 => SbiRet::ok(0), // mvendorid, marchid, mimpid
        _ => SbiRet::err(SBI_ERR_NOT_SUPPORTED),
    }
}

fn handle_hsm(
    hart_id: u32,
    fid: u64,
    a0: u64,
    a1: u64,
    a2: u64,
    platform: &Platform,
) -> (SbiRet, SbiOutcome) {
    match fid {
        // sbi_hart_start(hartid, start_addr, opaque)
        0 => {
            let err = platform.sbi_hart_start(a0, a1, a2);
            (
                SbiRet {
                    error: err,
                    value: 0,
                },
                SbiOutcome::Continue,
            )
        }
        // sbi_hart_stop()
        1 => {
            let err = platform.sbi_hart_stop(hart_id);
            let outcome = if err == SBI_SUCCESS {
                SbiOutcome::HartParked
            } else {
                SbiOutcome::Continue
            };
            (
                SbiRet {
                    error: err,
                    value: 0,
                },
                outcome,
            )
        }
        // sbi_hart_get_status(hartid)
        2 => match platform.sbi_hart_status(a0) {
            Some(state) => (SbiRet::ok(state as u64), SbiOutcome::Continue),
            None => (SbiRet::err(SBI_ERR_INVALID_PARAM), SbiOutcome::Continue),
        },
        // sbi_hart_suspend(suspend_type, resume_addr, opaque)
        3 => {
            let err = platform.sbi_hart_suspend(hart_id, a0, a1, a2);
            let outcome = if err == SBI_SUCCESS {
                SbiOutcome::HartParked
            } else {
                SbiOutcome::Continue
            };
            (
                SbiRet {
                    error: err,
                    value: 0,
                },
                outcome,
            )
        }
        _ => (SbiRet::err(SBI_ERR_NOT_SUPPORTED), SbiOutcome::Continue),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::riscv::RiscVConfig;
    use crate::isa::riscv::cpu::Priv;
    use crate::isa::riscv::memory::FlatMemory;
    use crate::vm::sync::VcpuKick;
    use crate::vm::timing::TimingContext;
    use std::sync::Arc;

    #[test]
    fn sbi_v2_base_ipi_rfence_hsm_srst_round_trip() {
        let clock = Arc::new(TimingContext::new());
        let platform = Arc::new(Platform::new(4, 0x8800_0000, clock, true).unwrap());
        let k1 = Arc::new(VcpuKick::new());
        platform.register_kick(1, k1.clone());

        let mut cpu = RiscVCpu::new(
            RiscVConfig::rv64gc(),
            Box::new(FlatMemory::new(0x8000_0000, 0x1000)),
        );
        cpu.set_privilege(Priv::Supervisor);
        cpu.set_pc(0x8020_0000);

        // Base: get_spec_version
        cpu.set_x(17, EID_BASE);
        cpu.set_x(16, 0);
        assert_eq!(handle_ecall(0, &mut cpu, &platform), SbiOutcome::Continue);
        assert_eq!(cpu.x(10) as i64, SBI_SUCCESS);
        assert_eq!(cpu.x(11), SBI_SPEC_VERSION_2_0);
        assert_eq!(cpu.pc(), 0x8020_0004);

        // Probe HSM extension
        cpu.set_x(17, EID_BASE);
        cpu.set_x(16, 3);
        cpu.set_x(10, EID_HSM);
        assert_eq!(handle_ecall(0, &mut cpu, &platform), SbiOutcome::Continue);
        assert_eq!(cpu.x(10) as i64, SBI_SUCCESS);
        assert_eq!(cpu.x(11), 1);

        // HSM hart_stop on hart 1, then hart_start from hart 0
        assert_eq!(platform.sbi_hart_stop(1), SBI_SUCCESS);
        assert_eq!(platform.sbi_hart_status(1), Some(HsmState::Stopped));
        cpu.set_x(17, EID_HSM);
        cpu.set_x(16, 0);
        cpu.set_x(10, 1); // hartid = 1
        cpu.set_x(11, 0x8020_1000); // start_addr
        cpu.set_x(12, 0xdead_beef); // opaque
        assert_eq!(handle_ecall(0, &mut cpu, &platform), SbiOutcome::Continue);
        assert_eq!(cpu.x(10) as i64, SBI_SUCCESS);
        assert!(k1.is_pending());
        assert_eq!(
            platform.take_hart_start(1),
            Some(HartStartRequest {
                start_addr: 0x8020_1000,
                opaque: 0xdead_beef,
            })
        );

        // sPI send_ipi to hart 1
        k1.take_all();
        cpu.set_x(17, EID_IPI);
        cpu.set_x(16, 0);
        cpu.set_x(10, 0b10); // mask bit 1 -> hart 1
        cpu.set_x(11, 0); // base = 0
        assert_eq!(handle_ecall(0, &mut cpu, &platform), SbiOutcome::Continue);
        assert_eq!(cpu.x(10) as i64, SBI_SUCCESS);
        assert!(k1.is_pending());
        assert!(platform.signals(1).unwrap().unwrap().software);

        // RFENCE remote_sfence_vma to hart 1
        k1.take_all();
        let before_gen = platform.remote_tlb_epoch(1);
        cpu.set_x(17, EID_RFENCE);
        cpu.set_x(16, 1);
        cpu.set_x(10, 0b1); // mask bit 0 relative to base=1 -> hart 1
        cpu.set_x(11, 1);
        assert_eq!(handle_ecall(0, &mut cpu, &platform), SbiOutcome::Continue);
        assert_eq!(cpu.x(10) as i64, SBI_SUCCESS);
        assert!(platform.remote_tlb_epoch(1) > before_gen);
        assert!(k1.is_pending());

        // SRST shutdown
        cpu.set_x(17, EID_SRST);
        cpu.set_x(16, 0);
        cpu.set_x(10, 0);
        cpu.set_x(11, 0);
        assert_eq!(
            handle_ecall(0, &mut cpu, &platform),
            SbiOutcome::SystemShutdown
        );
        assert!(platform.shutdown());
    }
}
