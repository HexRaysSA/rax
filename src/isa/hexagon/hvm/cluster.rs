//! Multi-VP Hexagon Virtual Machine (HVM) cluster coordination.
//!
//! Enables SMP execution of Hexagon hardware virtual processors (`0..num_vps`)
//! under HVM 80-NB419-3:
//! - `vmstart(pc, sp)` claims an offline VP, stores its bootstrap `(pc, sp)`
//!   and marks it online, waking its host thread via [`VcpuKick`].
//! - `vmstop` transitions the calling VP offline.
//! - `vmgetid` returns the calling VP's architectural index.
//! - `VMINTOP` operations (`GLOBEN`, `GLOBDIS`, `LOCEN`, `LOCDIS`, `AFFINITY`,
//!   `POST`, `CLEAR`) synchronize per-VP interrupt masks and wake target VPs.

use crate::vm::sync::kick::{VcpuKick, kick_bits};
use std::sync::{Arc, Mutex};

/// Startup parameters queued by `vmstart` for an offline Hexagon VP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VpStartRequest {
    pub vp_id: u32,
    pub pc: u32,
    pub sp: u32,
}

#[derive(Clone, Debug)]
struct VpSlot {
    online: bool,
    pending: u32,
    local_enable: u32,
    start_req: Option<VpStartRequest>,
    kick: Arc<VcpuKick>,
}

struct ClusterState {
    global_enable: u32,
    vps: Vec<VpSlot>,
}

/// Shared multi-VP state for a Hexagon HVM cluster.
pub struct HvmCluster {
    state: Mutex<ClusterState>,
}

impl std::fmt::Debug for HvmCluster {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HvmCluster").finish_non_exhaustive()
    }
}

impl HvmCluster {
    /// Create a cluster of `vp_count` virtual processors (`vp 0` starts online).
    pub fn new(vp_count: usize) -> Arc<Self> {
        let count = vp_count.max(1);
        let mut vps = Vec::with_capacity(count);
        for i in 0..count {
            vps.push(VpSlot {
                online: i == 0,
                pending: 0,
                local_enable: 0,
                start_req: None,
                kick: Arc::new(VcpuKick::new()),
            });
        }
        Arc::new(Self {
            state: Mutex::new(ClusterState {
                global_enable: u32::MAX,
                vps,
            }),
        })
    }

    pub fn vp_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .vps
            .len()
    }

    pub fn kick_for(&self, vp_id: u32) -> Option<Arc<VcpuKick>> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .vps
            .get(vp_id as usize)
            .map(|slot| slot.kick.clone())
    }

    /// `vmstart(pc, sp)`: allocate the lowest offline VP, enqueue its startup
    /// mailbox, wake its host thread, and return its VP ID (or `u32::MAX` if
    /// all VPs are already online).
    pub fn start_vp(&self, pc: u32, sp: u32) -> u32 {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some((idx, slot)) = st.vps.iter_mut().enumerate().find(|(_, s)| !s.online) else {
            return u32::MAX;
        };
        let vp_id = idx as u32;
        slot.online = true;
        slot.start_req = Some(VpStartRequest { vp_id, pc, sp });
        let kick = slot.kick.clone();
        drop(st);
        kick.raise(kick_bits::IPI | kick_bits::WAKE);
        vp_id
    }

    /// Take the pending startup parameters for `vp_id`, if any.
    pub fn take_start_request(&self, vp_id: u32) -> Option<VpStartRequest> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .vps
            .get_mut(vp_id as usize)
            .and_then(|s| s.start_req.take())
    }

    /// Mark `vp_id` offline (`vmstop`).
    pub fn stop_vp(&self, vp_id: u32) {
        if let Some(slot) = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .vps
            .get_mut(vp_id as usize)
        {
            slot.online = false;
        }
    }

    pub fn is_online(&self, vp_id: u32) -> bool {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .vps
            .get(vp_id as usize)
            .is_some_and(|s| s.online)
    }

    /// Route a `VMINTOP` operation (`op`, `line`, `target`) for `caller_vp`.
    pub fn intop(&self, caller_vp: u32, op: u32, line: u32, target: u32) -> u32 {
        const FAILED: u32 = u32::MAX;
        let mut wake_kicks = Vec::new();
        let result = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let idx = caller_vp as usize;
            if idx >= st.vps.len() {
                return FAILED;
            }
            match op {
                0 => 0,
                6 => {
                    let ready = st.vps[idx].pending & st.global_enable & st.vps[idx].local_enable;
                    if ready == 0 {
                        FAILED
                    } else {
                        let next = ready.trailing_zeros();
                        let mask = !(1u32 << next);
                        st.vps[idx].pending &= mask;
                        st.global_enable &= mask;
                        0
                    }
                }
                7 => {
                    let ready = st.vps[idx].pending & st.global_enable & st.vps[idx].local_enable;
                    if ready == 0 {
                        FAILED
                    } else {
                        ready.trailing_zeros()
                    }
                }
                _ => {
                    let Some(bit) = 1u32.checked_shl(line) else {
                        return FAILED;
                    };
                    match op {
                        1 => {
                            st.global_enable |= bit;
                            for slot in &st.vps {
                                if slot.pending & slot.local_enable & bit != 0 {
                                    wake_kicks.push(slot.kick.clone());
                                }
                            }
                            0
                        }
                        2 => {
                            st.global_enable &= !bit;
                            0
                        }
                        3 => {
                            st.vps[idx].local_enable |= bit;
                            if st.vps[idx].pending & st.global_enable & bit != 0 {
                                wake_kicks.push(st.vps[idx].kick.clone());
                            }
                            0
                        }
                        4 => {
                            st.vps[idx].local_enable &= !bit;
                            0
                        }
                        5 => {
                            // AFFINITY: route `line` to `target` VP.
                            let global_enable = st.global_enable;
                            if let Some(t_slot) = st.vps.get_mut(target as usize) {
                                t_slot.local_enable |= bit;
                                if t_slot.pending & global_enable & bit != 0 {
                                    wake_kicks.push(t_slot.kick.clone());
                                }
                            }
                            0
                        }
                        8 => {
                            u32::from(st.vps[idx].pending & bit != 0)
                                | (u32::from(st.vps[idx].local_enable & bit != 0) << 1)
                                | (u32::from(st.global_enable & bit != 0) << 2)
                        }
                        9 => {
                            // POST: latch on all VPs with local enable (or caller if none).
                            let mut targeted = false;
                            for slot in &mut st.vps {
                                if slot.local_enable & bit != 0 {
                                    slot.pending |= bit;
                                    wake_kicks.push(slot.kick.clone());
                                    targeted = true;
                                }
                            }
                            if !targeted {
                                st.vps[idx].pending |= bit;
                                wake_kicks.push(st.vps[idx].kick.clone());
                            }
                            0
                        }
                        10 => {
                            for slot in &mut st.vps {
                                slot.pending &= !bit;
                            }
                            0
                        }
                        _ => FAILED,
                    }
                }
            }
        };
        for kick in wake_kicks {
            kick.raise(kick_bits::IRQ | kick_bits::WAKE);
        }
        result
    }
}

/// Serde-skipped, `PartialEq`-neutral handle to an optional [`HvmCluster`].
#[derive(Clone, Debug, Default)]
pub(crate) struct ClusterHandle(pub(crate) Option<Arc<HvmCluster>>);

impl PartialEq for ClusterHandle {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}
impl Eq for ClusterHandle {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_vp_start_stop_and_affinity_interrupt_wakeup() {
        let cluster = HvmCluster::new(4);
        assert!(cluster.is_online(0));
        assert!(!cluster.is_online(1));

        let vp1 = cluster.start_vp(0x1000, 0x8000);
        assert_eq!(vp1, 1);
        assert!(cluster.is_online(1));
        let k1 = cluster.kick_for(1).unwrap();
        assert_ne!(k1.take_all() & kick_bits::IPI, 0);
        assert_eq!(
            cluster.take_start_request(1),
            Some(VpStartRequest {
                vp_id: 1,
                pc: 0x1000,
                sp: 0x8000,
            })
        );

        // Route line 5 to VP 1 and post from VP 0.
        assert_eq!(cluster.intop(0, 5, 5, 1), 0);
        assert_eq!(cluster.intop(0, 9, 5, 0), 0);
        assert_ne!(k1.take_all() & kick_bits::IRQ, 0);
        assert_eq!(cluster.intop(1, 7, 0, 0), 5);
        assert_eq!(cluster.intop(1, 6, 0, 0), 0);

        cluster.stop_vp(1);
        assert!(!cluster.is_online(1));
    }
}
