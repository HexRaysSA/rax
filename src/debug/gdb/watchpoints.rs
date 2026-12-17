//! GDB RSP memory watchpoints (`Z2` write, `Z3` read, `Z4` access).

/// GDB watchpoint class (`Z2`/`z2`, `Z3`/`z3`, `Z4`/`z4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WatchpointKind {
    /// `Z2` — trigger on guest writes to `[addr, addr + len)`.
    Write,
    /// `Z3` — trigger on guest reads from `[addr, addr + len)`.
    Read,
    /// `Z4` — trigger on guest reads or writes touching `[addr, addr + len)`.
    Access,
}

impl WatchpointKind {
    pub fn from_rsp_type(bp_type: &str) -> Option<Self> {
        match bp_type {
            "2" => Some(Self::Write),
            "3" => Some(Self::Read),
            "4" => Some(Self::Access),
            _ => None,
        }
    }

    pub fn rsp_stop_reason(self) -> &'static str {
        match self {
            Self::Write => "watch",
            Self::Read => "rwatch",
            Self::Access => "awatch",
        }
    }

    #[inline]
    pub fn matches_write(self) -> bool {
        matches!(self, Self::Write | Self::Access)
    }

    #[inline]
    pub fn matches_read(self) -> bool {
        matches!(self, Self::Read | Self::Access)
    }
}

/// One registered guest-address watchpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Watchpoint {
    pub kind: WatchpointKind,
    pub addr: u64,
    pub len: u64,
}

impl Watchpoint {
    #[inline]
    pub fn overlaps(&self, addr: u64, len: u64) -> bool {
        let wp_len = self.len.max(1);
        let acc_len = len.max(1);
        let wp_end = self.addr.saturating_add(wp_len);
        let acc_end = addr.saturating_add(acc_len);
        self.addr < acc_end && addr < wp_end
    }
}

/// Set of active watchpoints managed by the debugger owner.
#[derive(Clone, Debug, Default)]
pub struct WatchpointTable {
    entries: Vec<Watchpoint>,
}

impl WatchpointTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn insert(&mut self, wp: Watchpoint) {
        if !self.entries.contains(&wp) {
            self.entries.push(wp);
        }
    }

    pub fn remove(&mut self, wp: Watchpoint) -> bool {
        let before = self.entries.len();
        self.entries.retain(|e| *e != wp);
        self.entries.len() != before
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn match_write(&self, addr: u64, len: u64) -> Option<Watchpoint> {
        self.entries
            .iter()
            .copied()
            .find(|wp| wp.kind.matches_write() && wp.overlaps(addr, len))
    }

    pub fn match_read(&self, addr: u64, len: u64) -> Option<Watchpoint> {
        self.entries
            .iter()
            .copied()
            .find(|wp| wp.kind.matches_read() && wp.overlaps(addr, len))
    }

    /// Scan a slice of memory-access records and return the first watchpoint
    /// triggered by any read or write record.
    pub fn match_records(
        &self,
        records: &[crate::vm::vcpu::MemRecord],
    ) -> Option<(WatchpointKind, u64)> {
        if self.entries.is_empty() {
            return None;
        }
        for rec in records {
            let len = u64::from(rec.size).max(1);
            match rec.access {
                crate::vm::vcpu::MemAccess::Write => {
                    if let Some(wp) = self.match_write(rec.addr, len) {
                        return Some((wp.kind, wp.addr));
                    }
                }
                crate::vm::vcpu::MemAccess::Read => {
                    if let Some(wp) = self.match_read(rec.addr, len) {
                        return Some((wp.kind, wp.addr));
                    }
                }
                crate::vm::vcpu::MemAccess::Exec => {}
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::vcpu::{MemAccess, MemRecord};

    #[test]
    fn watchpoint_table_distinguishes_read_write_and_access() {
        let mut table = WatchpointTable::new();
        table.insert(Watchpoint {
            kind: WatchpointKind::Write,
            addr: 0x1000,
            len: 4,
        });
        table.insert(Watchpoint {
            kind: WatchpointKind::Read,
            addr: 0x2000,
            len: 8,
        });
        table.insert(Watchpoint {
            kind: WatchpointKind::Access,
            addr: 0x3000,
            len: 4,
        });

        assert!(table.match_read(0x1000, 4).is_none());
        assert_eq!(
            table.match_write(0x1002, 2).map(|w| w.addr),
            Some(0x1000)
        );
        assert_eq!(table.match_read(0x2004, 4).map(|w| w.addr), Some(0x2000));
        assert!(table.match_write(0x2004, 4).is_none());
        assert_eq!(table.match_read(0x3000, 1).map(|w| w.addr), Some(0x3000));
        assert_eq!(table.match_write(0x3003, 1).map(|w| w.addr), Some(0x3000));

        let recs = [MemRecord {
            access: MemAccess::Write,
            addr: 0x1000,
            size: 4,
            value: 0x42,
            rip: 0x4000,
        }];
        assert_eq!(
            table.match_records(&recs),
            Some((WatchpointKind::Write, 0x1000))
        );
    }
}
