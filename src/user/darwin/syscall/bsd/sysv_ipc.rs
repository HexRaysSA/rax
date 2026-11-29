//! The common Darwin System V IPC permission record and caller credentials.

use std::time::UNIX_EPOCH;

use crate::user::darwin::abi::Errno;

pub(super) const IPC_RMID: i32 = 0;
pub(super) const IPC_SET: i32 = 1;
pub(super) const IPC_STAT: i32 = 2;
pub(super) const IPC_CREAT: i32 = 0o1000;
pub(super) const IPC_EXCL: i32 = 0o2000;

#[derive(Clone, Copy)]
pub(super) struct Caller {
    pub(super) uid: u32,
    pub(super) gid: u32,
    pub(super) pid: i32,
}

pub(super) struct Permissions {
    pub(super) key: i32,
    pub(super) user: u32,
    pub(super) group: u32,
    pub(super) creator: Caller,
    pub(super) mode: u16,
}

impl Permissions {
    pub(super) fn new(key: i32, mode: i32, who: Caller) -> Self {
        Self {
            key,
            user: who.uid,
            group: who.gid,
            creator: who,
            mode: (mode & 0o777) as u16,
        }
    }

    pub(super) fn encode(&self, generation: u16, flags: u16) -> [u8; 24] {
        let mut data = [0; 24];
        data[0..4].copy_from_slice(&self.user.to_le_bytes());
        data[4..8].copy_from_slice(&self.group.to_le_bytes());
        data[8..12].copy_from_slice(&self.creator.uid.to_le_bytes());
        data[12..16].copy_from_slice(&self.creator.gid.to_le_bytes());
        data[16..18].copy_from_slice(&(self.mode | flags).to_le_bytes());
        data[18..20].copy_from_slice(&generation.to_le_bytes());
        data[20..24].copy_from_slice(&self.key.to_le_bytes());
        data
    }

    fn owner(&self, who: Caller) -> bool {
        who.uid == self.user || who.uid == self.creator.uid
    }

    pub(super) fn access(&self, who: Caller, mode: u16) -> Result<(), Errno> {
        let group_allows = self.mode & (mode >> 3) == mode >> 3;
        let granted = if who.uid == 0 {
            true
        } else if self.owner(who) {
            self.mode & mode == mode
        } else if group_allows && (who.gid == self.group || who.gid == self.creator.gid) {
            true
        } else if !group_allows && who.gid == self.group && self.group == self.creator.gid {
            false
        } else {
            self.mode & (mode >> 6) == mode >> 6
        };
        if granted { Ok(()) } else { Err(Errno::EACCES) }
    }

    pub(super) fn modify(&self, who: Caller) -> Result<(), Errno> {
        if who.uid == 0 || self.owner(who) {
            Ok(())
        } else {
            Err(Errno::EPERM)
        }
    }
}

pub(super) fn timestamp() -> u64 {
    crate::host::time::system_now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}
