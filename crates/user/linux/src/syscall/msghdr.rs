//! Linux message headers used by guest and hosted sockets.

use super::super::abi::errno::Errno;
use super::super::abi::errno_table::{EINVAL, EMSGSIZE};
use super::Ctx;
use super::iov::UIO_MAXIOV;

/// `sizeof(struct sockaddr_storage)` on all supported Linux ABIs.
const SOCKADDR_STORAGE_SIZE: i32 = 128;

/// `sizeof(struct msghdr)` on the 64-bit ABIs.
const MSGHDR: u64 = 56;
/// `sizeof(struct mmsghdr)`.
#[cfg(unix)]
const MMSGHDR: u64 = 64;
/// `sizeof(struct compat_msghdr)`.
const COMPAT_MSGHDR: u64 = 28;
/// `sizeof(struct compat_mmsghdr)`.
#[cfg(unix)]
const COMPAT_MMSGHDR: u64 = 32;
/// Where a caller's `struct msghdr` (or a 32-bit caller's `struct
/// compat_msghdr`) keeps the fields a receive writes back, and the size of
/// its `struct mmsghdr` (whose `msg_len` follows the header).
pub(super) struct Layout {
    pub(super) msghdr: u64,
    #[cfg(unix)]
    pub(super) mmsghdr: u64,
    pub(super) namelen: u64,
    pub(super) controllen: u64,
    pub(super) flags: u64,
}

impl Layout {
    pub(super) fn of(c: &Ctx<'_>) -> Layout {
        if c.compat {
            Layout {
                msghdr: COMPAT_MSGHDR,
                #[cfg(unix)]
                mmsghdr: COMPAT_MMSGHDR,
                namelen: 4,
                controllen: 20,
                flags: 24,
            }
        } else {
            Layout {
                msghdr: MSGHDR,
                #[cfg(unix)]
                mmsghdr: MMSGHDR,
                namelen: 8,
                controllen: 40,
                flags: 48,
            }
        }
    }
}

/// A guest `struct msghdr`.
pub(super) struct MsgHdr {
    pub name: u64,
    pub namelen: i32,
    pub iov: u64,
    pub iovlen: u64,
    pub control: u64,
    pub controllen: u64,
    #[cfg_attr(not(unix), allow(dead_code))]
    pub flags: u32,
}

/// `copy_msghdr_from_user` and `__copy_msghdr` (`get_compat_msghdr` for a
/// 32-bit caller's `struct compat_msghdr`): a negative name length is
/// `EINVAL`, a longer one than `sockaddr_storage` is cut to it, a null name
/// has none, and more than `UIO_MAXIOV` vectors are `EMSGSIZE`.
pub(super) fn read_msghdr(c: &Ctx<'_>, at: u64) -> Result<MsgHdr, Errno> {
    let b = c.read_mem(at, Layout::of(c).msghdr as usize)?;
    let q = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
    let d = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
    let mut m = if c.compat {
        MsgHdr {
            name: u64::from(d(0)),
            namelen: d(4) as i32,
            iov: u64::from(d(8)),
            iovlen: u64::from(d(12)),
            control: u64::from(d(16)),
            controllen: u64::from(d(20)),
            flags: d(24),
        }
    } else {
        MsgHdr {
            name: q(0),
            namelen: d(8) as i32,
            iov: q(16),
            iovlen: q(24),
            control: q(32),
            controllen: q(40),
            flags: d(48),
        }
    };
    if m.name == 0 {
        m.namelen = 0;
    }
    if m.namelen < 0 {
        return Err(Errno(EINVAL));
    }
    m.namelen = m.namelen.min(SOCKADDR_STORAGE_SIZE);
    if m.iovlen > UIO_MAXIOV {
        return Err(Errno(EMSGSIZE));
    }
    Ok(m)
}

/// A send's `msg_name` (`move_addr_to_kernel`), if it has one.
pub(super) fn msg_name(c: &Ctx<'_>, m: &MsgHdr) -> Result<Option<Vec<u8>>, Errno> {
    Ok(if m.namelen > 0 {
        let len = if c.arm_oabi {
            super::compat::arm::sockaddr_len(c, m.name, m.namelen as u64)
        } else {
            m.namelen as u64
        };
        Some(c.read_mem(m.name, len as usize)?)
    } else {
        None
    })
}

/// Write the result fields that `recvmsg` owns after a successful receive.
pub(super) fn write_result(c: &Ctx<'_>, at: u64, flags: u32, controllen: u64) -> Result<(), Errno> {
    let layout = Layout::of(c);
    c.write_u32(at + layout.flags, flags)?;
    if c.compat {
        c.write_u32(at + layout.controllen, controllen as u32)
    } else {
        c.write_u64(at + layout.controllen, controllen)
    }
}
