//! The actual AIO table participates in moving its ring VMA. The ring's
//! backing identity, not a worker-supplied slot or address, finds its context.

use super::Table;
use crate::abi::errno::Errno;
use crate::abi::errno_table::EINVAL;
use crate::abi::vma_flags;
use rax_user_core::mm::{Backing, Vma};
use std::sync::Arc;

impl Table {
    /// `aio_ring_mremap`: an inherited ring without a live context is EINVAL.
    pub(crate) fn ring_owner(&self, vma: &Vma) -> Result<Option<usize>, Errno> {
        if vma.flags & vma_flags::AIO_RING == 0 {
            return Ok(None);
        }
        let Backing::Shared { object, .. } = &vma.backing else {
            return Err(Errno(EINVAL));
        };
        self.contexts
            .iter()
            .position(|x| x.as_ref().is_some_and(|x| Arc::ptr_eq(&x.ring, object)))
            .map(Some)
            .ok_or(Errno(EINVAL))
    }

    /// Publish the new user context address after the mapping has moved.
    pub(crate) fn ring_moved(&mut self, owner: Option<usize>, to: u64) {
        if let Some(ctx) = owner.and_then(|i| self.contexts[i].as_mut()) {
            ctx.id = to;
        }
    }
}
