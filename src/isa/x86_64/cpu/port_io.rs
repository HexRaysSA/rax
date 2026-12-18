use super::*;

impl X86_64Vcpu {
    pub(in crate::isa::x86_64) fn set_io_pending_reg(&mut self, port: u16, size: u8) {
        self.io_pending = Some(IoPending {
            port: Some(port),
            size,
            target: IoInTarget::Reg,
            count: 1,
            reply: None,
            completion_error: None,
        });
    }

    pub(in crate::isa::x86_64) fn set_io_pending_mem(&mut self, port: u16, size: u8, addr: u64) {
        self.io_pending = Some(IoPending {
            port: Some(port),
            size,
            target: IoInTarget::Mem { addr },
            count: 1,
            reply: None,
            completion_error: None,
        });
    }

    /// Stage a batched `rep ins` block: `count` consecutive `size`-byte elements
    /// written to memory starting at `addr` (forward). Completed in one shot by
    /// [`Self::complete_io_in`] from the data the backend reads off the port.
    pub(in crate::isa::x86_64) fn set_io_pending_block(
        &mut self,
        port: u16,
        size: u8,
        addr: u64,
        count: u32,
    ) {
        self.io_pending = Some(IoPending {
            port: Some(port),
            size,
            target: IoInTarget::Mem { addr },
            count,
            reply: None,
            completion_error: None,
        });
    }
}
