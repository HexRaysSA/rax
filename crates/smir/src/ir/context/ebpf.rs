/// Internal call phase remaining after an externally handled legacy syscall.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EbpfPendingCall {
    pub target_pc: u64,
    pub return_pc: u64,
    pub fault_pc: u64,
}

/// eBPF / Solana SBPF register state
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EbpfRegState {
    /// Execution policy shared with the direct CPU.
    pub config: rax_model_ebpf::EbpfConfig,
    /// Callee-preserved state and architectural return PCs.
    pub call_frames: Vec<rax_model_ebpf::EbpfCallFrame>,
    /// Deferred internal resolution when one legacy key identifies both calls.
    pub pending_call: Option<EbpfPendingCall>,
    /// General-purpose registers `r0..r10` (`r10` is frame pointer `fp`).
    pub r: [u64; 11],
    /// Program counter in bytes.
    pub pc: u64,
}

impl EbpfRegState {
    pub fn new() -> Self {
        Self::with_config(rax_model_ebpf::EbpfConfig::default())
    }

    pub fn with_config(config: rax_model_ebpf::EbpfConfig) -> Self {
        let mut r = [0u64; 11];
        r[10] = config.initial_frame_pointer();
        Self {
            config,
            call_frames: Vec::new(),
            pending_call: None,
            r,
            pc: 0,
        }
    }

    pub fn get_r(&self, n: u8) -> u64 {
        self.r.get(n as usize).copied().unwrap_or(0)
    }

    pub fn set_r(&mut self, n: u8, val: u64) {
        if let Some(slot) = self.r.get_mut(n as usize) {
            *slot = val;
        }
    }
}
