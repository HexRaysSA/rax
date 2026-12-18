/// Intent of a guest memory access, used by `VCpu::translate_addr` to select
/// the correct permission check when walking translation structures, and to tag
/// recorded accesses ([`MemRecord`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum MemAccess {
    /// Data read.
    Read,
    /// Data write.
    Write,
    /// Instruction fetch.
    Exec,
}

/// A single recorded guest memory access, surfaced to embedders via per-access
/// memory hooks. Produced by backends that implement `VCpu::set_mem_recording`
/// and collected through `VCpu::drain_mem_records`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MemRecord {
    /// Kind of access: [`MemAccess::Read`], [`MemAccess::Write`], or
    /// [`MemAccess::Exec`] (instruction fetch).
    pub access: MemAccess,
    /// Guest virtual/linear address of the access.
    pub addr: u64,
    /// Access width in bytes.
    pub size: u8,
    /// The value read or written, little-endian, truncated to 64 bits (the low
    /// 8 bytes for wider vector accesses; 0 for fetches).
    pub value: u64,
    /// Address of the instruction that performed the access, when the backend
    /// knows it. Instruction-fetch records carry the fetch address. Backends
    /// that do not track RIP per access report zero.
    pub rip: u64,
}
