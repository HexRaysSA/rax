//! Convention under which a region continues in another one that keeps its frame.
//!
//! A region that leaves for the entry of `GuestRegs::chain_table` at its target
//! jumps to [`X86ChainEntry::linked_address`](super::X86ChainEntry). The frame
//! pointer RBP and the words of the entry trampoline above it stay, with the
//! guest RBP at `[rbp]`. The guest registers are in their host registers, the
//! instructions are counted, and RSP is free. DF is that of the guest. The other
//! status flags are in a word of the trampoline instead of the host flags, because
//! most regions replace them before they read them. A region with the address of
//! the next one in `host_address` only has a routine as its linked address, which
//! restores the flags and removes the frame.
//!
//! The host has its own MXCSR there, and that of the guest is in the state. To
//! exchange the two costs more than the rest of a transfer. A region that uses the
//! guest MXCSR therefore leaves it in the host and jumps to
//! [`X86ChainEntry::mxcsr_address`](super::X86ChainEntry). A region that uses it as
//! well has an entry there that does not load it. For all others, the address is
//! that of a routine that ends the use and continues at the linked address.
//!
//! To store the flags costs more than most guest instructions. The word can have
//! a recipe instead, which says how to compute them from two other words: the
//! operands of the instruction that has set them, or its result. The routine at
//! [`X86_LINK_SETTLE_AT_RBP`] replaces it with the flags. Code that wants to read
//! them calls it first.
//!
//! The other words belong to the code between two regions. Within a region, only
//! the ones of the flags and the routine have a meaning.

/// Offset from RBP to the status flags of the guest, as LAHF and SETO leave them
/// in AX: OF in bit 0, and SF, ZF, AF, PF and CF at their places in AH. The bits
/// above them have no meaning. Bit 1 of AH is set, and clear in a recipe.
pub const X86_LINK_FLAGS_AT_RBP: i32 = 48;
/// Offsets from RBP to the guest RAX, RSI and RDI during the search for the next
/// region.
pub const X86_LINK_SAVED_AT_RBP: [i32; 3] = [56, 64, 72];
/// Offset from RBP to the host address to continue at. In front of the search it
/// is the guest PC that a CALL continues at.
pub const X86_LINK_TARGET_AT_RBP: i32 = 80;
/// Offset from RBP to the address of the entry in `GuestRegs::chain_table`. In
/// front of the search it is the count of the instructions that a CALL or a RET
/// completes.
pub const X86_LINK_ENTRY_AT_RBP: i32 = 88;
/// Offset from RBP to the guest PC of the transfer, where the region ends if the
/// transfer faults.
pub const X86_LINK_PC_AT_RBP: i32 = 96;
/// Offsets from RBP to the two operands of a recipe.
pub const X86_LINK_OPERANDS_AT_RBP: [i32; 2] = [104, 112];
/// Offset from RBP to the address of the routine that replaces a recipe with the
/// flags. It changes no register and no other word.
pub const X86_LINK_SETTLE_AT_RBP: i32 = 120;
/// Offset from RBP to the return address that a CALL stores.
pub const X86_LINK_RETURN_AT_RBP: i32 = 128;

/// Offset from RBP to the end of the words.
pub const X86_LINK_END_AT_RBP: i32 = 136;

/// Where a region that keeps its frame can continue in another one, as offsets in
/// the code of the latter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86LinkedEntry {
    /// The entry for a host with its own MXCSR.
    pub linked: usize,
    /// The entry for a host with the guest MXCSR, if the region uses it.
    pub with_mxcsr: Option<usize>,
}

impl X86LinkedEntry {
    /// The same entries `distance` bytes behind.
    pub fn behind(self, distance: usize) -> Self {
        Self {
            linked: self.linked + distance,
            with_mxcsr: self.with_mxcsr.map(|offset| offset + distance),
        }
    }
}

/// Byte of the word of the flags that tells whether it is a recipe, and bit that
/// a recipe has clear there.
pub const X86_LINK_FLAGS_KIND: (i32, u8) = (1, 1 << 1);

/// The recipe of an instruction with two operands of `width` bits: the flags of
/// their sum, or of the difference with [`SUBTRACTS`](Self::SUBTRACTS).
///
/// The lowest byte has the number of bits above an operand in its word. The next
/// one has the bits below. The next two have an operand for
/// [`IMMEDIATE`](Self::IMMEDIATE), and the two behind them one flag each for
/// [`CARRY`](Self::CARRY) and [`OVERFLOW`](Self::OVERFLOW).
pub struct X86FlagRecipe;

impl X86FlagRecipe {
    /// The first word has the result of the instruction, not an operand.
    pub const RESULT: u8 = 1 << 0;
    pub const SUBTRACTS: u8 = 1 << 2;
    /// The second operand is 0, which gives the flags of a logical operation.
    pub const SINGLE: u8 = 1 << 3;
    /// The second operand is the signed value in the recipe.
    pub const IMMEDIATE: u8 = 1 << 4;
    /// The flags are those of the logical product of the operands.
    pub const AND: u8 = 1 << 5;
    /// CF is in the recipe.
    pub const CARRY: u8 = 1 << 6;
    /// OF is in the recipe.
    pub const OVERFLOW: u8 = 1 << 7;

    /// Offsets of the immediate operand, CF and OF in the word.
    pub const IMMEDIATE_AT: i32 = 2;
    pub const CARRY_AT: i32 = 4;
    pub const OVERFLOW_AT: i32 = 5;

    /// Lower half of the word, with an immediate operand of 0 unless the kind has
    /// one.
    pub const fn word(kind: u8, width: u32, immediate: i16) -> u32 {
        assert!(kind & X86_LINK_FLAGS_KIND.1 == 0);
        (64 - width) | (kind as u32) << 8 | (immediate as u16 as u32) << 16
    }
}
