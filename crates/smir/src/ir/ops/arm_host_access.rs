//! A64 loads and stores that an AArch64 host executes in their original
//! encoding, at a host address.

use crate::ir::types::{Address, ArchReg, ArmReg, SrcOperand, VReg};

/// The base-register update of a pre-indexed or post-indexed access.
#[derive(Clone, Debug, PartialEq)]
pub struct ArmWriteback {
    pub register: VReg,
    /// The amount that is added to `register`.
    pub amount: SrcOperand,
}

/// One guest load, store or atomic operation, with its writeback.
///
/// The host executes `host` if the whole access hits the inline TLB, so the
/// access keeps the atomicity, the ordering and the element order of the
/// instruction. If not, the interpreter executes the guest instruction at the
/// operation's guest PC, including the writeback, and native code continues
/// after it. No guest register may change before the operation, and none does if
/// the access faults.
///
/// Whoever creates the operation has to know that the host implements `host`. The
/// lowerer for x86-64 hosts translates some encodings and rejects the others. The
/// SMIR interpreter does not support the operation.
#[derive(Clone, Debug, PartialEq)]
pub struct ArmHostAccess {
    /// The transfer with nothing but a base register as its address, whose field
    /// is zero. The other register fields name guest registers. `DC ZVA` has its
    /// address in `Rt`.
    pub host: u32,
    pub address: Address,
    pub writeback: Option<ArmWriteback>,
    /// Check the permissions of EL0, as `LDTR` and `STTR` do at EL1.
    pub unprivileged: bool,
}

/// `DC ZVA, X0`.
const DC_ZVA: u32 = 0xd50b_7420;
/// Bytes that `DC ZVA` clears on every host that supports this operation.
pub const ARM_ZERO_BLOCK_BYTES: u32 = 64;

/// How an instruction uses a general-purpose register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GeneralUse {
    Read,
    Write,
    Update,
}

/// A field that names a general-purpose register, or an even one and the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GeneralField {
    /// Position of the lowest bit.
    pub(crate) shift: u32,
    pub(crate) pair: bool,
    pub(crate) usage: GeneralUse,
}

impl GeneralField {
    const fn new(shift: u32, usage: GeneralUse) -> Self {
        Self {
            shift,
            pair: false,
            usage,
        }
    }

    const fn pair(shift: u32, usage: GeneralUse) -> Self {
        Self {
            shift,
            pair: true,
            usage,
        }
    }

    /// The registers that the field names in `host`, without `XZR`.
    pub(crate) fn registers(self, host: u32) -> impl Iterator<Item = VReg> {
        let first = host >> self.shift & 31;
        (first..=first + u32::from(self.pair))
            .filter(|&number| number < 31)
            .map(|number| VReg::Arch(ArchReg::Arm(ArmReg::X(number as u8))))
    }
}

/// What the host word transfers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Transfer {
    /// The first vector register. The others follow it, except the second one of
    /// a pair.
    first: u32,
    second: u32,
    vectors: u32,
    general: [Option<GeneralField>; 3],
    bytes: u32,
    load: bool,
    store: bool,
    /// The access is ordered or atomic, and has to be aligned.
    ordered: bool,
}

impl Transfer {
    fn vectors(host: u32, count: u32, bytes: u32) -> Self {
        let first = host & 31;
        Self {
            first,
            second: first + 1,
            vectors: count,
            general: [None; 3],
            bytes,
            load: host >> 22 & 1 != 0,
            store: host >> 22 & 1 == 0,
            ordered: false,
        }
    }

    fn general(fields: [Option<GeneralField>; 2], bytes: u32) -> Self {
        let [first, second] = fields;
        Self {
            first: 0,
            second: 0,
            vectors: 0,
            general: [first, second, None],
            bytes,
            load: false,
            store: false,
            ordered: false,
        }
    }

    /// A load to `Rt`, or a store from it.
    fn single(load: bool, bytes: u32) -> Self {
        let usage = if load {
            GeneralUse::Write
        } else {
            GeneralUse::Read
        };
        Self {
            load,
            store: !load,
            ..Self::general([Some(GeneralField::new(0, usage)), None], bytes)
        }
    }

    fn ordered(self) -> Self {
        Self {
            ordered: true,
            ..self
        }
    }
}

fn decode(host: u32) -> Option<Transfer> {
    decode_vectors(host)
        .or_else(|| decode_general(host))
        .or_else(|| decode_exclusive(host))
}

/// LDXR, STXR and the pairs, LDXP and STXP, with their acquire and release forms.
///
/// The status of a store can be one of its other registers, which is CONSTRAINED
/// UNPREDICTABLE. The lowerer reads them before it writes the status.
fn decode_exclusive(host: u32) -> Option<Transfer> {
    use GeneralUse::{Read, Write};
    let field = |low: u32| host >> low & 31;
    let pair = host & 0xbfa0_03e0 == 0x8820_0000;
    let single = host & 0x3fa0_7fe0 == 0x0800_7c00;
    if !pair && !single {
        return None;
    }
    let load = host >> 22 & 1 != 0;
    let (rt, rt2, rs) = (field(0), field(10), field(16));
    // Two equal destinations are UNDEFINED on this CPU.
    let valid = !load || rs == 31 && !(pair && rt == rt2);
    let usage = if load { Write } else { Read };
    let general = [
        Some(GeneralField::new(0, usage)),
        pair.then_some(GeneralField::new(10, usage)),
        (!load).then_some(GeneralField::new(16, Write)),
    ];
    let bytes = (1 << (host >> 30)) << u32::from(pair);
    valid.then_some(Transfer {
        general,
        load,
        store: !load,
        ordered: true,
        ..Transfer::general([None; 2], bytes)
    })
}

fn decode_vectors(host: u32) -> Option<Transfer> {
    let full = host >> 30 & 1 != 0;
    // LD1 to LD4 and ST1 to ST4, multiple structures.
    if host & 0xbfbf_03e0 == 0x0c00_0000 {
        let (count, interleaved) = match host >> 12 & 15 {
            0b0000 => (4, true),
            0b0010 => (4, false),
            0b0100 => (3, true),
            0b0110 => (3, false),
            0b0111 => (1, false),
            0b1000 => (2, true),
            0b1010 => (2, false),
            _ => return None,
        };
        if interleaved && !full && host >> 10 & 3 == 3 {
            return None;
        }
        let bytes = if full { 16 } else { 8 };
        return Some(Transfer::vectors(host, count, count * bytes));
    }
    // Single structures to and from one lane, and to all lanes.
    if host & 0xbf9f_03e0 == 0x0d00_0000 {
        let opcode = host >> 13 & 7;
        let size = host >> 10 & 3;
        let selected = host >> 12 & 1;
        let count = ((opcode & 1) << 1 | host >> 21 & 1) + 1;
        let element = match (opcode >> 1, size) {
            (0, _) => 1,
            (1, 0 | 2) => 2,
            (2, 0) => 4,
            (2, 1) if selected == 0 => 8,
            (3, _) if selected == 0 && host >> 22 & 1 != 0 => 1 << size,
            _ => return None,
        };
        return Some(Transfer::vectors(host, count, count * element));
    }
    // LDR and STR of B, H, S, D and Q registers.
    if host & 0x3f3f_ffe0 == 0x3d00_0000 {
        let bytes = match (host >> 23 & 1, host >> 30) {
            (0, size) => 1 << size,
            (_, 0) => 16,
            _ => return None,
        };
        return Some(Transfer::vectors(host, 1, bytes));
    }
    // LDP and STP of S, D and Q registers.
    if host & 0x3fbf_83e0 == 0x2d00_0000 {
        let opc = host >> 30;
        let pair = Transfer {
            second: host >> 10 & 31,
            ..Transfer::vectors(host, 2, 8 << (opc & 3))
        };
        let unallocated = opc == 3 || pair.load && pair.first == pair.second;
        return (!unallocated).then_some(pair);
    }
    None
}

fn decode_general(host: u32) -> Option<Transfer> {
    use GeneralUse::{Read, Update, Write};
    const RT: u32 = 0;
    const RT2: u32 = 10;
    const RS: u32 = 16;

    if host == DC_ZVA {
        return Some(Transfer {
            store: true,
            ..Transfer::general([None; 2], ARM_ZERO_BLOCK_BYTES)
        });
    }
    let size = host >> 30;
    let bytes = 1 << size;
    // The base register.
    if host >> 5 & 31 != 0 {
        return None;
    }
    // LDR and STR, then LDAPUR and STLUR, with their sign-extending forms.
    let plain = host & 0x3f3f_ffe0 == 0x3900_0000;
    if plain || host & 0x3f3f_ffe0 == 0x1900_0000 {
        let opc = host >> 22 & 3;
        if opc == 2 && size == 3 || opc == 3 && size >= 2 {
            return None;
        }
        let transfer = Transfer::single(opc != 0, bytes);
        return Some(if plain { transfer } else { transfer.ordered() });
    }
    // LDP and STP of W and X registers.
    if host & 0x7fbf_83e0 == 0x2900_0000 {
        let load = host >> 22 & 1 != 0;
        let usage = if load { Write } else { Read };
        let fields = [RT, RT2].map(|shift| Some(GeneralField::new(shift, usage)));
        let pair = Transfer {
            load,
            store: !load,
            ..Transfer::general(fields, 8 << (host >> 31))
        };
        let unallocated = load && host >> RT & 31 == host >> RT2 & 31;
        return (!unallocated).then_some(pair);
    }
    // LDAR, STLR and LDAPR.
    let load = match host & 0x3fff_ffe0 {
        0x08df_fc00 | 0x38bf_c000 => Some(true),
        0x089f_fc00 => Some(false),
        _ => None,
    };
    if let Some(load) = load {
        return Some(Transfer::single(load, bytes).ordered());
    }
    let atomic = |fields, bytes| {
        Transfer {
            load: true,
            store: true,
            ..Transfer::general(fields, bytes)
        }
        .ordered()
    };
    // LDADD, LDCLR, LDEOR, LDSET, LDSMAX, LDSMIN, LDUMAX, LDUMIN and SWP.
    if host & 0x3f20_0c00 == 0x3820_0000 && host >> 12 & 15 <= 8 {
        let fields = [
            Some(GeneralField::new(RT, Write)),
            Some(GeneralField::new(RS, Read)),
        ];
        return Some(atomic(fields, bytes));
    }
    // CAS.
    if host & 0x3fa0_7c00 == 0x08a0_7c00 {
        let fields = [
            Some(GeneralField::new(RT, Read)),
            Some(GeneralField::new(RS, Update)),
        ];
        return Some(atomic(fields, bytes));
    }
    // CASP of two pairs, which start with even registers.
    if host & 0xbfa0_7c00 == 0x0820_7c00 {
        let fields = [
            Some(GeneralField::pair(RT, Read)),
            Some(GeneralField::pair(RS, Update)),
        ];
        let even = host >> RT & 1 == 0 && host >> RS & 1 == 0;
        return even.then(|| atomic(fields, 8 << size));
    }
    None
}

impl ArmHostAccess {
    /// Number of bytes that the access transfers, or `None` if `host` is not a
    /// form that the operation represents.
    pub fn bytes(&self) -> Option<u32> {
        decode(self.host).map(|transfer| transfer.bytes)
    }

    /// Whether the access reads memory. Ordered accesses count as reads and
    /// writes, which keeps other accesses on their side.
    pub fn reads(&self) -> bool {
        decode(self.host).is_none_or(|transfer| transfer.load || transfer.ordered)
    }

    /// Whether the access writes memory, with the same exception.
    pub fn writes(&self) -> bool {
        decode(self.host).is_none_or(|transfer| transfer.store || transfer.ordered)
    }

    /// Whether the access needs write permission.
    pub fn stores(&self) -> bool {
        decode(self.host).is_none_or(|transfer| transfer.store)
    }

    /// Whether the host may execute the access only at a multiple of its size.
    pub(crate) fn needs_alignment(&self) -> bool {
        decode(self.host).is_some_and(|transfer| transfer.ordered)
    }

    /// Whether the access is one of the bytes at its address, at any alignment and
    /// with the permissions of the current privilege.
    pub(crate) fn is_ordinary(&self) -> bool {
        !self.unprivileged && !self.clears_block() && !self.needs_alignment()
    }

    /// Number of elements of the access if `host` has a field for a distance in
    /// units of an element: 1 for LDR and STR, 2 for LDP and STP.
    pub(crate) fn elements(&self) -> Option<u32> {
        if self.host & 0x3b3f_ffe0 == 0x3900_0000 {
            return Some(1);
        }
        (self.host & 0x3bbf_83e0 == 0x2900_0000).then_some(2)
    }

    /// `host` with the general-purpose register that holds the host address, and
    /// with a distance of `offset` elements. Needs [`Self::elements`].
    pub(crate) fn with_offset(&self, register: u8, offset: u32) -> u32 {
        let shift = if self.elements() == Some(1) { 10 } else { 15 };
        self.with_base(register) | offset << shift
    }

    /// `host` with a base and an index register. The index counts elements if it
    /// `is_scaled` and bytes otherwise. The access has one element.
    pub(crate) fn with_index(&self, register: u8, index: u8, is_scaled: bool) -> u32 {
        const UNSIGNED_OFFSET: u32 = 1 << 24;
        const X_INDEX: u32 = 1 << 21 | 0b011 << 13 | 0b10 << 10;
        let index = u32::from(index) << 16 | u32::from(is_scaled) << 12;
        self.with_base(register) & !UNSIGNED_OFFSET | X_INDEX | index
    }

    /// Whether the access clears the aligned block that contains its address.
    pub(crate) fn clears_block(&self) -> bool {
        self.host == DC_ZVA
    }

    /// Whether the access arms or tests the exclusive monitor. The lowerer
    /// replaces it, because the monitor of the host does not last until the store.
    pub fn is_exclusive(&self) -> bool {
        decode_exclusive(self.host).is_some()
    }

    /// The fields that name general-purpose registers.
    pub(crate) fn general_fields(&self) -> impl Iterator<Item = GeneralField> {
        decode(self.host)
            .into_iter()
            .flat_map(|transfer| transfer.general)
            .flatten()
    }

    /// `host` with the general-purpose register that holds the host address.
    pub(crate) fn with_base(&self, register: u8) -> u32 {
        let shift = if self.host == DC_ZVA { 0 } else { 5 };
        self.host | u32::from(register) << shift
    }

    fn vectors(&self) -> impl Iterator<Item = VReg> {
        let (first, second, count) = decode(self.host).map_or((0, 0, 0), |transfer| {
            (transfer.first, transfer.second, transfer.vectors)
        });
        (0..count).map(move |index| {
            let number = if index == 1 { second } else { first + index };
            VReg::Arch(ArchReg::Arm(ArmReg::V((number & 31) as u8)))
        })
    }

    /// Registers that the access may read. Loads count their vector registers
    /// too, because a load of one lane keeps the others.
    pub(crate) fn sources(&self) -> Vec<VReg> {
        let mut registers: Vec<VReg> = self.vectors().collect();
        for field in self.general_fields() {
            if field.usage != GeneralUse::Write {
                registers.extend(field.registers(self.host));
            }
        }
        registers.extend(self.address.regs());
        if let Some(writeback) = &self.writeback {
            registers.push(writeback.register);
            registers.extend(writeback.amount.regs());
        }
        registers
    }

    pub(crate) fn destinations(&self) -> Vec<VReg> {
        let mut registers: Vec<VReg> = self.vectors().filter(|_| !self.stores()).collect();
        for field in self.general_fields() {
            if field.usage != GeneralUse::Read {
                registers.extend(field.registers(self.host));
            }
        }
        registers.extend(self.writeback.as_ref().map(|writeback| writeback.register));
        registers
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn access(host: u32) -> ArmHostAccess {
        ArmHostAccess {
            host,
            address: Address::Absolute(0),
            writeback: None,
            unprivileged: false,
        }
    }

    #[test]
    fn vector_transfers_have_the_registers_and_size_of_the_instruction() {
        // (word without base register, vector registers, bytes)
        let cases: &[(u32, &[u8], u32)] = &[
            (0x4c40_201e, &[30, 31, 0, 1], 64), // ld1 {v30-v1.16b}, [x0]
            (0x0c40_7400, &[0], 8),             // ld1 {v0.4h}, [x0]
            (0x4c00_4801, &[1, 2, 3], 48),      // st3 {v1.4s-v3.4s}, [x0]
            (0x4c40_8c02, &[2, 3], 32),         // ld2 {v2.2d, v3.2d}, [x0]
            (0x4d40_1c03, &[3], 1),             // ld1 {v3.b}[15], [x0]
            (0x0d60_a405, &[5, 6, 7, 8], 32),   // ld4 {v5.d-v8.d}[0], [x0]
            (0x4d40_e804, &[4, 5, 6], 12),      // ld3r {v4.4s-v6.4s}, [x0]
            (0x3dc0_0007, &[7], 16),            // ldr q7, [x0]
            (0x7d00_0007, &[7], 2),             // str h7, [x0]
            (0xad00_0c02, &[2, 3], 32),         // stp q2, q3, [x0]
            (0x2d40_0409, &[9, 1], 8),          // ldp s9, s1, [x0]
        ];
        for &(host, registers, bytes) in cases {
            let access = access(host);
            assert_eq!(access.bytes(), Some(bytes), "{host:#010x}");
            let numbers: Vec<VReg> = registers
                .iter()
                .map(|&number| VReg::Arch(ArchReg::Arm(ArmReg::V(number))))
                .collect();
            assert_eq!(access.sources(), numbers, "{host:#010x}");
            let loaded = if access.stores() { Vec::new() } else { numbers };
            assert_eq!(access.destinations(), loaded, "{host:#010x}");
            assert!(!access.needs_alignment(), "{host:#010x}");
        }
    }

    #[test]
    fn general_transfers_have_the_registers_and_size_of_the_instruction() {
        // (word without base register, sources, destinations, bytes)
        let cases: &[(u32, &[u8], &[u8], u32)] = &[
            (0xf940_0003, &[], &[3], 8),              // ldr x3, [x0]
            (0x3900_0004, &[4], &[], 1),              // strb w4, [x0]
            (0xb980_001e, &[], &[30], 4),             // ldrsw x30, [x0]
            (0x79c0_001f, &[], &[], 2),               // ldrsh wzr, [x0]
            (0xa940_0801, &[], &[1, 2], 16),          // ldp x1, x2, [x0]
            (0x2900_7c02, &[2], &[], 8),              // stp w2, wzr, [x0]
            (0xc8df_fc05, &[], &[5], 8),              // ldar x5, [x0]
            (0x489f_fc06, &[6], &[], 2),              // stlrh w6, [x0]
            (0xb8bf_c007, &[], &[7], 4),              // ldapr w7, [x0]
            (0x9940_0008, &[], &[8], 4),              // ldapur w8, [x0]
            (0xf8e9_000a, &[9], &[10], 8),            // ldaddal x9, x10, [x0]
            (0xb82b_801f, &[11], &[], 4),             // swp w11, wzr, [x0]
            (0xc8ec_fc0d, &[13, 12], &[12], 8),       // casal x12, x13, [x0]
            (0x0822_7c04, &[4, 5, 2, 3], &[2, 3], 8), // casp w2, w3, w4, w5, [x0]
            (0xd50b_7420, &[], &[], 64),              // dc zva, x0
            (0x085f_7c01, &[], &[1], 1),              // ldxrb w1, [x0]
            (0xc85f_fc1f, &[], &[], 8),               // ldaxr xzr, [x0]
            (0x8802_7c01, &[1], &[2], 4),             // stxr w2, w1, [x0]
            (0xc81f_fc1f, &[], &[], 8),               // stlxr wzr, xzr, [x0]
            (0xc87f_8801, &[], &[1, 2], 16),          // ldaxp x1, x2, [x0]
            (0xc823_0801, &[1, 2], &[3], 16),         // stxp w3, x1, x2, [x0]
            (0x887f_0801, &[], &[1, 2], 8),           // ldxp w1, w2, [x0]
            (0x8823_fc01, &[1], &[3], 8),             // stlxp w3, w1, wzr, [x0]
            (0xc801_7c01, &[1], &[1], 8),             // stxr w1, x1, [x0]
            (0xc822_0801, &[1, 2], &[2], 16),         // stxp w2, x1, x2, [x0]
        ];
        let registers = |numbers: &[u8]| -> Vec<VReg> {
            numbers
                .iter()
                .map(|&number| VReg::Arch(ArchReg::Arm(ArmReg::X(number))))
                .collect()
        };
        for &(host, sources, destinations, bytes) in cases {
            let access = access(host);
            assert_eq!(access.bytes(), Some(bytes), "{host:#010x}");
            assert_eq!(access.sources(), registers(sources), "{host:#010x}");
            assert_eq!(
                access.destinations(),
                registers(destinations),
                "{host:#010x}"
            );
        }
    }

    #[test]
    fn ordered_accesses_are_reads_and_writes() {
        for (host, reads, writes, stores) in [
            (0xf940_0003, true, false, false), // ldr x3, [x0]
            (0xf900_0003, false, true, true),  // str x3, [x0]
            (0xc8df_fc05, true, true, false),  // ldar x5, [x0]
            (0xc89f_fc05, true, true, true),   // stlr x5, [x0]
            (0xf829_000a, true, true, true),   // ldadd x9, x10, [x0]
            (0xc85f_7c05, true, true, false),  // ldxr x5, [x0]
            (0xc806_7c05, true, true, true),   // stxr w6, x5, [x0]
        ] {
            let access = access(host);
            let effects = (access.reads(), access.writes(), access.stores());
            assert_eq!(effects, (reads, writes, stores), "{host:#010x}");
        }
    }

    #[test]
    fn a_distance_and_an_index_have_their_fields() {
        for (host, elements, offset, expected) in [
            (0xbd40_0000, 1, 2, 0xbd40_0820),    // ldr s0, [x1, #8]
            (0x3d80_0003, 1, 2, 0x3d80_0823),    // str q3, [x1, #32]
            (0x7940_0004, 1, 3, 0x7940_0c24),    // ldrh w4, [x1, #6]
            (0x2d40_0409, 2, 4, 0x2d42_0429),    // ldp s9, s1, [x1, #16]
            (0xa900_7c02, 2, 0x7f, 0xa93f_fc22), // stp x2, xzr, [x1, #-8]
        ] {
            let access = access(host);
            assert_eq!(access.elements(), Some(elements), "{host:#010x}");
            assert_eq!(access.with_offset(1, offset), expected, "{host:#010x}");
        }
        for (host, is_scaled, expected) in [
            (0xbd40_0000, true, 0xbc62_7820),  // ldr s0, [x1, x2, lsl #2]
            (0xbd40_0000, false, 0xbc62_6820), // ldr s0, [x1, x2]
            (0x3d80_0003, true, 0x3ca2_7823),  // str q3, [x1, x2, lsl #4]
        ] {
            let word = access(host).with_index(1, 2, is_scaled);
            assert_eq!(word, expected, "{host:#010x}");
        }
        for host in [
            0x4c40_7000, // ld1 {v0.16b}, [x0]
            0xc8df_fc05, // ldar x5, [x0]
            0x9940_0008, // ldapur w8, [x0]
            0xd50b_7420, // dc zva, x0
        ] {
            assert_eq!(access(host).elements(), None, "{host:#010x}");
        }
    }

    #[test]
    fn other_words_are_refused() {
        for host in [
            0x0c40_8c00, // ld2 {v0.1d, v1.1d} is reserved
            0x0c40_1000, // unallocated opcode
            0x0d00_c000, // st1r does not exist
            0x0d40_4400, // halfword lane with an odd size
            0x0d40_9400, // doubleword lane with S set
            0x7d80_0000, // Q register with a halfword size
            0x2d40_0000, // ldp s0, s0 is unpredictable
            0xed40_0400, // unallocated pair size
            0xa940_0401, // ldp x1, x1, [x0] is unpredictable
            0x6940_0801, // ldpsw x1, x2, [x0]
            0xa940_8801, // ldp x1, x2, [x0, #8]
            0x4c40_7020, // base register X1
            0x4cdf_7000, // post-indexed
            0xf940_0020, // ldr x0, [x1]
            0xf980_0000, // prfm
            0xb9c0_0000, // sign extension of a word to a word
            0xc87f_0401, // ldxp x1, x1, [x0]
            0x887f_0401, // ldxp w1, w1, [x0]
            0x487f_0801, // ldxp of halfwords
            0xc85e_7c00, // ldxr with a status register
            0xc85f_7c20, // ldxr x0, [x1]
            0x0823_7c04, // casp of an odd pair
            0xf83f_9000, // st64b
        ] {
            assert_eq!(access(host).bytes(), None, "{host:#010x}");
        }
    }
}
