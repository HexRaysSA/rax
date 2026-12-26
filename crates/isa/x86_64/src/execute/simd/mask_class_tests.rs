//! Which bytes a masked memory operand accesses.
//!
//! The exception class of an EVEX instruction decides whether elements that its
//! opmask leaves out may fault (Intel SDM Vol. 2A, tables 2-44 and 2-45). The
//! tests find the accessed bytes from the faults of an operand that ends at the
//! end of memory, and compare them with the tables.

use super::lifted::tests::{cpu, raises};
use crate::cpu::X86_64Vcpu;
use rax_core::error::Error;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

/// End of the memory of the test CPU.
const END: u64 = 0x1_0000;
/// Address of the first instruction, and the bytes between two of them.
const CODE: u64 = 0x8000;
const SLOT: usize = 16;
/// Instructions that share one CPU and its memory.
const SHARED: usize = 0x700;
const ALL_MASKED: u32 = 0x1F80;
const UNDEFINED: u8 = 6;

/// Mandatory prefixes in the encoding of EVEX.pp.
const NP: u8 = 0;
const P66: u8 = 1;
const PF3: u8 = 2;
const PF2: u8 = 3;

/// An EVEX encoding with the memory operand `[rbx]` and the opmask K1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Encoding {
    map: u8,
    prefix: u8,
    opcode: u8,
    wide: bool,
    length: u8,
    broadcast: bool,
    /// ModRM.reg, which extends the opcode of the shift groups.
    reg: u8,
    /// The register in `vvvv`, or 0 if the field is unused.
    vvvv: u8,
}

impl Encoding {
    fn bytes(&self, displacement: Option<i8>) -> Vec<u8> {
        let mode = if displacement.is_some() { 0x40 } else { 0 };
        let mut bytes = vec![
            0x62,
            0xF0 | self.map,
            u8::from(self.wide) << 7 | (!self.vvvv & 0xF) << 3 | 4 | self.prefix,
            self.length << 5 | u8::from(self.broadcast) << 4 | 8 | 1,
            self.opcode,
            mode | self.reg << 3 | 3,
        ];
        bytes.extend(displacement.map(|displacement| displacement as u8));
        // The immediate operand of the instructions that have one.
        bytes.push(1);
        bytes
    }

    /// Whether the exception class has no fault suppression: E4NF, E4NF.nb,
    /// E5NF and E6NF. The other classes with this suffix take no opmask.
    fn accesses_every_element(&self) -> bool {
        match (self.map, self.prefix) {
            // VUNPCKLPS, VUNPCKHPS and VSHUFPS.
            (1, NP) => matches!(self.opcode, 0x14 | 0x15 | 0xC6),
            // The unpacking, packing and shuffling instructions, VPMADDWD, the
            // shifts by a count in memory, and those of words by an immediate
            // (table 2-45 lists the latter twice, their descriptions name
            // E4NF.nb).
            (1, P66) => matches!(
                self.opcode,
                0x14 | 0x15
                    | 0x60..=0x63
                    | 0x67..=0x6D
                    | 0x70
                    | 0x71
                    | 0xC6
                    | 0xD1..=0xD3
                    | 0xE1
                    | 0xE2
                    | 0xF1..=0xF3
                    | 0xF5
            ),
            // VMOVSLDUP, VMOVSHDUP and VPSHUFHW.
            (1, PF3) => matches!(self.opcode, 0x12 | 0x16 | 0x70),
            // VMOVDDUP and VPSHUFLW.
            (1, PF2) => matches!(self.opcode, 0x12 | 0x70),
            // VPSHUFB, VPMADDUBSW, VPERMILPS, VPERMILPD, VPERMPS, VPACKUSDW,
            // VPERMD, VPERMI2, VPERMT2, VPMULTISHIFTQB, VPERMB and VPCONFLICT.
            (2, P66) => matches!(
                self.opcode,
                0x00 | 0x04
                    | 0x0C
                    | 0x0D
                    | 0x16
                    | 0x2B
                    | 0x36
                    | 0x75..=0x77
                    | 0x7D..=0x7F
                    | 0x83
                    | 0x8D
                    | 0xC4
            ),
            // VCVTNE2PS2BF16.
            (2, PF2) => self.opcode == 0x72,
            // VPERMQ, VPERMPD, VALIGN, VPERMILPS, VPERMILPD, VPALIGNR, the
            // insertions and extractions, VSHUF, VDBPSADBW and the affine
            // transformations.
            (3, P66) => matches!(
                self.opcode,
                0x00 | 0x01
                    | 0x03..=0x05
                    | 0x0F
                    | 0x18..=0x1B
                    | 0x23
                    | 0x38..=0x3B
                    | 0x42
                    | 0x43
                    | 0xCE
                    | 0xCF
            ),
            _ => false,
        }
    }

    /// Whether the memory operand is the destination.
    fn stores(&self) -> bool {
        match (self.map, self.prefix) {
            (1, NP) => matches!(self.opcode, 0x11 | 0x29),
            (1, P66) => matches!(self.opcode, 0x11 | 0x29 | 0x7F),
            (1, _) => matches!(self.opcode, 0x11 | 0x7F),
            // VPCOMPRESS and VCOMPRESS.
            (2, P66) => matches!(self.opcode, 0x63 | 0x8A | 0x8B),
            // The narrowing moves.
            (2, PF3) => matches!(self.opcode, 0x10..=0x15 | 0x20..=0x25 | 0x30..=0x35),
            // The extractions and VCVTPS2PH.
            (3, P66) => matches!(self.opcode, 0x19 | 0x1B | 0x1D | 0x39 | 0x3B),
            // VMOVSH.
            (5, PF3) => self.opcode == 0x11,
            _ => false,
        }
    }

    /// VMOVAPS, VMOVAPD, VMOVDQA32 and VMOVDQA64.
    fn requires_alignment(&self) -> bool {
        match (self.map, self.prefix) {
            (1, NP) => matches!(self.opcode, 0x28 | 0x29),
            (1, P66) => matches!(self.opcode, 0x28 | 0x29 | 0x6F | 0x7F),
            _ => false,
        }
    }

    fn elements(&self) -> Elements {
        match (self.map, self.prefix, self.opcode) {
            // VPCOMPRESS and VPEXPAND.
            (2, P66, 0x62 | 0x63 | 0x88..=0x8B) => Elements::Compressed,
            _ if self.broadcast => Elements::Shared,
            // An aligned operand is completely in one page.
            _ if self.requires_alignment() => Elements::Shared,
            // The broadcasts. One element of the opmask selects a copy.
            (2, P66, 0x18..=0x1B | 0x58..=0x5B | 0x78 | 0x79) => Elements::Shared,
            _ => Elements::Packed,
        }
    }
}

/// How the bits of the opmask select bytes of the operand.
#[derive(Clone, Copy)]
enum Elements {
    /// Bit `n` selects element `n`.
    Packed,
    /// The operand has one element for each set bit.
    Compressed,
    /// A set bit selects the whole operand.
    Shared,
}

/// Run `encoding`'s instruction at `rip` with its operand `present` bytes in
/// front of the end of memory. Returns `None` for an undefined instruction.
fn completes(cpu: &mut X86_64Vcpu, rip: u64, present: u64, mask: u64) -> Option<bool> {
    cpu.regs.rip = rip;
    cpu.regs.rbx = END.wrapping_sub(present);
    cpu.regs.k[1] = mask;
    cpu.mxcsr = ALL_MASKED;
    let result = cpu.step().map(|_| ());
    if raises(&result, UNDEFINED) {
        None
    } else {
        Some(result.is_ok())
    }
}

/// All encodings with a memory operand and an opmask that the CPU implements,
/// without those that have a vector of addresses.
fn encodings() -> Vec<Encoding> {
    let mut candidates = Vec::new();
    for index in 0..5 * 4 * 256 * 2 * 3 * 2 {
        let map = [1, 2, 3, 5, 6][index / (4 * 256 * 2 * 3 * 2)];
        let opcode = (index / 4) as u8;
        if map == 2 && matches!(opcode, 0x90..=0x93 | 0xA0..=0xA3 | 0xC6 | 0xC7) {
            continue;
        }
        let digits = if map == 1 && matches!(opcode, 0x71..=0x73) {
            0..8
        } else {
            1..2
        };
        let form = index / (4 * 256) % 12;
        for reg in digits {
            for vvvv in [2, 0] {
                candidates.push(Encoding {
                    map,
                    prefix: (index % 4) as u8,
                    opcode,
                    wide: form & 1 != 0,
                    length: (form / 4) as u8,
                    broadcast: form & 2 != 0,
                    reg,
                    vvvv,
                });
            }
        }
    }
    let mut encodings: Vec<Encoding> = Vec::new();
    for shared in candidates.chunks(SHARED) {
        let (mut cpu, memory) = cpu(&[]);
        for (index, encoding) in shared.iter().enumerate() {
            let rip = CODE + (index * SLOT) as u64;
            let code = GuestAddress(rip);
            memory.write_slice(&encoding.bytes(None), code).unwrap();
            // The vvvv field is unused in some of them. Try it with a register
            // first.
            let with_register = Encoding {
                vvvv: 2,
                ..*encoding
            };
            let repeated = encoding.vvvv == 0 && encodings.last() == Some(&with_register);
            if !repeated && completes(&mut cpu, rip, 64, u64::MAX).is_some() {
                encodings.push(*encoding);
            }
        }
    }
    encodings
}

/// Runs an instruction against the end of memory.
struct Probe<'a> {
    cpu: &'a mut X86_64Vcpu,
    rip: u64,
}

impl Probe<'_> {
    /// Whether the instruction with this opmask accesses the bytes from its
    /// operand's address up to `length`, and none behind them.
    fn accesses(&mut self, mask: u64, length: u64) -> bool {
        completes(self.cpu, self.rip, length, mask) == Some(true)
            && (length == 0 || completes(self.cpu, self.rip, length - 1, mask) == Some(false))
    }

    /// The length for `mask`, which is a power of two or 0.
    fn length(&mut self, mask: u64) -> Option<u64> {
        [0, 1, 2, 4, 8, 16, 32, 64]
            .into_iter()
            .find(|&length| self.accesses(mask, length))
    }

    /// Whether the instruction completes at an address `missing` bytes below
    /// address 0, where only the bytes from address 0 on are in memory.
    fn completes_across_zero(&mut self, mask: u64, missing: u64) -> bool {
        completes(self.cpu, self.rip, END + missing, mask) == Some(true)
    }
}

/// The deviations of `encoding` from its exception class and tuple type.
fn deviations(probe: &mut Probe, encoding: &Encoding) -> Vec<String> {
    let mut found = Vec::new();
    let Some(whole) = probe.length(u64::MAX).filter(|&length| length != 0) else {
        return vec!["no operand found".to_string()];
    };
    if encoding.accesses_every_element() {
        found.extend(
            (0..64)
                .map(|bit| 1 << bit)
                .chain([0])
                .filter(|&mask| !probe.accesses(mask, whole))
                .map(|mask| format!("mask {mask:#x} hides a fault")),
        );
        return found;
    }
    if !probe.accesses(0, 0) {
        found.push("fault with an empty mask".to_string());
    }
    let Some(element) = probe.length(1).filter(|&length| length != 0) else {
        found.push("no first element".to_string());
        return found;
    };
    for bit in 0..64 {
        let mask = 1 << bit;
        let length = match encoding.elements() {
            // The operand holds as many elements as the mask selects.
            Elements::Compressed if bit < whole / element => element,
            Elements::Packed if bit < whole / element => (bit + 1) * element,
            // The number of elements in the register is not known here.
            Elements::Shared if probe.accesses(mask, 0) => 0,
            Elements::Shared => whole,
            _ => 0,
        };
        if !probe.accesses(mask, length) {
            found.push(format!("mask {mask:#x} does not access {length} bytes"));
        }
        if matches!(encoding.elements(), Elements::Packed) && 0 < bit && bit < whole / element {
            let later = u64::MAX << bit;
            let missing = bit * element;
            if !probe.completes_across_zero(later, missing) {
                found.push(format!("mask {later:#x} faults in front of address 0"));
            }
            if probe.completes_across_zero(later | mask >> 1, missing) {
                found.push(format!("element {} hides a fault", bit - 1));
            }
        }
    }
    found
}

/// The faults of all masked memory operands follow the exception classes. The
/// factor of a compressed displacement is the length of the operand, or of an
/// element that VPEXPAND and VPCOMPRESS access.
#[test]
fn masked_operands_fault_according_to_the_exception_class() {
    let encodings = encodings();
    let mut deviating = Vec::new();
    for shared in encodings.chunks(SHARED / 2) {
        let (mut cpu, memory) = cpu(&[]);
        for (index, encoding) in shared.iter().enumerate() {
            let rip = CODE + (index * 2 * SLOT) as u64;
            let displaced = rip + SLOT as u64;
            for (rip, displacement) in [(rip, None), (displaced, Some(1))] {
                let code = GuestAddress(rip);
                memory
                    .write_slice(&encoding.bytes(displacement), code)
                    .unwrap();
            }
            let mut probe = Probe { cpu: &mut cpu, rip };
            let mut found = deviations(&mut probe, encoding);
            let whole = probe.length(u64::MAX).unwrap_or(0);
            let factor = match encoding.elements() {
                Elements::Compressed => probe.length(1).unwrap_or(0),
                Elements::Packed | Elements::Shared => whole,
            };
            probe.rip = displaced;
            if !probe.accesses(u64::MAX, whole + factor) {
                found.push(format!("displacement factor is not {factor}"));
            }
            if !found.is_empty() {
                found.truncate(3);
                deviating.push(format!("{encoding:x?}: {}", found.join(", ")));
            }
        }
    }
    check(&encodings, &deviating);
}

fn check(encodings: &[Encoding], deviating: &[String]) {
    // Every implemented form is in the comparison.
    assert!(encodings.len() >= 2789, "{} encodings", encodings.len());
    assert!(
        deviating.is_empty(),
        "{} of {} encodings:\n{}",
        deviating.len(),
        encodings.len(),
        deviating.join("\n")
    );
}

/// Linear address of the only page of operands. The pages around it are not
/// present.
const PAGE: u64 = 0x2_0000;
const NEXT_PAGE: u64 = PAGE + 0x1000;

/// The paging structures, and the frame and the entry of the operand page.
const TABLES: [u64; 4] = [0x1000, 0x2000, 0x3000, 0x4000];
const OPERANDS: u64 = 0x6000;
const OPERANDS_ENTRY: u64 = TABLES[3] + PAGE / 0x1000 * 8;
const PRESENT_AND_WRITABLE: u64 = 3;

/// Enable paging with an identical mapping of the memory and an operand page.
fn enable_paging(cpu: &mut X86_64Vcpu, memory: &GuestMemoryMmap) {
    let write = |value: u64, address: u64| {
        memory
            .write_obj(value | PRESENT_AND_WRITABLE, GuestAddress(address))
            .unwrap();
    };
    for level in 0..3 {
        write(TABLES[level + 1], TABLES[level]);
    }
    for page in (0..END).step_by(0x1000) {
        write(page, TABLES[3] + page / 0x1000 * 8);
    }
    write(OPERANDS, OPERANDS_ENTRY);
    cpu.sregs.cr3 = TABLES[0];
    cpu.sregs.cr4 |= 1 << 5;
    cpu.sregs.cr0 |= 1 << 31 | 1 << 16;
}

#[derive(Debug, PartialEq, Eq)]
enum Access {
    Completes,
    PageFault { address: u64, error_code: u64 },
    OtherFault(String),
}

/// What the instruction at `rip` does with the operand `address`.
fn access(cpu: &mut X86_64Vcpu, rip: u64, address: u64, mask: u64) -> Access {
    cpu.regs.rip = rip;
    cpu.regs.rbx = address;
    cpu.regs.k[1] = mask;
    cpu.mxcsr = ALL_MASKED;
    match cpu.step() {
        Ok(_) => Access::Completes,
        Err(Error::PageFault { vaddr, error_code }) => Access::PageFault {
            address: vaddr,
            error_code,
        },
        Err(error) => Access::OtherFault(error.to_string()),
    }
}

/// A store marks a page as dirty only if its opmask selects an element. A
/// processor may do it for other masks too, but native code does not, and the
/// guest sees the bit in its page table.
#[test]
fn a_store_without_a_selected_element_leaves_its_page_clean() {
    const DIRTY: u64 = 1 << 6;
    let stores: Vec<Encoding> = encodings().into_iter().filter(Encoding::stores).collect();
    let mut deviating = Vec::new();
    let (mut selected, mut empty) = (0, 0);
    for shared in stores.chunks(SHARED) {
        let (mut cpu, memory) = cpu(&[]);
        enable_paging(&mut cpu, &memory);
        for (index, encoding) in shared.iter().enumerate() {
            let rip = CODE + (index * SLOT) as u64;
            let code = GuestAddress(rip);
            memory.write_slice(&encoding.bytes(None), code).unwrap();
            let mut wrong = Vec::new();
            for mask in (0..64).map(|bit| 1 << bit).chain([0]) {
                // A store that has an element faults in the next page.
                let stores = access(&mut cpu, rip, NEXT_PAGE, mask) != Access::Completes;
                *(if stores { &mut selected } else { &mut empty }) += 1;
                let entry = GuestAddress(OPERANDS_ENTRY);
                let clean = OPERANDS | PRESENT_AND_WRITABLE;
                memory.write_obj(clean, entry).unwrap();
                cpu.mmu.flush_tlb();
                let result = access(&mut cpu, rip, PAGE, mask);
                let is_dirty = memory.read_obj::<u64>(entry).unwrap() & DIRTY != 0;
                if result != Access::Completes || is_dirty != stores {
                    wrong.push(format!("mask {mask:#x}: {result:x?} dirty {is_dirty}"));
                }
            }
            if !wrong.is_empty() {
                wrong.truncate(3);
                deviating.push(format!("{encoding:x?}: {}", wrong.join(", ")));
            }
        }
    }
    assert!(selected > 500 && empty > 500, "{selected} {empty}");
    assert!(
        deviating.is_empty(),
        "{} of {} stores:\n{}",
        deviating.len(),
        stores.len(),
        deviating.join("\n")
    );
}

/// The address of a page fault is the first byte of the operand that is not
/// accessible. Elements without a mask bit do not count, wherever the pages
/// divide the operand.
#[test]
fn a_page_fault_reports_the_first_selected_byte() {
    let encodings = encodings();
    let mut deviating = Vec::new();
    for shared in encodings.chunks(SHARED) {
        let (mut cpu, memory) = cpu(&[]);
        enable_paging(&mut cpu, &memory);
        for (index, encoding) in shared.iter().enumerate() {
            let rip = CODE + (index * SLOT) as u64;
            let code = GuestAddress(rip);
            memory.write_slice(&encoding.bytes(None), code).unwrap();
            // The page is not present, and the CPU is in ring 0.
            let error_code = u64::from(encoding.stores()) << 1;
            let mut access = |address: u64, mask: u64| access(&mut cpu, rip, address, mask);
            let mut length = |mask: u64| {
                [1, 2, 4, 8, 16, 32, 64]
                    .into_iter()
                    .find(|length| access(NEXT_PAGE - length, mask) == Access::Completes)
                    .unwrap_or(0)
            };
            let [whole, element] = [u64::MAX, 1].map(&mut length);
            let step = if encoding.requires_alignment() {
                whole.max(1)
            } else {
                1
            };
            let mut wrong = Vec::new();
            let mut expect = |address: u64, mask: u64, expected: Option<u64>| {
                let actual = access(address, mask);
                let expected = expected.map_or(Access::Completes, |address| Access::PageFault {
                    address,
                    error_code,
                });
                if actual != expected {
                    wrong.push(format!(
                        "{address:#x} mask {mask:#x}: {actual:x?} instead of {expected:x?}"
                    ));
                }
            };
            for before in (0..whole).step_by(step as usize) {
                expect(NEXT_PAGE - before, u64::MAX, Some(NEXT_PAGE));
                expect(PAGE - whole + before, u64::MAX, Some(PAGE - whole + before));
            }
            if matches!(encoding.elements(), Elements::Packed) && !encoding.accesses_every_element()
            {
                for first in 1..whole / element {
                    let before = first * element;
                    let below = (1 << first) - 1;
                    // The operand begins in front of the page.
                    expect(PAGE - before, !below, None);
                    let last = PAGE - element;
                    expect(PAGE - before, !below | 1 << (first - 1), Some(last));
                    // The operand ends behind it.
                    expect(NEXT_PAGE - before, below, None);
                    expect(NEXT_PAGE - before, below | 1 << first, Some(NEXT_PAGE));
                }
            }
            if whole == 0 || !wrong.is_empty() {
                wrong.truncate(3);
                deviating.push(format!("{encoding:x?}: {}", wrong.join(", ")));
            }
        }
    }
    check(&encodings, &deviating);
}
