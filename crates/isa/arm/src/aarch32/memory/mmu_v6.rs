//! ARMv6/ARMv7 short-descriptor MMU walk (VMSAv6).
//!
//! Translates 32-bit virtual addresses through the two-level short-descriptor
//! page tables used by 32-bit ARM Linux: first-level sections/supersections
//! and coarse second-level small/large pages, with domain (DACR) and AP
//! permission checks. Subpages (the pre-v6 AP0..AP3 split) are not modelled —
//! ARMv6K kernels with CONFIG_CPU_V6K use the v6 format (XN bit, AP[2:0]).
//!
//! The walk reads physical memory through a caller-supplied closure so it can
//! be used from any memory bridge.

use crate::aarch32::system::cp15::Cp15State;

/// Result of a successful translation.
#[derive(Clone, Copy, Debug)]
pub struct V6Translation {
    pub pa: u32,
    /// Whether the descriptor is that of a small page. It translates the page
    /// of the address and no other. A disabled MMU has no descriptor, which
    /// counts as one for each page.
    pub is_small_page: bool,
    /// The domain of a global mapping, whose descriptor has a clear nG bit. A
    /// TLB can use it in all address spaces.
    pub global_domain: Option<u8>,
}

/// Fault status (DFSR/IFSR FS encoding, short-descriptor format) + level.
#[derive(Clone, Copy, Debug)]
pub struct V6Fault {
    /// FS[3:0] fault status code (FS[4]=0 for these).
    pub fsr: u32,
    /// Domain number for domain faults (reported in DFSR[7:4]).
    pub domain: u32,
}

impl V6Fault {
    /// An address that is not a multiple of what the instruction requires.
    pub const ALIGNMENT: Self = Self {
        fsr: FS_ALIGNMENT,
        domain: 0,
    };

    /// Nothing answers at the physical address, or not to this access.
    pub const EXTERNAL_ABORT: Self = Self {
        fsr: FS_EXTERNAL_ABORT,
        domain: 0,
    };
}

pub const FS_ALIGNMENT: u32 = 0b0001;
pub const FS_EXTERNAL_ABORT: u32 = 0b1000;
pub const FS_TRANSLATION_SECTION: u32 = 0b0101;
pub const FS_TRANSLATION_PAGE: u32 = 0b0111;
pub const FS_DOMAIN_SECTION: u32 = 0b1001;
pub const FS_DOMAIN_PAGE: u32 = 0b1011;
pub const FS_PERMISSION_SECTION: u32 = 0b1101;
pub const FS_PERMISSION_PAGE: u32 = 0b1111;

/// MMU configuration snapshot taken from CP15.
#[derive(Clone, Copy, Debug, Default)]
pub struct V6MmuConfig {
    pub enabled: bool,
    pub ttbr0: u32,
    pub ttbr1: u32,
    /// TTBCR.N: number of high bits steering to TTBR1 (0 = always TTBR0).
    pub ttbcr_n: u32,
    pub dacr: u32,
    /// SCTLR.AFE (access flag enable) — ARMv6K Linux leaves this 0.
    pub afe: bool,
}

impl V6MmuConfig {
    /// The settings in `cp15`, without the access flag.
    pub fn of(cp15: &Cp15State) -> Self {
        Self {
            enabled: cp15.sctlr.m(),
            ttbr0: cp15.ttbr0 as u32,
            ttbr1: cp15.ttbr1 as u32,
            ttbcr_n: cp15.ttbcr & 0x7,
            dacr: cp15.dacr,
            afe: false,
        }
    }

    /// Whether the table at TTBR1 translates `va`, and not the one at TTBR0.
    #[inline]
    pub fn uses_ttbr1(&self, va: u32) -> bool {
        self.enabled && self.ttbcr_n != 0 && (va >> (32 - self.ttbcr_n)) != 0
    }
}

/// Access type for permission checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V6Access {
    Read,
    Write,
    Execute,
}

#[inline]
fn ap_permits(ap2: u32, ap10: u32, privileged: bool, access: V6Access) -> bool {
    // v6 AP[2:0] model (SCTLR.AFE=0). AP2 = read-only flag.
    let write = access == V6Access::Write;
    match (ap2, ap10) {
        (0, 0b00) => false,                // no access
        (0, 0b01) => privileged,           // privileged RW
        (0, 0b10) => privileged || !write, // priv RW, user RO
        (0, 0b11) => true,                 // full RW
        (1, 0b00) => false,                // reserved
        (1, 0b01) => privileged && !write, // privileged RO
        (1, 0b10) | (1, 0b11) => !write,   // read-only
        _ => false,
    }
}

/// Walk the short-descriptor tables. `read32` reads a 32-bit word of
/// PHYSICAL memory (table walk access).
pub fn translate_v6<F>(
    cfg: &V6MmuConfig,
    va: u32,
    privileged: bool,
    access: V6Access,
    mut read32: F,
) -> Result<V6Translation, V6Fault>
where
    F: FnMut(u32) -> Option<u32>,
{
    if !cfg.enabled {
        return Ok(V6Translation {
            pa: va,
            is_small_page: true,
            global_domain: None,
        });
    }

    // TTBR select: with TTBCR.N > 0, VAs with any of the top N bits set use
    // TTBR1, others (and N==0) use TTBR0. The TTBR0 table shrinks to
    // 16KB >> N.
    let (ttbr, n) = if cfg.uses_ttbr1(va) {
        (cfg.ttbr1, 0)
    } else {
        (cfg.ttbr0, cfg.ttbcr_n)
    };

    let table_base = ttbr & !(0x3FFFu32 >> n);
    let l1_index = (va << n) >> (n + 20);
    let l1_addr = table_base | (l1_index << 2);
    let l1 = read32(l1_addr).ok_or(V6Fault {
        fsr: FS_TRANSLATION_SECTION,
        domain: 0,
    })?;

    match l1 & 0x3 {
        0b00 => Err(V6Fault {
            fsr: FS_TRANSLATION_SECTION,
            domain: 0,
        }),
        0b10 => {
            // Section (1MB) or supersection (16MB).
            let domain = (l1 >> 5) & 0xF;
            match (cfg.dacr >> (domain * 2)) & 0x3 {
                0b00 | 0b10 => {
                    return Err(V6Fault {
                        fsr: FS_DOMAIN_SECTION,
                        domain,
                    });
                }
                0b11 => {} // manager: no permission check
                _ => {
                    // client: check AP
                    let ap2 = (l1 >> 15) & 1;
                    let ap10 = (l1 >> 10) & 0x3;
                    let xn = (l1 >> 4) & 1 == 1;
                    if (access == V6Access::Execute && xn)
                        || !ap_permits(ap2, ap10, privileged, access)
                    {
                        return Err(V6Fault {
                            fsr: FS_PERMISSION_SECTION,
                            domain,
                        });
                    }
                }
            }
            let pa = if (l1 >> 18) & 1 == 1 {
                // Supersection: 16MB, base in bits [31:24].
                (l1 & 0xFF00_0000) | (va & 0x00FF_FFFF)
            } else {
                (l1 & 0xFFF0_0000) | (va & 0x000F_FFFF)
            };
            let is_global = l1 >> 17 & 1 == 0;
            Ok(V6Translation {
                pa,
                is_small_page: false,
                global_domain: is_global.then_some(domain as u8),
            })
        }
        _ => {
            // Coarse page table descriptor (01); 11 is reserved and treated
            // as a translation fault by real cores without PXN.
            if l1 & 0x3 == 0b11 {
                return Err(V6Fault {
                    fsr: FS_TRANSLATION_SECTION,
                    domain: 0,
                });
            }
            let domain = (l1 >> 5) & 0xF;
            let dac = (cfg.dacr >> (domain * 2)) & 0x3;
            if dac == 0b00 || dac == 0b10 {
                return Err(V6Fault {
                    fsr: FS_DOMAIN_PAGE,
                    domain,
                });
            }
            let l2_base = l1 & 0xFFFF_FC00;
            let l2_index = (va >> 12) & 0xFF;
            let l2_addr = l2_base | (l2_index << 2);
            let l2 = read32(l2_addr).ok_or(V6Fault {
                fsr: FS_TRANSLATION_PAGE,
                domain,
            })?;
            let (pa, xn, ap2, ap10) = match l2 & 0x3 {
                0b00 => {
                    return Err(V6Fault {
                        fsr: FS_TRANSLATION_PAGE,
                        domain,
                    });
                }
                0b01 => {
                    // Large page (64KB). XN in bit 15.
                    (
                        (l2 & 0xFFFF_0000) | (va & 0xFFFF),
                        (l2 >> 15) & 1 == 1,
                        (l2 >> 9) & 1,
                        (l2 >> 4) & 0x3,
                    )
                }
                _ => {
                    // Small page (4KB). XN in bit 0 (descriptor type 1x).
                    (
                        (l2 & 0xFFFF_F000) | (va & 0xFFF),
                        l2 & 1 == 1,
                        (l2 >> 9) & 1,
                        (l2 >> 4) & 0x3,
                    )
                }
            };
            if dac != 0b11 {
                if (access == V6Access::Execute && xn) || !ap_permits(ap2, ap10, privileged, access)
                {
                    return Err(V6Fault {
                        fsr: FS_PERMISSION_PAGE,
                        domain,
                    });
                }
            }
            let is_global = l2 >> 11 & 1 == 0;
            Ok(V6Translation {
                pa,
                is_small_page: l2 & 0b10 != 0,
                global_domain: is_global.then_some(domain as u8),
            })
        }
    }
}

/// The part of an access in the second of two pages whose physical addresses
/// do not follow each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SecondPart {
    /// The bytes of the access in the first page.
    pub offset: usize,
    pub pa: u32,
}

/// Translates the end of an access of `len` bytes, at most a page, whose first
/// byte is at `va` and has the physical address `pa`.
///
/// An unaligned access is made of single bytes, each with a translation of its
/// own (`Mem_with_type` in `docs/architecture/arm/asl/arm_defs.asl`). The end
/// of an access that crosses into another page can thus be elsewhere in
/// physical memory, or fault with its own address. Returns `None` if the
/// access is in one page or consecutive in physical memory.
pub fn second_part<E>(
    va: u32,
    pa: u32,
    len: usize,
    translate: impl FnOnce(u32) -> Result<u32, E>,
) -> Result<Option<SecondPart>, E> {
    let offset = 0x1000 - (va & 0xfff);
    if len <= offset as usize {
        return Ok(None);
    }
    let second = translate(va.wrapping_add(offset))?;
    Ok((second != pa.wrapping_add(offset)).then_some(SecondPart {
        offset: offset as usize,
        pa: second,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn mem(entries: &[(u32, u32)]) -> HashMap<u32, u32> {
        entries.iter().copied().collect()
    }

    #[test]
    fn disabled_is_identity() {
        let cfg = V6MmuConfig::default();
        let t = translate_v6(&cfg, 0x1234_5678, true, V6Access::Read, |_| None).unwrap();
        assert_eq!(t.pa, 0x1234_5678);
    }

    #[test]
    fn section_translation() {
        let cfg = V6MmuConfig {
            enabled: true,
            ttbr0: 0x5000_4000,
            dacr: 0x1, // domain 0 client
            ..Default::default()
        };
        // VA 0xC0000000 -> L1 index 0xC00 -> section to PA 0x50000000,
        // AP=01 (priv RW), domain 0.
        let l1e = 0x5000_0000u32 | (0b01 << 10) | 0b10;
        let m = mem(&[(0x5000_4000 + 0xC00 * 4, l1e)]);
        let t = translate_v6(&cfg, 0xC002_3456, true, V6Access::Read, |a| {
            m.get(&a).copied()
        })
        .unwrap();
        assert_eq!(t.pa, 0x5002_3456);
        assert!(!t.is_small_page);
        assert_eq!(t.global_domain, Some(0));
        // User access must fault (AP=01).
        let e = translate_v6(&cfg, 0xC002_3456, false, V6Access::Read, |a| {
            m.get(&a).copied()
        })
        .unwrap_err();
        assert_eq!(e.fsr, FS_PERMISSION_SECTION);
    }

    #[test]
    fn global_mappings_have_a_clear_ng_bit() {
        const TABLE: u32 = 0x5000_8000;
        let cfg = V6MmuConfig {
            enabled: true,
            ttbr0: 0x5000_4000,
            dacr: 0xffff_ffff,
            ..Default::default()
        };
        // A section, a supersection, a small page and a large page, the domain
        // of the first-level descriptor, and the nG bit of the last one.
        let section = |domain: u32| 0x5000_0000 | domain << 5 | 0b10;
        let coarse = |domain: u32| TABLE | domain << 5 | 0b01;
        let cases = [
            (section(3), 0, 3, 17),
            (section(0) | 1 << 18, 0, 0, 17),
            (coarse(5), 0x5010_0002, 5, 11),
            (coarse(15), 0x5020_0001, 15, 11),
        ];
        for (l1, l2, domain, ng) in cases {
            for is_global in [false, true] {
                let ng = u32::from(!is_global) << ng;
                let is_section = l2 == 0;
                let l1 = if is_section { l1 | ng } else { l1 };
                let m = mem(&[(0x5000_4000, l1), (TABLE, l2 | ng)]);
                let t = translate_v6(&cfg, 0x0000_0234, true, V6Access::Read, |a| {
                    m.get(&a).copied()
                })
                .unwrap();
                assert_eq!(
                    t.global_domain,
                    is_global.then_some(domain),
                    "{l1:#x} {l2:#x}"
                );
            }
        }
    }

    #[test]
    fn small_page_translation() {
        let cfg = V6MmuConfig {
            enabled: true,
            ttbr0: 0x5000_4000,
            dacr: 0x1,
            ..Default::default()
        };
        // VA 0x00010000: L1 index 0 -> coarse table at 0x50008000;
        // L2 index 0x10 -> small page at 0x50100000, AP=11 (full).
        let l1e = 0x5000_8000u32 | 0b01;
        let l2e = 0x5010_0000u32 | (0b11 << 4) | 0b10;
        // L2 index 0x30 -> large page at 0x50200000.
        let large = 0x5020_0000u32 | (0b11 << 4) | 0b01;
        let m = mem(&[
            (0x5000_4000, l1e),
            (0x5000_8000 + 0x10 * 4, l2e),
            (0x5000_8000 + 0x30 * 4, large),
        ]);
        let t = translate_v6(&cfg, 0x0001_0234, false, V6Access::Write, |a| {
            m.get(&a).copied()
        })
        .unwrap();
        assert_eq!(t.pa, 0x5010_0234);
        assert!(t.is_small_page);
        let t = translate_v6(&cfg, 0x0003_0234, false, V6Access::Write, |a| {
            m.get(&a).copied()
        })
        .unwrap();
        assert_eq!(t.pa, 0x5020_0234);
        assert!(!t.is_small_page);
        // Unmapped L2 entry -> page translation fault.
        let e = translate_v6(&cfg, 0x0002_0000, false, V6Access::Read, |a| {
            m.get(&a).copied()
        })
        .unwrap_err();
        assert_eq!(e.fsr, FS_TRANSLATION_PAGE);
    }
}
