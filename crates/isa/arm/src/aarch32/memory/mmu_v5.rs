//! VMSAv4 / VMSAv5 short-descriptor MMU walk (`ARM DDI 0100I` Chapter B3,
//! `ARM DDI 0198E` Chapter 3 for ARM926EJ-S).
//!
//! Models every architectural distinction between pre-ARMv6 VMSAv4/VMSAv5 and
//! VMSAv6/VMSAv7:
//! - Fast Context Switch Extension (`FCSE`, `CP15 c13, c0, 0`): relocates
//!   virtual addresses `< 32 MiB` (`VA[31:25] == 0`) to `MVA = (PID << 25) | VA`
//!   regardless of whether the MMU (`SCTLR.M`) is enabled (`ARM DDI 0100I` §B6.2.1).
//! - Single 16 KiB-aligned first-level translation table (`TTBR0` only; no `TTBR1`/`TTBCR`).
//! - First-level descriptors:
//!   - `0b00`: Section Translation Fault (`FS = 0b0101`).
//!   - `0b01`: Coarse Page Table (`256` entries, 1 KiB table at `L1[31:10]`).
//!   - `0b10`: 1 MiB Section (`PA = L1[31:20] | MVA[19:0]`; no supersections, no `AP2`, no `XN`).
//!   - `0b11`: Fine Page Table (`1024` entries, 4 KiB table at `L1[31:12]`).
//! - Second-level descriptors:
//!   - `0b00`: Page Translation Fault (`FS = 0b0111`).
//!   - `0b01`: 64 KiB Large Page with four 16 KiB subpages (`AP0..AP3` in `L2[11:4]`).
//!   - `0b10`: 4 KiB Small Page with four 1 KiB subpages (`AP0..AP3` in `L2[11:4]`).
//!   - `0b11`: 1 KiB Tiny Page (`PA = L2[31:10] | MVA[9:0]`, single `AP` in `L2[5:4]`)
//!     when walked from a Fine L1 table; faults (`FS = 0b0111`) under a Coarse L1 table.
//! - `(AP[1:0], SCTLR.S, SCTLR.R)` system/ROM access permission matrix (`ARM DDI 0100I` Table B3-3).
//! - Exact fault priority (`ARM DDI 0100I` Table B3-4): L2 Page Translation Fault (`0b0111`)
//!   precedes Page Domain Fault (`0b1011`), which precedes Page Permission Fault (`0b1111`).

use crate::aarch32::system::cp15::Cp15State;

/// Result of a successful VMSAv4/VMSAv5 translation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V5Translation {
    /// Modified Virtual Address after FCSE PID relocation.
    pub mva: u32,
    /// Translated 32-bit physical address.
    pub pa: u32,
    /// Whether the descriptor is that of a small or tiny page, which
    /// translates nothing outside the 4 KiB around the address. A disabled MMU
    /// has no descriptor, which counts as one for each page.
    pub is_small_page: bool,
    /// Whether the whole 4 KiB page around the address has the same
    /// translation and permissions.
    pub is_uniform_page: bool,
}

/// VMSAv4/VMSAv5 MMU fault status (`DFSR` layout: `(domain << 4) | fsr`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V5Fault {
    /// 4-bit fault status `FS[3:0]`.
    pub fsr: u32,
    /// 4-bit domain index `DFSR[7:4]`.
    pub domain: u32,
    /// Modified Virtual Address (`FAR` receives `mva` on Data Abort).
    pub mva: u32,
}

impl V5Fault {
    /// Pack into the architectural `CP15 c5` Fault Status Register value (`(domain << 4) | fsr`).
    #[inline]
    pub const fn to_dfsr(self) -> u32 {
        ((self.domain & 0xF) << 4) | (self.fsr & 0xF)
    }
}

pub const FS_ALIGNMENT: u32 = 0b0001;
pub const FS_TRANSLATION_SECTION: u32 = 0b0101;
pub const FS_TRANSLATION_PAGE: u32 = 0b0111;
pub const FS_DOMAIN_SECTION: u32 = 0b1001;
pub const FS_DOMAIN_PAGE: u32 = 0b1011;
pub const FS_PERMISSION_SECTION: u32 = 0b1101;
pub const FS_PERMISSION_PAGE: u32 = 0b1111;

/// Snapshot of VMSAv4/VMSAv5 CP15 MMU controls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct V5MmuConfig {
    /// `SCTLR.M` (bit 0): MMU enable.
    pub enabled: bool,
    /// `SCTLR.S` (bit 8): System protection bit (for `AP == 0b00`).
    pub sctlr_s: bool,
    /// `SCTLR.R` (bit 9): ROM protection bit (for `AP == 0b00`).
    pub sctlr_r: bool,
    /// `CP15 c2, c0, 0`: Translation Table Base Register (`[31:14]` base).
    pub ttbr0: u32,
    /// `CP15 c3, c0, 0`: Domain Access Control Register (`16` 2-bit domains).
    pub dacr: u32,
    /// `CP15 c13, c0, 0`: FCSE PID Register (`[31:25]` PID).
    pub fcseidr: u32,
}

impl V5MmuConfig {
    /// The settings in `cp15`.
    pub fn of(cp15: &Cp15State) -> Self {
        Self {
            enabled: cp15.sctlr.m(),
            sctlr_s: cp15.sctlr.s(),
            sctlr_r: cp15.sctlr.r(),
            ttbr0: cp15.ttbr0 as u32,
            dacr: cp15.dacr,
            fcseidr: cp15.fcseidr,
        }
    }
}

/// Memory access type for VMSAv4/VMSAv5 permission evaluation.
///
/// VMSAv4/VMSAv5 has no `XN` (execute-never) bit: instruction fetches use the
/// same read permission rules as data loads (`ARM DDI 0100I` §B3.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V5Access {
    Read,
    Write,
    Execute,
}

/// Apply Fast Context Switch Extension (`FCSE`) PID relocation (`ARM DDI 0100I` §B6.2.1).
#[inline]
pub const fn fcse_mva(va: u32, fcseidr: u32) -> u32 {
    if (va >> 25) == 0 {
        (fcseidr & 0xFE00_0000) | va
    } else {
        va
    }
}

/// Evaluate `ARM DDI 0100I` Table B3-3 access permissions `(AP[1:0], S, R)`.
#[inline]
pub const fn ap_permits_v5(
    ap: u32,
    sctlr_s: bool,
    sctlr_r: bool,
    privileged: bool,
    access: V5Access,
) -> bool {
    let write = matches!(access, V5Access::Write);
    match ap & 0b11 {
        0b00 => match (sctlr_s, sctlr_r) {
            (false, false) => false,
            (true, false) => privileged && !write, // Privileged RO, User No access
            (false, true) => !write,               // Privileged RO, User RO
            (true, true) => false,                 // Reserved / unpredictable -> deny
        },
        0b01 => privileged,           // Privileged RW, User No access
        0b10 => privileged || !write, // Privileged RW, User RO
        0b11 => true,                 // Privileged RW, User RW
        _ => false,
    }
}

/// Walk the VMSAv4/VMSAv5 translation tables using physical-memory reader `read32`.
pub fn translate_v5<F>(
    cfg: &V5MmuConfig,
    va: u32,
    privileged: bool,
    access: V5Access,
    mut read32: F,
) -> Result<V5Translation, V5Fault>
where
    F: FnMut(u32) -> Option<u32>,
{
    let mva = fcse_mva(va, cfg.fcseidr);
    if !cfg.enabled {
        return Ok(V5Translation {
            mva,
            pa: mva,
            is_small_page: true,
            is_uniform_page: true,
        });
    }

    let table_base = cfg.ttbr0 & 0xFFFF_C000;
    let l1_index = mva >> 20;
    let l1_addr = table_base | (l1_index << 2);
    let l1 = read32(l1_addr).ok_or(V5Fault {
        fsr: FS_TRANSLATION_SECTION,
        domain: 0,
        mva,
    })?;

    match l1 & 0b11 {
        0b00 => Err(V5Fault {
            fsr: FS_TRANSLATION_SECTION,
            domain: 0,
            mva,
        }),
        0b10 => {
            // 1 MiB Section descriptor (VMSAv4/v5 has no supersections).
            let domain = (l1 >> 5) & 0xF;
            match (cfg.dacr >> (domain * 2)) & 0b11 {
                0b00 | 0b10 => {
                    return Err(V5Fault {
                        fsr: FS_DOMAIN_SECTION,
                        domain,
                        mva,
                    });
                }
                0b11 => {} // Manager domain: bypass AP check.
                _ => {
                    // Client domain: check AP[11:10] with (S, R).
                    let ap = (l1 >> 10) & 0b11;
                    if !ap_permits_v5(ap, cfg.sctlr_s, cfg.sctlr_r, privileged, access) {
                        return Err(V5Fault {
                            fsr: FS_PERMISSION_SECTION,
                            domain,
                            mva,
                        });
                    }
                }
            }
            let pa = (l1 & 0xFFF0_0000) | (mva & 0x000F_FFFF);
            Ok(V5Translation {
                mva,
                pa,
                is_small_page: false,
                is_uniform_page: true,
            })
        }
        l1_type => {
            // 0b01 = Coarse Page Table (256 entries, 1 KiB);
            // 0b11 = Fine Page Table (1024 entries, 4 KiB).
            let fine = l1_type == 0b11;
            let domain = (l1 >> 5) & 0xF;
            let l2_addr = if fine {
                let l2_base = l1 & 0xFFFF_F000;
                let l2_index = (mva >> 10) & 0x3FF;
                l2_base | (l2_index << 2)
            } else {
                let l2_base = l1 & 0xFFFF_FC00;
                let l2_index = (mva >> 12) & 0xFF;
                l2_base | (l2_index << 2)
            };

            // Per ARM DDI 0100I Table B3-4, L2 Page Translation Fault (0b0111)
            // takes priority over Page Domain Fault (0b1011).
            let l2 = read32(l2_addr).ok_or(V5Fault {
                fsr: FS_TRANSLATION_PAGE,
                domain,
                mva,
            })?;

            let (pa, ap) = match l2 & 0b11 {
                0b00 => {
                    return Err(V5Fault {
                        fsr: FS_TRANSLATION_PAGE,
                        domain,
                        mva,
                    });
                }
                0b01 => {
                    // 64 KiB Large Page with 4 x 16 KiB subpages (AP0..AP3).
                    let subpage = (mva >> 14) & 0b11;
                    let ap = (l2 >> (4 + subpage * 2)) & 0b11;
                    ((l2 & 0xFFFF_0000) | (mva & 0xFFFF), ap)
                }
                0b10 => {
                    // 4 KiB Small Page with 4 x 1 KiB subpages (AP0..AP3).
                    let subpage = (mva >> 10) & 0b11;
                    let ap = (l2 >> (4 + subpage * 2)) & 0b11;
                    ((l2 & 0xFFFF_F000) | (mva & 0xFFF), ap)
                }
                _ => {
                    // 0b11: 1 KiB Tiny Page (valid ONLY under a Fine L1 table!).
                    if !fine {
                        return Err(V5Fault {
                            fsr: FS_TRANSLATION_PAGE,
                            domain,
                            mva,
                        });
                    }
                    let ap = (l2 >> 4) & 0b11;
                    ((l2 & 0xFFFF_FC00) | (mva & 0x3FF), ap)
                }
            };

            let dac = (cfg.dacr >> (domain * 2)) & 0b11;
            match dac {
                0b00 | 0b10 => {
                    return Err(V5Fault {
                        fsr: FS_DOMAIN_PAGE,
                        domain,
                        mva,
                    });
                }
                0b11 => {} // Manager domain: bypass AP check.
                _ => {
                    if !ap_permits_v5(ap, cfg.sctlr_s, cfg.sctlr_r, privileged, access) {
                        return Err(V5Fault {
                            fsr: FS_PERMISSION_PAGE,
                            domain,
                            mva,
                        });
                    }
                }
            }

            // The four access permissions of a small page.
            let permissions = (l2 >> 4) & 0xFF;
            let is_uniform_page = match l2 & 0b11 {
                0b01 => true,
                0b10 => permissions == (permissions & 0b11) * 0b0101_0101,
                _ => false,
            };
            Ok(V5Translation {
                mva,
                pa,
                is_small_page: l2 & 0b10 != 0,
                is_uniform_page,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn table(entries: &[(u32, u32)]) -> HashMap<u32, u32> {
        entries.iter().copied().collect()
    }

    #[test]
    fn fcse_relocates_below_32mb_even_when_mmu_disabled() {
        let cfg = V5MmuConfig {
            enabled: false,
            fcseidr: 5 << 25, // PID = 5 -> +160 MiB (0x0A00_0000)
            ..Default::default()
        };
        let low = translate_v5(&cfg, 0x0012_3456, false, V5Access::Read, |_| None).unwrap();
        assert_eq!(low.mva, 0x0A12_3456);
        assert_eq!(low.pa, 0x0A12_3456);

        let high = translate_v5(&cfg, 0x0200_0000, false, V5Access::Read, |_| None).unwrap();
        assert_eq!(high.mva, 0x0200_0000);
        assert_eq!(high.pa, 0x0200_0000);
    }

    #[test]
    fn section_and_s_r_protection_matrix_obey_table_b3_3() {
        // Section at MVA 0x0000_0000 -> PA 0x8000_0000, AP = 0b00, domain 3 = Client.
        let l1 = 0x8000_0000 | (3 << 5) | 0b10;
        let m = table(&[(0x1000_0000, l1)]);
        let mk_cfg = |s: bool, r: bool| V5MmuConfig {
            enabled: true,
            sctlr_s: s,
            sctlr_r: r,
            ttbr0: 0x1000_0000,
            dacr: 0b01 << (3 * 2),
            fcseidr: 0,
        };

        // (S=0, R=0): neither Privileged nor User can read.
        let err = translate_v5(&mk_cfg(false, false), 0x1234, true, V5Access::Read, |a| {
            m.get(&a).copied()
        })
        .unwrap_err();
        assert_eq!((err.fsr, err.domain), (FS_PERMISSION_SECTION, 3));
        assert_eq!(err.to_dfsr(), 0x3D);

        // (S=1, R=0): Privileged RO, User denied.
        assert_eq!(
            translate_v5(&mk_cfg(true, false), 0x1234, true, V5Access::Read, |a| {
                m.get(&a).copied()
            })
            .unwrap()
            .pa,
            0x8000_1234
        );
        assert!(
            translate_v5(&mk_cfg(true, false), 0x1234, true, V5Access::Write, |a| {
                m.get(&a).copied()
            })
            .is_err()
        );
        assert!(
            translate_v5(&mk_cfg(true, false), 0x1234, false, V5Access::Read, |a| {
                m.get(&a).copied()
            })
            .is_err()
        );

        // (S=0, R=1): both Privileged and User RO (including Execute!), writes denied.
        assert!(
            translate_v5(
                &mk_cfg(false, true),
                0x1234,
                false,
                V5Access::Execute,
                |a| m.get(&a).copied()
            )
            .is_ok()
        );
        assert!(
            translate_v5(&mk_cfg(false, true), 0x1234, true, V5Access::Write, |a| {
                m.get(&a).copied()
            })
            .is_err()
        );
    }

    #[test]
    fn coarse_subpages_fine_tiny_pages_and_fault_priority_work_exactly() {
        let cfg = V5MmuConfig {
            enabled: true,
            ttbr0: 0x1000_0000,
            // Domain 1 = Client (01), Domain 2 = No Access (00).
            dacr: 0b01 << 2,
            ..Default::default()
        };

        // 1. Coarse L1 at 0x0000_0000 (domain 1) -> L2 at 0x1000_8000:
        // Small page at VA 0x0000_1000 -> PA 0x4000_1000 with subpage AP0=01 (priv RW),
        // AP1=10 (user RO), AP2=11 (user RW), AP3=00 (no access).
        let coarse_l1 = 0x1000_8000 | (1 << 5) | 0b01;
        let subpage_ap = (0b01 << 4) | (0b10 << 6) | (0b11 << 8) | (0b00 << 10);
        let small_l2 = 0x4000_1000 | subpage_ap | 0b10;
        // Tiny descriptor (0b11) inside Coarse L1 at VA 0x0000_2000 MUST fault as Page Translation!
        let bad_tiny_in_coarse = 0x4000_2000 | (0b11 << 4) | 0b11;

        // 2. Fine L1 at 0x0010_0000 (domain 1) -> 4 KiB L2 at 0x1000_9000:
        // Tiny 1 KiB page at VA 0x0010_0C00 (l2_index = 3) -> PA 0x5000_7C00, AP=11.
        let fine_l1 = 0x1000_9000 | (1 << 5) | 0b11;
        let tiny_l2 = 0x5000_7C00 | (0b11 << 4) | 0b11;

        // 3. Coarse L1 in No-Access Domain 2 at 0x0020_0000:
        // L2[0] = 0 (unmapped -> Page Translation Fault 0b0111 beats Domain Fault 0b1011!);
        // L2[1] = valid small page (-> Page Domain Fault 0b1011, domain 2!).
        let dom2_l1 = 0x1000_A000 | (2 << 5) | 0b01;
        let dom2_valid_l2 = 0x6000_1000 | (0b11 << 4) | 0b10;

        let m = table(&[
            (0x1000_0000, coarse_l1),
            (0x1000_0004, fine_l1),
            (0x1000_0008, dom2_l1),
            (0x1000_8004, small_l2),
            (0x1000_8008, bad_tiny_in_coarse),
            (0x1000_900C, tiny_l2),
            (0x1000_A000, 0),
            (0x1000_A004, dom2_valid_l2),
        ]);

        // Subpage 0 (+0x000): user denied, priv RW.
        assert!(
            translate_v5(&cfg, 0x0000_1100, false, V5Access::Read, |a| {
                m.get(&a).copied()
            })
            .is_err()
        );
        // Subpage 1 (+0x400): user RO, user write denied.
        assert_eq!(
            translate_v5(&cfg, 0x0000_1500, false, V5Access::Read, |a| {
                m.get(&a).copied()
            })
            .unwrap()
            .pa,
            0x4000_1500
        );
        assert!(
            translate_v5(&cfg, 0x0000_1500, false, V5Access::Write, |a| {
                m.get(&a).copied()
            })
            .is_err()
        );
        // Subpage 2 (+0x800): user RW allowed.
        assert_eq!(
            translate_v5(&cfg, 0x0000_1900, false, V5Access::Write, |a| {
                m.get(&a).copied()
            })
            .unwrap()
            .pa,
            0x4000_1900
        );
        // Subpage 3 (+0xC00): even priv denied (AP=00, S=0, R=0).
        assert!(
            translate_v5(&cfg, 0x0000_1D00, true, V5Access::Read, |a| {
                m.get(&a).copied()
            })
            .is_err()
        );

        // Tiny descriptor under Coarse L1 -> FS_TRANSLATION_PAGE.
        let coarse_tiny_err = translate_v5(&cfg, 0x0000_2000, true, V5Access::Read, |a| {
            m.get(&a).copied()
        })
        .unwrap_err();
        assert_eq!(coarse_tiny_err.fsr, FS_TRANSLATION_PAGE);

        // Tiny 1 KiB descriptor under Fine L1 -> succeeds!
        let tiny_ok = translate_v5(&cfg, 0x0010_0DF8, false, V5Access::Write, |a| {
            m.get(&a).copied()
        })
        .unwrap();
        assert_eq!(tiny_ok.pa, 0x5000_7DF8);

        // Fault priority: unmapped L2 in domain 2 -> FS_TRANSLATION_PAGE, valid L2 -> FS_DOMAIN_PAGE.
        let unmapped_dom2 = translate_v5(&cfg, 0x0020_0000, true, V5Access::Read, |a| {
            m.get(&a).copied()
        })
        .unwrap_err();
        assert_eq!(
            (unmapped_dom2.fsr, unmapped_dom2.domain),
            (FS_TRANSLATION_PAGE, 2)
        );

        let valid_dom2 = translate_v5(&cfg, 0x0020_1000, true, V5Access::Read, |a| {
            m.get(&a).copied()
        })
        .unwrap_err();
        assert_eq!((valid_dom2.fsr, valid_dom2.domain), (FS_DOMAIN_PAGE, 2));
    }

    #[test]
    fn a_translation_tells_what_its_descriptor_covers() {
        let cfg = V5MmuConfig {
            enabled: true,
            ttbr0: 0x1000_0000,
            dacr: 0b01,
            ..Default::default()
        };
        let user_access = |subpages: u32| subpages * 0b11 << 4;
        let entries = table(&[
            (0x1000_0000, 0x1000_8000 | 0b01), // a coarse table
            (0x1000_0004, 0x1000_9000 | 0b11), // a fine table
            (0x1000_0008, 0x5000_0000 | 0b11 << 10 | 0b10),
            (0x1000_8000, 0x4000_0000 | user_access(0x55) | 0b10),
            (0x1000_8004, 0x4000_1000 | user_access(0x15) | 0b10),
            (0x1000_8008, 0x4001_0000 | user_access(0x55) | 0b01),
            (0x1000_9000, 0x4002_0000 | user_access(1) | 0b11),
        ]);
        let cases = [
            ("a small page", 0x0000_0000, true, true),
            ("subpages that differ", 0x0000_1000, true, false),
            ("a large page", 0x0000_2000, false, true),
            ("a tiny page", 0x0010_0000, true, false),
            ("a section", 0x0020_0000, false, true),
        ];
        for (what, address, is_small_page, is_uniform_page) in cases {
            let translation = translate_v5(&cfg, address, false, V5Access::Read, |pa| {
                entries.get(&pa).copied()
            })
            .unwrap();
            assert_eq!(translation.is_small_page, is_small_page, "{what}");
            assert_eq!(translation.is_uniform_page, is_uniform_page, "{what}");
        }
        let disabled = V5MmuConfig::default();
        let translation = translate_v5(&disabled, 0x5000, false, V5Access::Read, |_| None).unwrap();
        assert!(translation.is_small_page && translation.is_uniform_page);
    }
}
