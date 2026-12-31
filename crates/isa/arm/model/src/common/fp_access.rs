//! Represented AArch64 FP permission controls shared with mixed-width PEs.
//! Data: pinned Arm XML 2025-12 CheckFPEnabled/Trap and AdvSIMDFPAccessTrap.
//! System: Arm 102530_0002_05_en FPCR/FPSR accessibility (normal execution).

use crate::aarch64::control::hcr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FpAccessClass {
    Data,
    System,
    Sve,
    Sme,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FpAccessTrap {
    pub target_el: u8,
    pub ec: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct FpAccessControls {
    pub current_el: u8,
    pub el2_enabled: bool,
    pub have_el3: bool,
    pub vhe: bool,
    pub hcr: u64,
    pub cpacr: u64,
    pub cptr_el2: u64,
    pub cptr_el3: u64,
    /// PSTATE.SM. SVE instructions need the access to SME while it is set
    /// (`CheckSVEEnabled`, Arm XML 2025-12).
    pub streaming: bool,
}

impl FpAccessControls {
    fn host_el2(self) -> bool {
        self.el2_enabled && self.vhe && self.hcr & hcr::E2H != 0
    }

    /// AArch32 ID accesses can take an EL2 trap before checking EL3.TFP.
    pub fn higher_el2_fault(self) -> Option<FpAccessTrap> {
        if self.current_el <= 2 && self.el2_enabled {
            let disabled = if self.host_el2() {
                let tge = self.hcr & hcr::TGE != 0;
                match (self.cptr_el2 >> 20) & 3 {
                    0 | 2 => true,
                    1 => self.current_el == 0 && tge,
                    _ => false,
                }
            } else {
                self.cptr_el2 & (1 << 10) != 0
            };
            if disabled {
                return Some(FpAccessTrap {
                    target_el: 2,
                    ec: 7,
                });
            }
        }
        None
    }

    fn higher_fault(self) -> Option<FpAccessTrap> {
        if let Some(fault) = self.higher_el2_fault() {
            return Some(fault);
        }
        if self.have_el3 && self.cptr_el3 & (1 << 10) != 0 {
            return Some(FpAccessTrap {
                target_el: 3,
                ec: 7,
            });
        }
        None
    }

    /// Check scalable-vector and FP controls in their architectural order at
    /// each EL.
    fn scalable_fault(self, class: FpAccessClass) -> Option<FpAccessTrap> {
        let sme = class == FpAccessClass::Sme || self.streaming;
        let shift = if sme { 24 } else { 16 };
        let trap_bit = if sme { 12 } else { 8 };
        let ec = if sme { 0x1d } else { 0x19 };
        let tge = self.el2_enabled && self.hcr & hcr::TGE != 0;
        let host = self.host_el2() && (self.current_el == 2 || (self.current_el == 0 && tge));
        let disabled = |field: u64, el0: bool| field & 1 == 0 || (el0 && field != 3);
        if self.current_el <= 1 && !host {
            if disabled((self.cpacr >> shift) & 3, self.current_el == 0) {
                let routed = tge && (!sme || self.current_el == 0);
                return Some(FpAccessTrap {
                    target_el: if routed { 2 } else { 1 },
                    ec,
                });
            }
            if disabled((self.cpacr >> 20) & 3, self.current_el == 0) {
                return Some(FpAccessTrap {
                    target_el: if tge { 2 } else { 1 },
                    ec: if tge { 0 } else { 7 },
                });
            }
        }
        if self.current_el <= 2 && self.el2_enabled {
            let (scalable_disabled, fp_disabled) = if self.host_el2() {
                let el0_host = self.current_el == 0 && tge;
                (
                    disabled((self.cptr_el2 >> shift) & 3, el0_host),
                    disabled((self.cptr_el2 >> 20) & 3, el0_host),
                )
            } else {
                (
                    self.cptr_el2 & (1 << trap_bit) != 0,
                    self.cptr_el2 & (1 << 10) != 0,
                )
            };
            if scalable_disabled {
                return Some(FpAccessTrap { target_el: 2, ec });
            }
            if fp_disabled {
                return Some(FpAccessTrap {
                    target_el: 2,
                    ec: 7,
                });
            }
        }
        if self.have_el3 {
            if self.cptr_el3 & (1 << trap_bit) == 0 {
                return Some(FpAccessTrap { target_el: 3, ec });
            }
            if self.cptr_el3 & (1 << 10) != 0 {
                return Some(FpAccessTrap {
                    target_el: 3,
                    ec: 7,
                });
            }
        }
        None
    }

    pub fn fault(self, class: FpAccessClass) -> Option<FpAccessTrap> {
        let fpen = (self.cpacr >> 20) & 3;
        let tge = self.el2_enabled && self.hcr & hcr::TGE != 0;
        let in_host = self.host_el2() && (self.current_el == 2 || (self.current_el == 0 && tge));
        let disabled = match class {
            FpAccessClass::Sve | FpAccessClass::Sme => return self.scalable_fault(class),
            FpAccessClass::Data => {
                self.current_el <= 1
                    && !in_host
                    && (fpen & 1 == 0 || (self.current_el == 0 && fpen != 3))
            }
            FpAccessClass::System => match self.current_el {
                0 => !in_host && fpen != 3,
                1 => fpen & 1 == 0,
                _ => false,
            },
        };
        if disabled {
            let routed = tge && (class == FpAccessClass::Data || self.current_el == 0);
            return Some(FpAccessTrap {
                target_el: if routed { 2 } else { 1 },
                ec: if routed { 0 } else { 7 },
            });
        }
        self.higher_fault()
    }
}

/// Guest accesses, retained before IR optimization, independent of the host
/// trampoline's register-liveness decision. These fields are derived caches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FpAccessRequirements {
    pub data: bool,
    pub system: bool,
    pub sve: bool,
    pub sme: bool,
}

impl FpAccessRequirements {
    pub fn observe(&mut self, instruction: u32) {
        if is_fp_system_instruction(instruction) {
            self.system = true;
            return;
        }
        if is_streaming_instruction(instruction) || is_streaming_length_instruction(instruction) {
            self.sme = true;
            return;
        }
        let major = (instruction >> 25) & 15;
        if major == 2 {
            self.sve = true;
            return;
        }
        self.data |= matches!(major, 2 | 7 | 15)
            || (matches!(major, 4 | 6 | 12 | 14) && instruction & (1 << 26) != 0);
    }

    pub fn permitted(self, controls: FpAccessControls) -> bool {
        (!self.data || controls.fault(FpAccessClass::Data).is_none())
            && (!self.system || controls.fault(FpAccessClass::System).is_none())
            && (!self.sve || controls.fault(FpAccessClass::Sve).is_none())
            && (!self.sme || controls.fault(FpAccessClass::Sme).is_none())
    }
}

/// `SMSTART` and `SMSTOP`, `MSR` and `MRS` of SVCR, `ZERO` of ZA tiles and the
/// sums of 8-bit outer products.
pub fn is_streaming_instruction(instruction: u32) -> bool {
    instruction & 0xffff_f8ff == 0xd503_407f && instruction & 0x600 != 0
        || instruction & 0xffdf_ffe0 == 0xd51b_4240
        || instruction & 0xffff_ff00 == 0xc008_0000
        || instruction & 0xfec0_000c == 0xa080_0000
}

/// `ADDSVL`, `ADDSPL` and `RDSVL`, which need access to SME but not to SVE.
pub fn is_streaming_length_instruction(instruction: u32) -> bool {
    instruction & 0xffa0_f800 == 0x0420_5800 || instruction & 0xffff_f800 == 0x04bf_5800
}

/// MRS/MSR FPCR/FPSR, including Rt=31. L, op2[0] and Rt vary.
pub fn is_fp_system_instruction(instruction: u32) -> bool {
    instruction & 0xffdf_ffc0 == 0xd51b_4400
}
