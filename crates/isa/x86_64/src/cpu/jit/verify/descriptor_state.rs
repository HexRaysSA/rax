//! Descriptor registers restored and compared by native-region verification.

use crate::cpu::X86_64Vcpu;
use rax_state::snapshot::Segment;

/// The implicit descriptor-register state that JIT verification must restore
/// before direct replay and compare before adopting the native result. CS, SS,
/// DS, ES, FS, GS, LDTR, and TR can change inside helper/interpreter callouts
/// even when the surrounding native region only exposes their visible
/// selectors.
#[derive(Clone)]
pub(super) struct DescriptorStateSnapshot {
    gdtr_base: u64,
    gdtr_limit: u16,
    idtr_base: u64,
    idtr_limit: u16,
    cs: Segment,
    ss: Segment,
    es: Segment,
    ds: Segment,
    fs: Segment,
    gs: Segment,
    ldtr: Segment,
    tr: Segment,
}

type SegmentFingerprint = (
    u64,
    u32,
    u16,
    u8,
    bool,
    u8,
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
);

fn segment_fingerprint(segment: &Segment) -> SegmentFingerprint {
    (
        segment.base,
        segment.limit,
        segment.selector,
        segment.type_,
        segment.present,
        segment.dpl,
        segment.db,
        segment.s,
        segment.l,
        segment.g,
        segment.avl,
        segment.unusable,
    )
}

impl DescriptorStateSnapshot {
    pub(super) fn restore(&self, vcpu: &mut X86_64Vcpu) {
        vcpu.sregs.gdt.base = self.gdtr_base;
        vcpu.sregs.gdt.limit = self.gdtr_limit;
        vcpu.sregs.idt.base = self.idtr_base;
        vcpu.sregs.idt.limit = self.idtr_limit;
        vcpu.sregs.cs = self.cs.clone();
        vcpu.sregs.ss = self.ss.clone();
        vcpu.sregs.es = self.es.clone();
        vcpu.sregs.ds = self.ds.clone();
        vcpu.sregs.fs = self.fs.clone();
        vcpu.sregs.gs = self.gs.clone();
        vcpu.sregs.ldt = self.ldtr.clone();
        vcpu.sregs.tr = self.tr.clone();
    }

    pub(super) fn append_verify_diffs(&self, vcpu: &X86_64Vcpu, diffs: &mut Vec<String>) {
        for (name, interp, native) in [
            ("gdtr_base", vcpu.sregs.gdt.base, self.gdtr_base),
            (
                "gdtr_limit",
                u64::from(vcpu.sregs.gdt.limit),
                u64::from(self.gdtr_limit),
            ),
            ("idtr_base", vcpu.sregs.idt.base, self.idtr_base),
            (
                "idtr_limit",
                u64::from(vcpu.sregs.idt.limit),
                u64::from(self.idtr_limit),
            ),
        ] {
            if interp != native {
                diffs.push(format!("{name}: interp={interp:#x} jit={native:#x}"));
            }
        }
        for (name, interp, native) in [
            ("cs", &vcpu.sregs.cs, &self.cs),
            ("ss", &vcpu.sregs.ss, &self.ss),
            ("es", &vcpu.sregs.es, &self.es),
            ("ds", &vcpu.sregs.ds, &self.ds),
            ("fs", &vcpu.sregs.fs, &self.fs),
            ("gs", &vcpu.sregs.gs, &self.gs),
            ("ldtr", &vcpu.sregs.ldt, &self.ldtr),
            ("tr", &vcpu.sregs.tr, &self.tr),
        ] {
            let interp = segment_fingerprint(interp);
            let native = segment_fingerprint(native);
            if interp != native {
                diffs.push(format!("{name}: interp={interp:?} jit={native:?}"));
            }
        }
    }
}

impl X86_64Vcpu {
    pub(super) fn descriptor_state_snapshot(&self) -> DescriptorStateSnapshot {
        DescriptorStateSnapshot {
            gdtr_base: self.sregs.gdt.base,
            gdtr_limit: self.sregs.gdt.limit,
            idtr_base: self.sregs.idt.base,
            idtr_limit: self.sregs.idt.limit,
            cs: self.sregs.cs.clone(),
            ss: self.sregs.ss.clone(),
            es: self.sregs.es.clone(),
            ds: self.sregs.ds.clone(),
            fs: self.sregs.fs.clone(),
            gs: self.sregs.gs.clone(),
            ldtr: self.sregs.ldt.clone(),
            tr: self.sregs.tr.clone(),
        }
    }
}
