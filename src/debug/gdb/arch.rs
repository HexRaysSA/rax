//! Multi-architecture GDB target XML descriptions and register bank codecs.
//!
//! x86-64 retains the existing [`super::x86_registers`] codec and `target.xml`
//! (including the x87 register bank) so all existing x86 GDB wire contracts stay
//! byte-for-byte identical. AArch64, RISC-V 64, AArch32/Thumb, Cortex-M, and
//! Hexagon generate concise RSP target descriptions and pack/unpack directly
//! against [`CpuState`].

use std::fmt::Write as _;

use super::protocol::encode_hex;
use crate::config::ArchKind;
use crate::error::Result;
use crate::vm::vcpu::{CpuState, VCpu};

const X86_64_TARGET_XML: &str = include_str!("target.xml");

/// Generate a GDB RSP `target.xml` document for `arch`.
pub fn target_xml(arch: ArchKind) -> String {
    match arch {
        ArchKind::X86_64 => X86_64_TARGET_XML.to_string(),
        ArchKind::Aarch64 => build_aarch64_xml(),
        ArchKind::Riscv64 => build_riscv64_xml(),
        ArchKind::Armv7a
        | ArchKind::Armv8a32
        | ArchKind::CortexR
        | ArchKind::Armv5tej
        | ArchKind::CortexM => build_arm32_xml(),
        ArchKind::Hexagon => build_hexagon_xml(),
    }
}

fn build_aarch64_xml() -> String {
    let mut xml = String::from(
        "<?xml version=\"1.0\"?>\n<target version=\"1.0\">\n  <architecture>aarch64</architecture>\n  <feature name=\"org.gnu.gdb.aarch64.core\">\n",
    );
    for i in 0..31 {
        let _ = writeln!(xml, "    <reg name=\"x{i}\" bitsize=\"64\"/>");
    }
    xml.push_str("    <reg name=\"sp\" bitsize=\"64\" type=\"data_ptr\"/>\n");
    xml.push_str("    <reg name=\"pc\" bitsize=\"64\" type=\"code_ptr\"/>\n");
    xml.push_str("    <reg name=\"cpsr\" bitsize=\"32\"/>\n");
    xml.push_str("  </feature>\n</target>\n");
    xml
}

fn build_riscv64_xml() -> String {
    const ABI_NAMES: [&str; 32] = [
        "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "fp", "s1", "a0", "a1", "a2", "a3", "a4",
        "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4",
        "t5", "t6",
    ];
    let mut xml = String::from(
        "<?xml version=\"1.0\"?>\n<target version=\"1.0\">\n  <architecture>riscv:rv64</architecture>\n  <feature name=\"org.gnu.gdb.riscv.cpu\">\n",
    );
    for (idx, name) in ABI_NAMES.iter().enumerate() {
        let ty = if idx == 2 { " type=\"data_ptr\"" } else { "" };
        let _ = writeln!(xml, "    <reg name=\"{name}\" bitsize=\"64\"{ty}/>");
    }
    xml.push_str("    <reg name=\"pc\" bitsize=\"64\" type=\"code_ptr\"/>\n");
    xml.push_str("  </feature>\n</target>\n");
    xml
}

fn build_arm32_xml() -> String {
    let mut xml = String::from(
        "<?xml version=\"1.0\"?>\n<target version=\"1.0\">\n  <architecture>arm</architecture>\n  <feature name=\"org.gnu.gdb.arm.core\">\n",
    );
    for i in 0..13 {
        let _ = writeln!(xml, "    <reg name=\"r{i}\" bitsize=\"32\"/>");
    }
    xml.push_str("    <reg name=\"sp\" bitsize=\"32\" type=\"data_ptr\"/>\n");
    xml.push_str("    <reg name=\"lr\" bitsize=\"32\"/>\n");
    xml.push_str("    <reg name=\"pc\" bitsize=\"32\" type=\"code_ptr\"/>\n");
    xml.push_str("    <reg name=\"cpsr\" bitsize=\"32\"/>\n");
    xml.push_str("  </feature>\n</target>\n");
    xml
}

fn build_hexagon_xml() -> String {
    let mut xml = String::from(
        "<?xml version=\"1.0\"?>\n<target version=\"1.0\">\n  <architecture>hexagon</architecture>\n  <feature name=\"org.gnu.gdb.hexagon.core\">\n",
    );
    for i in 0..32 {
        let ty = if i == 29 { " type=\"data_ptr\"" } else { "" };
        let _ = writeln!(xml, "    <reg name=\"r{i}\" bitsize=\"32\"{ty}/>");
    }
    for (name, ty) in [
        ("pc", " type=\"code_ptr\""),
        ("gp", ""),
        ("ugp", ""),
        ("lc0", ""),
        ("sa0", ""),
        ("lc1", ""),
        ("sa1", ""),
        ("p3_0", ""),
        ("usr", ""),
    ] {
        let _ = writeln!(xml, "    <reg name=\"{name}\" bitsize=\"32\"{ty}/>");
    }
    xml.push_str("  </feature>\n</target>\n");
    xml
}

/// Read the full GDB register bank (`g` packet) for any supported vCPU.
pub fn read_registers(vcpu: &dyn VCpu) -> Result<Option<String>> {
    match vcpu.get_state()? {
        CpuState::X86_64(_) => super::x86_registers::read(vcpu),
        CpuState::Aarch64(state) => {
            let mut out = Vec::with_capacity(33 * 8 + 4);
            for x in state.regs.x {
                out.extend_from_slice(&x.to_le_bytes());
            }
            out.extend_from_slice(&state.regs.sp.to_le_bytes());
            out.extend_from_slice(&state.regs.pc.to_le_bytes());
            out.extend_from_slice(&(state.regs.pstate as u32).to_le_bytes());
            Ok(Some(encode_hex(&out)))
        }
        CpuState::RiscV(state) => {
            let mut out = Vec::with_capacity(33 * 8);
            for x in state.regs.x {
                out.extend_from_slice(&x.to_le_bytes());
            }
            out.extend_from_slice(&state.regs.pc.to_le_bytes());
            Ok(Some(encode_hex(&out)))
        }
        CpuState::Aarch32(state) => {
            let mut out = Vec::with_capacity(17 * 4);
            for r in state.regs.r {
                out.extend_from_slice(&r.to_le_bytes());
            }
            out.extend_from_slice(&state.regs.cpsr.to_le_bytes());
            Ok(Some(encode_hex(&out)))
        }
        CpuState::CortexM(state) => {
            let mut out = Vec::with_capacity(17 * 4);
            for r in state.regs.r {
                out.extend_from_slice(&r.to_le_bytes());
            }
            out.extend_from_slice(&state.regs.xpsr.to_le_bytes());
            Ok(Some(encode_hex(&out)))
        }
        CpuState::Hexagon(state) => {
            let mut out = Vec::with_capacity(41 * 4);
            for r in state.regs.r {
                out.extend_from_slice(&r.to_le_bytes());
            }
            for c in [
                state.regs.pc(),
                state.regs.control(11), // GP
                state.regs.control(10), // UGP
                state.regs.control(1),  // LC0
                state.regs.control(0),  // SA0
                state.regs.control(3),  // LC1
                state.regs.control(2),  // SA1
                state.regs.control(4),  // P3:0
                state.regs.usr(),
            ] {
                out.extend_from_slice(&c.to_le_bytes());
            }
            Ok(Some(encode_hex(&out)))
        }
        _ => Ok(None),
    }
}

/// Write the full GDB register bank (`G` packet) for any supported vCPU.
pub fn write_registers(vcpu: &mut dyn VCpu, data: &[u8]) -> Result<bool> {
    let mut state = vcpu.get_state()?;
    match &mut state {
        CpuState::X86_64(_) => return super::x86_registers::write(vcpu, data),
        CpuState::Aarch64(a64) => {
            if data.len() < 33 * 8 + 4 {
                return Ok(false);
            }
            for i in 0..31 {
                a64.regs.x[i] = u64::from_le_bytes(data[i * 8..(i + 1) * 8].try_into().unwrap());
            }
            a64.regs.sp = u64::from_le_bytes(data[31 * 8..32 * 8].try_into().unwrap());
            a64.regs.pc = u64::from_le_bytes(data[32 * 8..33 * 8].try_into().unwrap());
            let cpsr = u32::from_le_bytes(data[33 * 8..33 * 8 + 4].try_into().unwrap());
            a64.regs.pstate = (a64.regs.pstate & !0xFFFF_FFFF) | u64::from(cpsr);
        }
        CpuState::RiscV(rv) => {
            if data.len() < 33 * 8 {
                return Ok(false);
            }
            for i in 1..32 {
                rv.regs.x[i] = u64::from_le_bytes(data[i * 8..(i + 1) * 8].try_into().unwrap());
            }
            rv.regs.x[0] = 0;
            rv.regs.pc = u64::from_le_bytes(data[32 * 8..33 * 8].try_into().unwrap());
        }
        CpuState::Aarch32(a32) => {
            if data.len() < 17 * 4 {
                return Ok(false);
            }
            for i in 0..16 {
                a32.regs.r[i] = u32::from_le_bytes(data[i * 4..(i + 1) * 4].try_into().unwrap());
            }
            a32.regs.cpsr = u32::from_le_bytes(data[16 * 4..17 * 4].try_into().unwrap());
        }
        CpuState::CortexM(cm) => {
            if data.len() < 17 * 4 {
                return Ok(false);
            }
            for i in 0..16 {
                cm.regs.r[i] = u32::from_le_bytes(data[i * 4..(i + 1) * 4].try_into().unwrap());
            }
            cm.regs.xpsr = u32::from_le_bytes(data[16 * 4..17 * 4].try_into().unwrap());
        }
        CpuState::Hexagon(hx) => {
            if data.len() < 33 * 4 {
                return Ok(false);
            }
            for i in 0..32 {
                hx.regs.r[i] = u32::from_le_bytes(data[i * 4..(i + 1) * 4].try_into().unwrap());
            }
            let pc = u32::from_le_bytes(data[32 * 4..33 * 4].try_into().unwrap());
            hx.regs.set_pc(pc);
        }
        _ => return Ok(false),
    }
    vcpu.set_state(&state)?;
    Ok(true)
}

/// Write a single GDB register (`P` packet) for any supported vCPU.
pub fn write_register(vcpu: &mut dyn VCpu, index: usize, data: &[u8]) -> Result<bool> {
    let mut state = vcpu.get_state()?;
    match &mut state {
        CpuState::X86_64(_) => return super::x86_registers::write_one(vcpu, index, data),
        CpuState::Aarch64(a64) => match index {
            0..=30 if data.len() == 8 => {
                a64.regs.x[index] = u64::from_le_bytes(data.try_into().unwrap());
            }
            31 if data.len() == 8 => {
                a64.regs.sp = u64::from_le_bytes(data.try_into().unwrap());
            }
            32 if data.len() == 8 => {
                a64.regs.pc = u64::from_le_bytes(data.try_into().unwrap());
            }
            33 if data.len() == 4 => {
                let cpsr = u32::from_le_bytes(data.try_into().unwrap());
                a64.regs.pstate = (a64.regs.pstate & !0xFFFF_FFFF) | u64::from(cpsr);
            }
            _ => return Ok(false),
        },
        CpuState::RiscV(rv) => match index {
            0 if data.len() == 8 => {
                rv.regs.x[0] = 0;
            }
            1..=31 if data.len() == 8 => {
                rv.regs.x[index] = u64::from_le_bytes(data.try_into().unwrap());
            }
            32 if data.len() == 8 => {
                rv.regs.pc = u64::from_le_bytes(data.try_into().unwrap());
            }
            _ => return Ok(false),
        },
        CpuState::Aarch32(a32) => match index {
            0..=15 if data.len() == 4 => {
                a32.regs.r[index] = u32::from_le_bytes(data.try_into().unwrap());
            }
            16 if data.len() == 4 => {
                a32.regs.cpsr = u32::from_le_bytes(data.try_into().unwrap());
            }
            _ => return Ok(false),
        },
        CpuState::CortexM(cm) => match index {
            0..=15 if data.len() == 4 => {
                cm.regs.r[index] = u32::from_le_bytes(data.try_into().unwrap());
            }
            16 if data.len() == 4 => {
                cm.regs.xpsr = u32::from_le_bytes(data.try_into().unwrap());
            }
            _ => return Ok(false),
        },
        CpuState::Hexagon(hx) => match index {
            0..=31 if data.len() == 4 => {
                hx.regs.r[index] = u32::from_le_bytes(data.try_into().unwrap());
            }
            32 if data.len() == 4 => {
                hx.regs.set_pc(u32::from_le_bytes(data.try_into().unwrap()));
            }
            _ => return Ok(false),
        },
        _ => return Ok(false),
    }
    vcpu.set_state(&state)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_xml_is_valid_xml_for_all_architectures() {
        for arch in [
            ArchKind::X86_64,
            ArchKind::Aarch64,
            ArchKind::Riscv64,
            ArchKind::Armv7a,
            ArchKind::CortexM,
            ArchKind::Hexagon,
        ] {
            let xml = target_xml(arch);
            let doc = roxmltree::Document::parse_with_options(
                &xml,
                roxmltree::ParsingOptions {
                    allow_dtd: true,
                    ..Default::default()
                },
            )
            .unwrap_or_else(|e| panic!("invalid XML for {arch:?}: {e}"));
            assert_eq!(doc.root_element().tag_name().name(), "target");
        }
    }
}
