//! GDB `target.xml` descriptions for each guest architecture.

use std::fmt::Write as _;

use rax_core::guest::ArchKind;

/// Generate a compact, well-formed GDB RSP `target.xml` for `arch`.
pub fn user_target_xml(arch: ArchKind) -> String {
    let mut xml = String::from("<?xml version=\"1.0\"?>\n<target version=\"1.0\">\n");
    match arch {
        ArchKind::X86_64 => {
            xml.push_str("  <architecture>i386:x86-64</architecture>\n");
            xml.push_str("  <feature name=\"org.gnu.gdb.i386.core\">\n");
            for (name, bits, ty) in [
                ("rax", 64, "int64"),
                ("rbx", 64, "int64"),
                ("rcx", 64, "int64"),
                ("rdx", 64, "int64"),
                ("rsi", 64, "int64"),
                ("rdi", 64, "int64"),
                ("rbp", 64, "data_ptr"),
                ("rsp", 64, "data_ptr"),
                ("r8", 64, "int64"),
                ("r9", 64, "int64"),
                ("r10", 64, "int64"),
                ("r11", 64, "int64"),
                ("r12", 64, "int64"),
                ("r13", 64, "int64"),
                ("r14", 64, "int64"),
                ("r15", 64, "int64"),
                ("rip", 64, "code_ptr"),
                ("eflags", 32, "int32"),
                ("cs", 32, "int32"),
                ("ss", 32, "int32"),
                ("ds", 32, "int32"),
                ("es", 32, "int32"),
                ("fs", 32, "int32"),
                ("gs", 32, "int32"),
            ] {
                let _ = writeln!(
                    xml,
                    "    <reg name=\"{name}\" bitsize=\"{bits}\" type=\"{ty}\"/>"
                );
            }
            xml.push_str("  </feature>\n");
        }
        ArchKind::Aarch64 => {
            xml.push_str("  <architecture>aarch64</architecture>\n");
            xml.push_str("  <feature name=\"org.gnu.gdb.aarch64.core\">\n");
            for i in 0..31 {
                let _ = writeln!(xml, "    <reg name=\"x{i}\" bitsize=\"64\"/>");
            }
            xml.push_str("    <reg name=\"sp\" bitsize=\"64\" type=\"data_ptr\"/>\n");
            xml.push_str("    <reg name=\"pc\" bitsize=\"64\" type=\"code_ptr\"/>\n");
            xml.push_str("    <reg name=\"cpsr\" bitsize=\"32\"/>\n");
            xml.push_str("  </feature>\n");
        }
        ArchKind::Riscv64 => {
            const RV_REGS: [&str; 32] = [
                "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "fp", "s1", "a0", "a1", "a2",
                "a3", "a4", "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9",
                "s10", "s11", "t3", "t4", "t5", "t6",
            ];
            xml.push_str("  <architecture>riscv:rv64</architecture>\n");
            xml.push_str("  <feature name=\"org.gnu.gdb.riscv.cpu\">\n");
            for (idx, name) in RV_REGS.iter().enumerate() {
                let ty = if idx == 2 { " type=\"data_ptr\"" } else { "" };
                let _ = writeln!(xml, "    <reg name=\"{name}\" bitsize=\"64\"{ty}/>");
            }
            xml.push_str("    <reg name=\"pc\" bitsize=\"64\" type=\"code_ptr\"/>\n");
            xml.push_str("  </feature>\n");
        }
        ArchKind::Armv7a
        | ArchKind::Armv8a32
        | ArchKind::CortexR
        | ArchKind::Armv5tej
        | ArchKind::CortexM => {
            xml.push_str("  <architecture>arm</architecture>\n");
            xml.push_str("  <feature name=\"org.gnu.gdb.arm.core\">\n");
            for i in 0..13 {
                let _ = writeln!(xml, "    <reg name=\"r{i}\" bitsize=\"32\"/>");
            }
            xml.push_str("    <reg name=\"sp\" bitsize=\"32\" type=\"data_ptr\"/>\n");
            xml.push_str("    <reg name=\"lr\" bitsize=\"32\"/>\n");
            xml.push_str("    <reg name=\"pc\" bitsize=\"32\" type=\"code_ptr\"/>\n");
            xml.push_str("    <reg name=\"cpsr\" bitsize=\"32\"/>\n");
            xml.push_str("  </feature>\n");
        }
        ArchKind::Hexagon => {
            xml.push_str("  <architecture>hexagon</architecture>\n");
            xml.push_str("  <feature name=\"org.gnu.gdb.hexagon.core\">\n");
            for i in 0..32 {
                let _ = writeln!(xml, "    <reg name=\"r{i}\" bitsize=\"32\"/>");
            }
            xml.push_str("    <reg name=\"pc\" bitsize=\"32\" type=\"code_ptr\"/>\n");
            xml.push_str("  </feature>\n");
        }
    }
    xml.push_str("</target>\n");
    xml
}
