//! Names of guest instructions in the report of `RAX_JIT_STATS`. The report of
//! an AArch64 host, in `aarch64/stats.rs`, uses the same names.

use crate::cpu::X86_64Vcpu;

/// Name of an instruction: prefixes other than REX and segment overrides, REX.W,
/// opcode, and the reg field and form of ModRM. Only one-byte opcodes that have
/// no ModRM byte can show a byte of their immediate operand instead.
fn name(bytes: &[u8], long_mode: bool) -> String {
    let mut name = String::new();
    let mut rest = bytes;
    let mut push = |text: String| {
        if !name.is_empty() {
            name.push(' ');
        }
        name.push_str(&text);
    };
    while let [byte, tail @ ..] = rest {
        match byte {
            0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 => {}
            0x66 | 0x67 | 0xF0 | 0xF2 | 0xF3 => push(format!("{byte:02x}")),
            _ => break,
        }
        rest = tail;
    }
    if let [rex @ 0x40..=0x4F, tail @ ..] = rest
        && long_mode
    {
        if rex & 8 != 0 {
            push("REX.W".into());
        }
        rest = tail;
    }
    let opcode = match rest {
        [0x0F, 0x38 | 0x3A, ..] => 3,
        [0x0F, ..] => 2,
        [0x62, ..] if long_mode => 5,
        [0xC4, ..] if long_mode => 4,
        [0xC5, ..] if long_mode => 3,
        _ => 1,
    }
    .min(rest.len());
    for byte in &rest[..opcode] {
        push(format!("{byte:02x}"));
    }
    if let Some(modrm) = rest.get(opcode) {
        if rest[..opcode] == [0x0F, 0x01] && *modrm >= 0xC0 {
            // Each value is a different instruction without operands.
            push(format!("{modrm:02x}"));
            return name;
        }
        let form = if modrm >> 6 == 3 { "r" } else { "m" };
        push(format!("/{} {form}", modrm >> 3 & 7));
    }
    name
}

impl X86_64Vcpu {
    /// Name of the instruction at `rip`.
    pub(super) fn jit_name_instruction(&mut self, rip: u64) -> String {
        let linear = if self.sregs.cs.l {
            rip
        } else {
            self.segment_linear(self.sregs.cs.base, rip)
        };
        match self.jit_read_lift_window(linear, crate::decode::MAX_INSN_LEN) {
            Some(bytes) => name(&bytes, self.sregs.cs.l),
            None => "unreadable".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::name;

    #[test]
    fn names_show_the_opcode_and_the_form() {
        for (bytes, long_mode, expected) in [
            (&[0x48, 0x8B, 0x03][..], true, "REX.W 8b /0 m"),
            (&[0x48, 0x8B, 0x03], false, "48 /1 m"),
            (&[0x65, 0x0F, 0xC7, 0x0E], true, "0f c7 /1 m"),
            (&[0xF3, 0x0F, 0xAE, 0xD0], true, "f3 0f ae /2 r"),
            (&[0x66, 0x0F, 0x38, 0x17, 0xC1], true, "66 0f 38 17 /0 r"),
            (&[0x0F, 0x01, 0xCA], true, "0f 01 ca"),
            (&[0xFB], true, "fb"),
        ] {
            assert_eq!(name(bytes, long_mode), expected, "{bytes:02x?}");
        }
    }
}
