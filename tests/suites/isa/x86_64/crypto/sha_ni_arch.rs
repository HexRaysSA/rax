//! Exceptions of the legacy SHA instructions, also for prefixes that they reject.

use crate::common::{run_until_hlt, setup_vm, setup_vm_no_idt};
use rax::vm::vcpu::{Registers, VCpu, VcpuExit};

const SHA_REGISTER_FORMS: &[(&str, &[u8])] = &[
    ("SHA1NEXTE", &[0x0F, 0x38, 0xC8, 0xC1]),
    ("SHA1MSG1", &[0x0F, 0x38, 0xC9, 0xC1]),
    ("SHA1MSG2", &[0x0F, 0x38, 0xCA, 0xC1]),
    ("SHA256RNDS2", &[0x0F, 0x38, 0xCB, 0xC1]),
    ("SHA256MSG1", &[0x0F, 0x38, 0xCC, 0xC1]),
    ("SHA256MSG2", &[0x0F, 0x38, 0xCD, 0xC1]),
    ("SHA1RNDS4", &[0x0F, 0x3A, 0xCC, 0xC1, 0x03]),
];

const SHA_MEMORY_FORMS: &[(&str, &[u8])] = &[
    ("SHA1NEXTE", &[0x0F, 0x38, 0xC8, 0x00]),
    ("SHA1MSG1", &[0x0F, 0x38, 0xC9, 0x00]),
    ("SHA1MSG2", &[0x0F, 0x38, 0xCA, 0x00]),
    ("SHA256RNDS2", &[0x0F, 0x38, 0xCB, 0x00]),
    ("SHA256MSG1", &[0x0F, 0x38, 0xCC, 0x00]),
    ("SHA256MSG2", &[0x0F, 0x38, 0xCD, 0x00]),
    ("SHA1RNDS4", &[0x0F, 0x3A, 0xCC, 0x00, 0x03]),
];

/// The opcodes are listed as `NP`, which excludes the prefixes 66, F2 and F3
/// (Intel SDM Vol. 2, 3.1.1.1).
#[test]
fn sha_ni_rejects_mandatory_prefixes() {
    for &(name, instruction) in SHA_REGISTER_FORMS {
        let mut code = instruction.to_vec();
        code.push(0xF4);
        let (mut vcpu, _) = setup_vm(&code, None);
        run_until_hlt(&mut vcpu).unwrap_or_else(|error| panic!("{name}: {error}"));

        for prefix in [0x66, 0xF2, 0xF3] {
            let mut prefixed = vec![prefix];
            prefixed.extend_from_slice(&code);
            let (mut vcpu, _) = setup_vm_no_idt(&prefixed, None);
            let error = vcpu
                .run()
                .expect_err("a prefixed SHA instruction should raise #UD");
            assert!(
                error.to_string().contains("IDT entry 6 not present"),
                "{name} prefix {prefix:02X}: expected #UD, got {error}"
            );
        }
    }
}

#[test]
fn sha_ni_misaligned_memory_sources_raise_gp_before_reading() {
    for &(name, instruction) in SHA_MEMORY_FORMS {
        let mut code = instruction.to_vec();
        code.push(0xF4);
        let mut regs = Registers::default();
        // Unmapped and misaligned: Type-4 exception ordering requires #GP(0)
        // before the source read could produce a page/memory fault.
        regs.rax = 0xDEAD_0001;
        let (mut vcpu, _) = setup_vm_no_idt(&code, Some(regs));
        match vcpu.run() {
            Err(error) => {
                let message = error.to_string();
                assert!(
                    message.contains("vector 13")
                        || message.contains("IDT entry 13")
                        || message.contains("#GP"),
                    "{name} must inject #GP(0), got {message}",
                );
            }
            Ok(VcpuExit::Hlt) => panic!("{name} accepted a misaligned m128 source"),
            Ok(other) => panic!("{name} must inject #GP(0), got {other:?}"),
        }
    }
}
