//! A C and WMMX2 kernel built with `arm-none-eabi-gcc -mcpu=iwmmxt2 -O2`, run
//! across an `RAXA3207` snapshot.

use std::process::Command;
use std::sync::Arc;

use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use super::{gnu_words, has_tool};
use crate::aarch32::adapter::Aarch32Vcpu;
use rax_contracts::{VCpu, VcpuExit};
use rax_core::guest::Aarch32Isa;

#[test]
fn gcc_compiled_iwmmxt2_dsp_kernel_runs_on_vcpu_and_roundtrips_raxa3207_snapshot() {
    // Compile a real freestanding C + inline WMMX2 assembly kernel with `arm-none-eabi-gcc -mcpu=iwmmxt2 -O2`:
    // Computes 16-tap Q15 / signed-16 dot product + byte SAD over two buffers in RAM, then halts via WFI.
    let c_src = r#"
        typedef unsigned int u32;
        typedef short i16;
        typedef unsigned char u8;

        __attribute__((naked, section(".text.entry")))
        void _start(void) {
            __asm__ volatile(
                "mov sp, #0x18000\n"
                "mov r0, #3\n"
                "mcr p15, 0, r0, c15, c1, 0\n" /* Enable CP0 & CP1 in CPAR */
                "bl wmmx2_kernel\n"
                "mov r4, #0x14000\n"
                "str r0, [r4, #0]\n"
                "str r1, [r4, #4]\n"
                "mcr p15, 0, r0, c7, c0, 4\n"  /* ARMv5 WFI */
            );
        }

        __attribute__((noinline))
        unsigned long long wmmx2_kernel(void) {
            const i16 *x = (const i16 *)0x12000;
            const i16 *y = (const i16 *)0x12100;
            const u8  *p = (const u8  *)0x12200;
            const u8  *q = (const u8  *)0x12300;

            __asm__ volatile("wzero wr0\n wzero wr5\n");
            for (int i = 0; i < 16; i += 4) {
                const i16 *xp = x + i;
                const i16 *yp = y + i;
                __asm__ volatile(
                    "wldrd wr1, [%0]\n"
                    "wldrd wr2, [%1]\n"
                    "wmacs wr0, wr1, wr2\n"
                    :
                    : "r"(xp), "r"(yp)
                    : "memory"
                );
            }
            for (int j = 0; j < 32; j += 8) {
                const u8 *pp = p + j;
                const u8 *qp = q + j;
                __asm__ volatile(
                    "wldrd wr3, [%0]\n"
                    "wldrd wr4, [%1]\n"
                    "wsadb wr5, wr3, wr4\n"
                    :
                    : "r"(pp), "r"(qp)
                    : "memory"
                );
            }
            u32 mac_lo, mac_hi, sad_lo, sad_hi;
            __asm__ volatile(
                "tmrrc %0, %1, wr0\n"
                "tmrrc %2, %3, wr5\n"
                : "=r"(mac_lo), "=r"(mac_hi), "=r"(sad_lo), "=r"(sad_hi)
            );
            u32 combined_lo = mac_lo ^ sad_lo;
            u32 combined_hi = mac_hi + sad_lo;
            return ((unsigned long long)combined_hi << 32) | combined_lo;
        }
    "#;

    let mem = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x30000)]).unwrap());
    let entry_pc = if has_tool("arm-none-eabi-gcc") {
        let dir = std::env::temp_dir();
        let tag = format!("rax_gcc_iwmmxt2_{}", std::process::id());
        let c_path = dir.join(format!("{tag}.c"));
        let elf_path = dir.join(format!("{tag}.elf"));
        std::fs::write(&c_path, c_src).unwrap();

        let gcc = Command::new("arm-none-eabi-gcc")
            .args([
                "-mcpu=iwmmxt2",
                "-O2",
                "-nostdlib",
                "-Wl,-Ttext=0x1000,-e,_start",
            ])
            .arg(&c_path)
            .arg("-o")
            .arg(&elf_path)
            .output()
            .expect("arm-none-eabi-gcc must be installed");
        assert!(
            gcc.status.success(),
            "arm-none-eabi-gcc -mcpu=iwmmxt2 failed:\n{}",
            String::from_utf8_lossy(&gcc.stderr)
        );

        let elf_bytes = std::fs::read(&elf_path).unwrap();
        let _ = std::fs::remove_file(&c_path);
        let _ = std::fs::remove_file(&elf_path);

        let elf = goblin::elf::Elf::parse(&elf_bytes).unwrap();

        for ph in &elf.program_headers {
            if ph.p_type == goblin::elf::program_header::PT_LOAD && ph.p_filesz > 0 {
                let start = ph.p_offset as usize;
                let end = start + (ph.p_filesz as usize);
                mem.write_slice(&elf_bytes[start..end], GuestAddress(ph.p_vaddr))
                    .unwrap();
            }
        }
        elf.entry
    } else {
        eprintln!("Replaying Arm GCC 15.2.Rel1 iwMMXt2 kernel");
        for (index, word) in gnu_words::KERNEL.iter().enumerate() {
            mem.write_obj(word.to_le_bytes(), GuestAddress(0x1000 + 4 * index as u64))
                .unwrap();
        }
        0x1070
    };

    // Populate deterministic test vectors x[16], y[16], p[32], q[32] and compute Rust reference:
    let mut exp_mac: i64 = 0;
    for i in 0..16i16 {
        let xv: i16 = (i * 317 - 1900) as i16;
        let yv: i16 = (-i * 521 + 1100) as i16;
        mem.write_obj(xv.to_le_bytes(), GuestAddress(0x12000 + (i as u64) * 2))
            .unwrap();
        mem.write_obj(yv.to_le_bytes(), GuestAddress(0x12100 + (i as u64) * 2))
            .unwrap();
        exp_mac += i64::from(xv) * i64::from(yv);
    }
    let mut exp_sad: u32 = 0;
    for j in 0..32u32 {
        let pv: u8 = ((j * 73 + 19) & 0xFF) as u8;
        let qv: u8 = ((j * 131 + 211) & 0xFF) as u8;
        mem.write_obj([pv], GuestAddress(0x12200 + u64::from(j)))
            .unwrap();
        mem.write_obj([qv], GuestAddress(0x12300 + u64::from(j)))
            .unwrap();
        exp_sad += u32::from(pv).abs_diff(u32::from(qv));
    }

    let mut vcpu = Aarch32Vcpu::new(0, mem.clone());
    vcpu.configure_fp_profile(Aarch32Isa::Iwmmxt2);
    vcpu.set_current_pc(entry_pc).unwrap();

    // Step 18 instructions (mid-WMMX2 loop with active wR0..wR5 and CPAR=3!), snapshot via RAXA3207,
    // restore into a fresh vCPU, and run to completion!
    for _ in 0..18 {
        assert!(vcpu.step_insn().unwrap().is_none());
    }
    let snap = vcpu.save_context().unwrap();
    assert!(snap.starts_with(b"RAXA3207"));

    let mut restored = Aarch32Vcpu::new(0, mem.clone());
    restored.configure_fp_profile(Aarch32Isa::Iwmmxt2);
    restored.restore_context(&snap).unwrap();
    let exit = restored.run().unwrap();
    assert!(matches!(exit, VcpuExit::Hlt));

    let out_lo = u32::from_le_bytes(mem.read_obj(GuestAddress(0x14000)).unwrap());
    let out_hi = u32::from_le_bytes(mem.read_obj(GuestAddress(0x14004)).unwrap());
    let mac_u64 = exp_mac as u64;
    assert_eq!(out_lo, (mac_u64 as u32) ^ exp_sad);
    assert_eq!(out_hi, ((mac_u64 >> 32) as u32).wrapping_add(exp_sad));
}
