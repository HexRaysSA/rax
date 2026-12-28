//! Real-firmware PC platform integration tests (`--bios` on i440FX + PIIX3/PIIX4 + StdVGA).
//!
//! Tier 1 uses synthetic 64 KiB real-mode reset-vector ROMs with no external assets.
//! Tier 2 discovers real SeaBIOS (`bios-256k.bin` + `vgabios-stdvga.bin`) via
//! `RAX_SEABIOS_DIR` or `/usr/share/seabios` (hard-failing when `RAX_SEABIOS_REQUIRE=1`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rax::config::{ArchKind, BackendKind, CliConfig, ImageAccess, MemorySize, VmConfig};
use rax::vm::runtime::Vmm;
use rax::vm::snapshot::{Snapshot, SnapshotBundle};

const TEST_RAM_BYTES: u64 = 128 * 1024 * 1024;
const ROM_SIZE: usize = 64 * 1024;
const CODE_OFF: usize = 0xE000;
const RESET_OFF: usize = 0xFFF0;

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let base = option_env!("CARGO_TARGET_TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        std::fs::create_dir_all(&base).unwrap();
        let path = base.join(format!(
            "rax-pc-fw-{tag}-{}-{}",
            std::process::id(),
            NEXT_ID.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!("retaining failed test fixture at {}", self.0.display());
        } else {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

/// Minimal 16-bit x86 real-mode emitter for synthetic BIOS ROM payloads.
struct RmAsm {
    buf: Vec<u8>,
}

impl RmAsm {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn emit(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    fn pos(&self) -> usize {
        self.buf.len()
    }

    /// `mov al, imm8 ; out port8, al` (or via DX when port > 0xFF).
    fn out_port_u8(&mut self, port: u16, val: u8) {
        self.emit(&[0xB0, val]); // mov al, val
        if port <= 0xFF {
            self.emit(&[0xE6, port as u8]); // out imm8, al
        } else {
            self.emit(&[0xBA]); // mov dx, port
            self.emit(&port.to_le_bytes());
            self.emit(&[0xEE]); // out dx, al
        }
    }

    fn out_port_u16(&mut self, port: u16, val: u16) {
        self.emit(&[0xB8]); // mov ax, val
        self.emit(&val.to_le_bytes());
        self.emit(&[0xBA]); // mov dx, port
        self.emit(&port.to_le_bytes());
        self.emit(&[0xEF]); // out dx, ax
    }

    fn out_port_u32(&mut self, port: u16, val: u32) {
        self.emit(&[0x66, 0xB8]); // mov eax, imm32
        self.emit(&val.to_le_bytes());
        self.emit(&[0xBA]); // mov dx, port
        self.emit(&port.to_le_bytes());
        self.emit(&[0x66, 0xEF]); // out dx, eax
    }

    fn in_port_u8(&mut self, port: u16) {
        if port <= 0xFF {
            self.emit(&[0xE4, port as u8]); // in al, imm8
        } else {
            self.emit(&[0xBA]); // mov dx, port
            self.emit(&port.to_le_bytes());
            self.emit(&[0xEC]); // in al, dx
        }
    }

    fn in_port_u16(&mut self, port: u16) {
        self.emit(&[0xBA]); // mov dx, port
        self.emit(&port.to_le_bytes());
        self.emit(&[0xED]); // in ax, dx
    }

    /// Write a literal ASCII message to debugcon port.
    fn emit_debugcon(&mut self, port: u16, msg: &[u8]) {
        self.emit(&[0xBA]); // mov dx, port
        self.emit(&port.to_le_bytes());
        for &b in msg {
            self.emit(&[0xB0, b, 0xEE]); // mov al, b ; out dx, al
        }
    }

    /// PCI Type-1 config byte write to `(bus, dev, func, reg)`.
    fn pci_write_u8(&mut self, bus: u8, dev: u8, func: u8, reg: u8, val: u8) {
        let addr = 0x8000_0000u32
            | (u32::from(bus) << 16)
            | (u32::from(dev) << 11)
            | (u32::from(func) << 8)
            | u32::from(reg & 0xFC);
        self.out_port_u32(0x0CF8, addr);
        self.out_port_u8(0x0CFC + u16::from(reg & 3), val);
    }

    /// PCI Type-1 config dword write to `(bus, dev, func, reg)`.
    fn pci_write_u32(&mut self, bus: u8, dev: u8, func: u8, reg: u8, val: u32) {
        let addr = 0x8000_0000u32
            | (u32::from(bus) << 16)
            | (u32::from(dev) << 11)
            | (u32::from(func) << 8)
            | u32::from(reg & 0xFC);
        self.out_port_u32(0x0CF8, addr);
        self.out_port_u32(0x0CFC, val);
    }

    /// Shadow-copy the 4 KiB payload (`0xF000:0xE000..0xEFFF`) from ROM into
    /// shadow RAM while PAM0 is WE=1, RE=0 (`0x20`), matching SeaBIOS's exact
    /// self-shadowing sequence so code continues running after RE=1 is enabled.
    fn shadow_copy_code_page(&mut self) {
        self.pci_write_u8(0, 0, 0, 0x59, 0x20); // PAM0: WE=1, RE=0
        self.emit(&[
            0xFC, // cld
            0xB8, 0x00, 0xF0, // mov ax, 0xF000
            0x8E, 0xD8, // mov ds, ax
            0x8E, 0xC0, // mov es, ax
            0xBE, 0x00, 0xE0, // mov si, 0xE000
            0xBF, 0x00, 0xE0, // mov di, 0xE000
            0xB9, 0x00, 0x04, // mov cx, 0x0400 (1024 dwords = full 4 KiB 0xE000..0xEFFF)
            0x66, 0xF3, 0xA5, // rep movsd (ROM -> shadow RAM)
        ]);
    }

    /// Write i8042 controller output port (`cmd 0xD1`, data byte).
    fn i8042_write_outport(&mut self, val: u8) {
        self.out_port_u8(0x64, 0xD1);
        self.out_port_u8(0x60, val);
    }

    /// Enable PIIX4 PM (`00:01.3` PMBA=0x0600, PMIOSE=1) and trigger ACPI S5 poweroff.
    fn acpi_s5_poweroff(&mut self) {
        self.pci_write_u32(0, 1, 3, 0x40, 0x0000_0601);
        self.pci_write_u8(0, 1, 3, 0x80, 0x01);
        self.out_port_u16(0x0604, 0x2000); // PM1_CNT = SLP_EN | SLP_TYP(0)
        self.emit(&[0xFA, 0xF4, 0xEB, 0xFD]); // cli ; hlt ; jmp -3
    }

    /// Emit `cmp al, expected ; je +ok ; emit(fail_byte) ; acpi_s5_poweroff`.
    fn assert_al(&mut self, port: u16, expected: u8, fail_tag: u8) {
        self.emit(&[0x3C, expected]); // cmp al, expected
        let jz_pos = self.pos();
        self.emit(&[0x74, 0x00]); // je short ok
        self.emit_debugcon(port, &[b'!', fail_tag]);
        self.acpi_s5_poweroff();
        let rel = (self.pos() - (jz_pos + 2)) as u8;
        self.buf[jz_pos + 1] = rel;
    }

    /// Emit `cmp ax, expected ; je +ok ; emit(fail_byte) ; acpi_s5_poweroff`.
    fn assert_ax(&mut self, port: u16, expected: u16, fail_tag: u8) {
        self.emit(&[0x3D]); // cmp ax, imm16
        self.emit(&expected.to_le_bytes());
        let jz_pos = self.pos();
        self.emit(&[0x74, 0x00]); // je short ok
        self.emit_debugcon(port, &[b'!', fail_tag]);
        self.acpi_s5_poweroff();
        let rel = (self.pos() - (jz_pos + 2)) as u8;
        self.buf[jz_pos + 1] = rel;
    }
}

/// Package a real-mode payload at `0xE000` inside a 64 KiB ROM whose reset
/// vector at `0xFFF0` far-jumps to `0xF000:0xE000` (entering low 1 MiB alias).
fn build_synthetic_rom(code: &[u8], data_patch: Option<(usize, &[u8])>) -> Vec<u8> {
    assert!(code.len() <= 0x1000, "synthetic ROM code must fit in 4 KiB");
    let mut rom = vec![0x90u8; ROM_SIZE];
    rom[CODE_OFF..CODE_OFF + code.len()].copy_from_slice(code);
    if let Some((off, bytes)) = data_patch {
        rom[off..off + bytes.len()].copy_from_slice(bytes);
    }
    // Reset vector at 0xFFF0 (physical 0xFFFF_FFF0): jmp far 0xF000:0xE000.
    rom[RESET_OFF..RESET_OFF + 5].copy_from_slice(&[
        0xEA,
        (CODE_OFF & 0xFF) as u8,
        ((CODE_OFF >> 8) & 0xFF) as u8,
        0x00,
        0xF0,
    ]);
    rom
}

fn firmware_config(bios: &Path, debugcon: &Path) -> VmConfig {
    VmConfig::from_sources(
        CliConfig {
            arch: Some(ArchKind::X86_64),
            backend: Some(BackendKind::Emulator),
            memory: Some(MemorySize(TEST_RAM_BYTES)),
            bios: Some(bios.to_path_buf()),
            debugcon: Some(debugcon.to_path_buf()),
            ..Default::default()
        },
        None,
    )
    .unwrap()
}

// ── Tier 1: Unconditional synthetic real-mode reset-vector ROM tests ─────────

#[test]
fn reset_vector_debugcon_and_acpi_s5_poweroff() {
    let dir = TempDir::new("reset-s5");
    let rom_path = dir.path("bios.bin");
    let log_path = dir.path("debugcon.log");

    let mut asm = RmAsm::new();
    asm.emit_debugcon(0xE9, b"RESET-OK\n");
    asm.acpi_s5_poweroff();
    std::fs::write(&rom_path, build_synthetic_rom(&asm.buf, None)).unwrap();

    let mut vmm = Vmm::new(firmware_config(&rom_path, &log_path)).unwrap();
    vmm.run().unwrap();

    let log = std::fs::read_to_string(&log_path).unwrap();
    assert_eq!(log, "RESET-OK\n");
}

#[test]
fn i440fx_pam_shadow_transition_isolates_rom_and_ram() {
    let dir = TempDir::new("pam");
    let rom_path = dir.path("bios.bin");
    let log_path = dir.path("debugcon.log");

    // Place sentinel 0x5A at ROM offset 0xF000 (linear 0x000F_F000 in segment 0xF000).
    let mut asm = RmAsm::new();
    // mov ax, 0xF000 ; mov ds, ax
    asm.emit(&[0xB8, 0x00, 0xF0, 0x8E, 0xD8]);

    // Phase 1: PAM0 = 0x00 (ROM read, writes dropped).
    asm.emit(&[0xA0, 0x00, 0xF0]); // mov al, [0xF000]
    asm.assert_al(0xE9, 0x5A, b'1');
    asm.emit(&[0xC6, 0x06, 0x00, 0xF0, 0xA5]); // mov byte [0xF000], 0xA5
    asm.emit(&[0xA0, 0x00, 0xF0]); // mov al, [0xF000]
    asm.assert_al(0xE9, 0x5A, b'2');

    // Phase 2: PAM0 = 0x20 (WE=1, RE=0 -> writes go to shadow RAM, reads stay ROM).
    // Shadow-copy our code page into RAM first so switching RE=1 keeps executing.
    asm.shadow_copy_code_page();
    asm.emit(&[0xC6, 0x06, 0x00, 0xF0, 0xA5]); // write 0xA5 to shadow RAM
    asm.emit(&[0xA0, 0x00, 0xF0]); // read must still see ROM 0x5A
    asm.assert_al(0xE9, 0x5A, b'3');

    // Phase 3: PAM0 = 0x30 (WE=1, RE=1 -> reads & writes hit shadow RAM).
    asm.pci_write_u8(0, 0, 0, 0x59, 0x30);
    asm.emit(&[0xA0, 0x00, 0xF0]); // read must now see shadow RAM 0xA5
    asm.assert_al(0xE9, 0xA5, b'4');

    // Phase 4: PAM0 = 0x10 (WE=0, RE=1 -> read-only shadow RAM).
    asm.pci_write_u8(0, 0, 0, 0x59, 0x10);
    asm.emit(&[0xC6, 0x06, 0x00, 0xF0, 0x33]); // write dropped
    asm.emit(&[0xA0, 0x00, 0xF0]); // read still sees 0xA5
    asm.assert_al(0xE9, 0xA5, b'5');

    asm.emit_debugcon(0xE9, b"PAM-OK");
    asm.acpi_s5_poweroff();
    std::fs::write(
        &rom_path,
        build_synthetic_rom(&asm.buf, Some((0xF000, &[0x5A]))),
    )
    .unwrap();

    let mut vmm = Vmm::new(firmware_config(&rom_path, &log_path)).unwrap();
    vmm.run().unwrap();

    assert_eq!(std::fs::read_to_string(&log_path).unwrap(), "PAM-OK");
}

#[test]
fn a20_gate_toggles_megabyte_wrap_via_port_92() {
    let dir = TempDir::new("a20");
    let rom_path = dir.path("bios.bin");
    let log_path = dir.path("debugcon.log");

    let mut asm = RmAsm::new();
    // DS = 0x0000 -> [0x0500] = phys 0x0000_0500.
    // ES = 0xFFFF -> ES:[0x0510] = linear 0x0010_0500 (wraps to 0x0000_0500 when A20=0).
    asm.emit(&[0x31, 0xC0, 0x8E, 0xD8]); // xor ax, ax ; mov ds, ax
    asm.emit(&[0xB8, 0xFF, 0xFF, 0x8E, 0xC0]); // mov ax, 0xFFFF ; mov es, ax

    // Disable both PC A20 sources (i8042 output port bit 1 AND port 0x92 bit 1).
    asm.i8042_write_outport(0x01); // reset#=1, A20=0
    asm.out_port_u8(0x92, 0x00);
    asm.emit(&[0xC6, 0x06, 0x00, 0x05, 0x11]); // mov byte [ds:0x0500], 0x11
    asm.emit(&[0x26, 0xC6, 0x06, 0x10, 0x05, 0x22]); // mov byte [es:0x0510], 0x22
    asm.emit(&[0xA0, 0x00, 0x05]); // mov al, [ds:0x0500] -> must alias to 0x22
    asm.assert_al(0xE9, 0x22, b'1');

    // Enable A20 via port 0x92 (bit 1 = 1) alone.
    asm.out_port_u8(0x92, 0x02);
    asm.emit(&[0xC6, 0x06, 0x00, 0x05, 0x33]); // mov byte [ds:0x0500], 0x33
    asm.emit(&[0x26, 0xC6, 0x06, 0x10, 0x05, 0x44]); // mov byte [es:0x0510], 0x44
    asm.emit(&[0xA0, 0x00, 0x05]); // mov al, [ds:0x0500] -> must stay 0x33
    asm.assert_al(0xE9, 0x33, b'2');
    asm.emit(&[0x26, 0xA0, 0x10, 0x05]); // mov al, [es:0x0510] -> must be 0x44
    asm.assert_al(0xE9, 0x44, b'3');

    // Enable A20 via i8042 alone (port 0x92 cleared, i8042 bit 1 set) -> still unmasked.
    asm.out_port_u8(0x92, 0x00);
    asm.i8042_write_outport(0x03); // reset#=1, A20=1
    asm.emit(&[0xC6, 0x06, 0x00, 0x05, 0x55]);
    asm.emit(&[0x26, 0xC6, 0x06, 0x10, 0x05, 0x66]);
    asm.emit(&[0xA0, 0x00, 0x05]);
    asm.assert_al(0xE9, 0x55, b'4');
    asm.emit(&[0x26, 0xA0, 0x10, 0x05]);
    asm.assert_al(0xE9, 0x66, b'5');

    asm.emit_debugcon(0xE9, b"A20-OK");
    asm.acpi_s5_poweroff();
    std::fs::write(&rom_path, build_synthetic_rom(&asm.buf, None)).unwrap();

    let mut vmm = Vmm::new(firmware_config(&rom_path, &log_path)).unwrap();
    vmm.run().unwrap();

    assert_eq!(std::fs::read_to_string(&log_path).unwrap(), "A20-OK");
}

#[test]
fn cf9_reset_honors_no_reboot_and_reenters_reset_vector() {
    let dir = TempDir::new("cf9");
    let rom_path = dir.path("bios.bin");

    // ROM checks sentinel at 0x0000:0x0500:
    //  - First pass (!= 0xCA): writes 0xCA, emits '1', triggers 0xCF9 hard reset (0x06).
    //  - Second pass (== 0xCA): emits '2', triggers ACPI S5 poweroff.
    let mut asm = RmAsm::new();
    asm.emit(&[0x31, 0xC0, 0x8E, 0xD8]); // xor ax, ax ; mov ds, ax
    asm.emit(&[0x80, 0x3E, 0x00, 0x05, 0xCA]); // cmp byte [0x0500], 0xCA
    let je_second = asm.pos();
    asm.emit(&[0x74, 0x00]); // je second_pass
    asm.emit(&[0xC6, 0x06, 0x00, 0x05, 0xCA]); // mov byte [0x0500], 0xCA
    asm.emit_debugcon(0xE9, b"1");
    asm.out_port_u8(0x0CF9, 0x02); // arm SYS_RST
    asm.out_port_u8(0x0CF9, 0x06); // pulse RST_CPU
    asm.emit(&[0xFA, 0xF4, 0xEB, 0xFD]); // cli ; hlt ; jmp -3
    let second_pos = asm.pos();
    asm.buf[je_second + 1] = (second_pos - (je_second + 2)) as u8;
    asm.emit_debugcon(0xE9, b"2");
    asm.acpi_s5_poweroff();
    std::fs::write(&rom_path, build_synthetic_rom(&asm.buf, None)).unwrap();

    // Case A: --no-reboot exits cleanly after emitting '1'.
    let log_no_reboot = dir.path("no_reboot.log");
    let mut cfg = firmware_config(&rom_path, &log_no_reboot);
    cfg.no_reboot = true;
    let mut vmm = Vmm::new(cfg).unwrap();
    vmm.run().unwrap();
    assert_eq!(std::fs::read_to_string(&log_no_reboot).unwrap(), "1");

    // Case B: default reboot re-enters 0xFFFF_FFF0 and emits "12".
    let log_reboot = dir.path("reboot.log");
    let mut vmm = Vmm::new(firmware_config(&rom_path, &log_reboot)).unwrap();
    vmm.run().unwrap();
    assert_eq!(std::fs::read_to_string(&log_reboot).unwrap(), "12");
}

#[test]
fn bios_rejects_hardware_backends_and_non_x86_architectures() {
    let dir = TempDir::new("reject");
    let rom_path = dir.path("bios.bin");
    std::fs::write(&rom_path, vec![0x90u8; ROM_SIZE]).unwrap();

    for (arch, backend) in [
        (ArchKind::X86_64, BackendKind::Kvm),
        (ArchKind::X86_64, BackendKind::Hvf),
        (ArchKind::Aarch64, BackendKind::Emulator),
    ] {
        let err = VmConfig::from_sources(
            CliConfig {
                arch: Some(arch),
                backend: Some(backend),
                memory: Some(MemorySize(TEST_RAM_BYTES)),
                bios: Some(rom_path.clone()),
                ..Default::default()
            },
            None,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("--bios"),
            "unexpected error for ({arch:?}, {backend:?}): {err}"
        );
    }
}

#[test]
fn firmware_checkpoint_roundtrip_preserves_state_without_host_roms() {
    let dir = TempDir::new("ckpt");
    let rom_path = dir.path("bios.bin");
    let vga_rom_path = dir.path("vgabios.bin");
    let snap_dir = dir.path("snaps");
    std::fs::create_dir(&snap_dir).unwrap();
    let src_log = dir.path("src.log");
    let dst_log = dir.path("dst.log");

    let mut asm = RmAsm::new();
    // 1. Shadow-copy code page, switch PAM0 = 0x30 (shadow RAM RW), write 0xC3 to 0xF000:0xF000.
    asm.shadow_copy_code_page();
    asm.pci_write_u8(0, 0, 0, 0x59, 0x30);
    asm.emit(&[0xB8, 0x00, 0xF0, 0x8E, 0xD8]); // mov ax, 0xF000 ; mov ds, ax
    asm.emit(&[0xC6, 0x06, 0x00, 0xF0, 0xC3]); // mov byte [ds:0xF000], 0xC3

    // 2. Enable A20 and write distinct values at 0x0000:0x0500 (0x77) and 0xFFFF:0x0510 (0x88).
    asm.out_port_u8(0x92, 0x02);
    asm.emit(&[0x31, 0xC0, 0x8E, 0xD8]); // ds = 0x0000
    asm.emit(&[0xB8, 0xFF, 0xFF, 0x8E, 0xC0]); // es = 0xFFFF
    asm.emit(&[0xC6, 0x06, 0x00, 0x05, 0x77]);
    asm.emit(&[0x26, 0xC6, 0x06, 0x10, 0x05, 0x88]);

    // 3. Program PIIX3 ELCR2 (0x4D1) = 0x0C (IRQ 10 & 11 level-triggered).
    asm.out_port_u8(0x04D1, 0x0C);

    // 4. Program PIIX4 PM PMBA=0x0600, PMIOSE=1, PM1_EN (0x0602) = 0x0100.
    asm.pci_write_u32(0, 1, 3, 0x40, 0x0000_0601);
    asm.pci_write_u8(0, 1, 3, 0x80, 0x01);
    asm.out_port_u16(0x0602, 0x0100);

    // 5. Program StdVGA VBE DISPI XRES=640 (idx 1) and YRES=480 (idx 2).
    asm.out_port_u16(0x01CE, 0x0001);
    asm.out_port_u16(0x01CF, 640);
    asm.out_port_u16(0x01CE, 0x0002);
    asm.out_port_u16(0x01CF, 480);

    // 6. Emit "PRE", then spin 2,500 iterations (~5,000 instructions) so
    //    --snapshot-at 2000 captures squarely after "PRE" and before "POST-OK".
    asm.emit_debugcon(0xE9, b"PRE");
    asm.emit(&[0xB9, 0xC4, 0x09]); // mov cx, 2500
    asm.emit(&[0x90, 0xE2, 0xFD]); // nop ; loop -3

    // 7. Post-checkpoint verification of every firmware device.
    // Check PAM0 shadow RAM (0xF000:0xF000 == 0xC3).
    asm.emit(&[0xB8, 0x00, 0xF0, 0x8E, 0xD8]); // ds = 0xF000
    asm.emit(&[0xA0, 0x00, 0xF0]);
    asm.assert_al(0xE9, 0xC3, b'P');

    // Check A20 distinctness (0x0000:0x0500 == 0x77, 0xFFFF:0x0510 == 0x88).
    asm.emit(&[0x31, 0xC0, 0x8E, 0xD8]); // ds = 0x0000
    asm.emit(&[0xA0, 0x00, 0x05]);
    asm.assert_al(0xE9, 0x77, b'A');
    asm.emit(&[0x26, 0xA0, 0x10, 0x05]);
    asm.assert_al(0xE9, 0x88, b'B');

    // Check PIIX3 ELCR2 == 0x0C.
    asm.in_port_u8(0x04D1);
    asm.assert_al(0xE9, 0x0C, b'E');

    // Check PIIX4 PM1_EN == 0x0100.
    asm.in_port_u16(0x0602);
    asm.assert_ax(0xE9, 0x0100, b'M');

    // Check StdVGA VBE DISPI XRES == 640 and YRES == 480.
    asm.out_port_u16(0x01CE, 0x0001);
    asm.in_port_u16(0x01CF);
    asm.assert_ax(0xE9, 640, b'X');
    asm.out_port_u16(0x01CE, 0x0002);
    asm.in_port_u16(0x01CF);
    asm.assert_ax(0xE9, 480, b'Y');

    asm.emit_debugcon(0xE9, b"POST-OK");
    asm.acpi_s5_poweroff();
    std::fs::write(
        &rom_path,
        build_synthetic_rom(&asm.buf, Some((0xF000, &[0x5A]))),
    )
    .unwrap();
    // Minimal PCI Option ROM image (0x55AA signature, 1 * 512 bytes).
    let mut vga_rom = vec![0u8; 512];
    vga_rom[0] = 0x55;
    vga_rom[1] = 0xAA;
    vga_rom[2] = 0x01;
    std::fs::write(&vga_rom_path, &vga_rom).unwrap();

    let src_cfg = VmConfig::from_sources(
        CliConfig {
            arch: Some(ArchKind::X86_64),
            backend: Some(BackendKind::Emulator),
            memory: Some(MemorySize(TEST_RAM_BYTES)),
            bios: Some(rom_path.clone()),
            vga_bios: Some(vga_rom_path.clone()),
            debugcon: Some(src_log.clone()),
            snapshot_at: vec![2000],
            snapshot_dir: Some(snap_dir.clone()),
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let mut src_vmm = Vmm::new(src_cfg).unwrap();
    src_vmm.run().unwrap();
    assert_eq!(std::fs::read_to_string(&src_log).unwrap(), "PREPOST-OK");

    // Locate the emitted `.rxc` checkpoint file.
    let ckpt_path = std::fs::read_dir(&snap_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.extension().and_then(|s| s.to_str()) == Some("rxc"))
        .expect("expected automatic firmware .rxc checkpoint file");

    // Remove host ROM files to prove the checkpoint is completely self-contained.
    std::fs::remove_file(&rom_path).unwrap();
    std::fs::remove_file(&vga_rom_path).unwrap();

    // Base-only Snapshot::load must reject firmware schema 4 before reading payload.
    let base_err = Snapshot::load(&ckpt_path)
        .err()
        .expect("Snapshot::load must reject firmware schema 4");
    assert!(
        base_err.to_string().contains("section schema"),
        "expected schema error from Snapshot::load, got: {base_err}"
    );

    // Load complete bundle and verify schema 4 + firmware metadata.
    let raw = std::fs::read(&ckpt_path).unwrap();
    let sec1_kind = u32::from_le_bytes(raw[20..24].try_into().unwrap());
    let sec1_schema = u32::from_le_bytes(raw[24..28].try_into().unwrap());
    assert_eq!(sec1_kind, 1);
    assert_eq!(
        sec1_schema, 4,
        "firmware checkpoint must emit config schema 4"
    );

    let bundle = SnapshotBundle::load(&ckpt_path).unwrap();
    assert!(bundle.base().config.has_pc_firmware());

    // Base-only Snapshot::save must reject firmware config.
    let reject_path = dir.path("base_reject.rxc");
    assert!(bundle.base().save(&reject_path).is_err());

    // Resume into a brand-new VMM with deleted ROM files and a fresh debugcon log.
    let resume_cfg = VmConfig::from_checkpoint_bundle(
        &bundle,
        CliConfig {
            debugcon: Some(dst_log.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    let mut resumed = Vmm::new_resume_bundle(resume_cfg, &bundle).unwrap();
    resumed.run().unwrap();

    assert_eq!(
        std::fs::read_to_string(&dst_log).unwrap(),
        "POST-OK",
        "resumed firmware VM must preserve PAM, A20, ELCR, PIIX4 PM, and StdVGA state"
    );
}

// ── Tier 2: Real SeaBIOS POST + IDE MBR boot + ACPI S5 poweroff ─────────────

fn discover_seabios_roms() -> Option<(PathBuf, PathBuf)> {
    let candidates: Vec<PathBuf> = std::env::var_os("RAX_SEABIOS_DIR")
        .into_iter()
        .map(PathBuf::from)
        .chain(std::iter::once(PathBuf::from("/usr/share/seabios")))
        .collect();
    for dir in candidates {
        let bios = dir.join("bios-256k.bin");
        let vgabios = dir.join("vgabios-stdvga.bin");
        if bios.is_file() && vgabios.is_file() {
            return Some((bios, vgabios));
        }
    }
    None
}

/// Build a 1 MiB raw MBR disk whose sector 0 (loaded at `0x7C00` by SeaBIOS INT 19h)
/// emits `"MBR-OK\n"` to port `0x402` and triggers ACPI S5 poweroff (`0x0604 = 0x2000`).
fn build_mbr_poweroff_disk() -> Vec<u8> {
    let mut disk = vec![0u8; 1024 * 1024];
    let mut asm = RmAsm::new();
    asm.emit_debugcon(0x0402, b"MBR-OK\n");
    // SeaBIOS already programmed PIIX4 PM PMBA=0x0600; trigger S5 directly.
    asm.out_port_u16(0x0604, 0x2000);
    asm.emit(&[0xFA, 0xF4, 0xEB, 0xFD]);
    disk[..asm.buf.len()].copy_from_slice(&asm.buf);
    disk[510] = 0x55;
    disk[511] = 0xAA;
    disk
}

#[test]
fn real_seabios_post_single_and_smp_vcpus() {
    let require =
        std::env::var_os("RAX_SEABIOS_REQUIRE").is_some_and(|v| v != "0" && !v.is_empty());
    let Some((bios, vgabios)) = discover_seabios_roms() else {
        if require {
            panic!(
                "RAX_SEABIOS_REQUIRE is set but bios-256k.bin + vgabios-stdvga.bin \
                 were not found in RAX_SEABIOS_DIR or /usr/share/seabios"
            );
        }
        eprintln!(
            "skipping real_seabios_post_single_and_smp_vcpus: \
             bios-256k.bin + vgabios-stdvga.bin not found"
        );
        return;
    };

    let dir = TempDir::new("seabios");
    let disk_path = dir.path("mbr.raw");
    std::fs::write(&disk_path, build_mbr_poweroff_disk()).unwrap();

    // RAX_JIT_VERIFY rolls back stores to replay regions in the interpreter,
    // which races with peer vCPU threads sharing SeaBIOS's `SMPLock` in RAM
    // (see docs/reference/environment-variables.md#rax_jit_verify). Verify
    // 1-vCPU SeaBIOS under RAX_JIT_VERIFY, and 1 + 2 vCPUs otherwise (including
    // default JIT and RAX_NO_JIT=1).
    let vcpu_counts: &[u8] = if std::env::var_os("RAX_JIT_VERIFY").is_some() {
        &[1]
    } else {
        &[1, 2]
    };

    for &vcpus in vcpu_counts {
        let log_path = dir.path(&format!("seabios-vcpus{vcpus}.log"));
        let cfg = VmConfig::from_sources(
            CliConfig {
                arch: Some(ArchKind::X86_64),
                backend: Some(BackendKind::Emulator),
                memory: Some(MemorySize(TEST_RAM_BYTES)),
                vcpus: Some(vcpus),
                bios: Some(bios.clone()),
                vga_bios: Some(vgabios.clone()),
                ide_image: Some(disk_path.clone()),
                ide_image_mode: Some(ImageAccess::ReadOnly),
                boot_order: Some("c".into()),
                no_reboot: true,
                debugcon: Some(log_path.clone()),
                debugcon_port: Some(0x0402),
                ..Default::default()
            },
            None,
        )
        .unwrap();

        let mut vmm = Vmm::new(cfg).unwrap();
        vmm.run().unwrap();

        let log = std::fs::read_to_string(&log_path).unwrap();
        assert!(
            log.contains("SeaBIOS (version"),
            "vcpus={vcpus}: missing SeaBIOS banner in debugcon log:\n{log}"
        );
        assert!(
            log.contains(&format!("Found {vcpus} cpu(s)")),
            "vcpus={vcpus}: SeaBIOS did not discover expected SMP count:\n{log}"
        );
        assert!(
            log.contains("ACPI"),
            "vcpus={vcpus}: SeaBIOS did not process fw_cfg ACPI tables:\n{log}"
        );
        assert!(
            log.contains("ata0-0"),
            "vcpus={vcpus}: SeaBIOS did not enumerate primary IDE master:\n{log}"
        );
        assert!(
            log.contains("MBR-OK"),
            "vcpus={vcpus}: SeaBIOS did not boot MBR payload to S5:\n{log}"
        );
    }
}
