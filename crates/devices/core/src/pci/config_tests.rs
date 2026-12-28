use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

fn make_addr(bus: u8, dev: u8, func: u8, reg: u8) -> u32 {
    CONFIG_ADDRESS_ENABLE
        | (u32::from(bus) << 16)
        | (u32::from(dev & 0x1F) << 11)
        | (u32::from(func & 0x07) << 8)
        | u32::from(reg & 0xFC)
}

#[test]
fn header_write_masks_protect_ids_and_preserve_mchbar() {
    let mut pci = PciStub::new();
    // Attempt to overwrite Vendor/Device ID at 00:00.0 offset 0x00.
    pci.write_config_port(0xCF8, &make_addr(0, 0, 0, 0x00).to_le_bytes());
    pci.write_config_port(0xCFC, &0x0000_0000u32.to_le_bytes());
    let mut id = [0u8; 4];
    pci.read_config_port(0xCFC, &mut id);
    assert_eq!(u32::from_le_bytes(id), 0x1237_8086);

    // Attempt to overwrite Class Code (0x08) and Header Type (0x0E).
    pci.write_config_port(0xCF8, &make_addr(0, 0, 0, 0x08).to_le_bytes());
    pci.write_config_port(0xCFC, &0xFFFF_FFFFu32.to_le_bytes());
    pci.read_config_port(0xCFC, &mut id);
    assert_eq!(u32::from_le_bytes(id), 0x0600_0000);

    // Unimplemented BARs (0x10..0x27) and absent Expansion ROM BAR (0x30) stay RO zero.
    for off in [0x10u8, 0x14, 0x18, 0x1C, 0x20, 0x24, 0x30] {
        pci.write_config_port(0xCF8, &make_addr(0, 0, 0, off).to_le_bytes());
        pci.write_config_port(0xCFC, &0xFFFF_FFFFu32.to_le_bytes());
        pci.read_config_port(0xCFC, &mut id);
        assert_eq!(
            u32::from_le_bytes(id),
            0,
            "unimplemented BAR/ROM at {off:#x}"
        );
    }

    // MCHBAR at 0x48..0x4F supports byte-wise writes via 0xCFC..0xCFF.
    pci.write_config_port(0xCF8, &make_addr(0, 0, 0, 0x48).to_le_bytes());
    pci.write_config_port(0xCFC, &[0x01]);
    pci.write_config_port(0xCFD, &[0x80]);
    pci.write_config_port(0xCFE, &[0xD0]);
    pci.write_config_port(0xCFF, &[0xFE]);
    pci.read_config_port(0xCFC, &mut id);
    assert_eq!(u32::from_le_bytes(id), 0xFED0_8001);
}

#[test]
fn expansion_rom_bar_probing_decoding_and_checkpoint_v2() {
    let mut rom_bytes = vec![0u8; 39_424];
    rom_bytes[0] = 0x55;
    rom_bytes[1] = 0xAA;
    rom_bytes[39_423] = 0x42;

    let mut pci = PciStub::new();
    let vga =
        ConfigSpace::device(0x1234, 0x1111, 0x03_00_00, 0x00).with_rom_bar(Arc::new(rom_bytes));
    pci.add_function(0, 2, 0, vga);

    // Size probe on 0x30 returns 64 KiB mask (0xFFFF_0000).
    pci.write_config_port(0xCF8, &make_addr(0, 2, 0, 0x30).to_le_bytes());
    pci.write_config_port(0xCFC, &0xFFFF_FFFEu32.to_le_bytes());
    let mut out = [0u8; 4];
    pci.read_config_port(0xCFC, &mut out);
    assert_eq!(u32::from_le_bytes(out), 0xFFFF_0000);

    // Program ROM BAR at 0xFEBC_0001 with COMMAND.MEM=1.
    pci.write_config_port(0xCFC, &0xFEBC_0001u32.to_le_bytes());
    pci.write_config_port(0xCF8, &make_addr(0, 2, 0, 0x04).to_le_bytes());
    pci.write_config_port(0xCFC, &0x0002u16.to_le_bytes());

    let mut header = [0u8; 2];
    assert!(pci.mmio_read(0xFEBC_0000, &mut header));
    assert_eq!(header, [0x55, 0xAA]);
    let mut tail = [0u8; 2];
    assert!(pci.mmio_read(0xFEBC_0000 + 39_423, &mut tail));
    assert_eq!(tail, [0x42, 0x00]); // padded with 0 past image end
    // Writes to ROM BAR are swallowed without mutating ROM.
    assert!(pci.mmio_write(0xFEBC_0000, &[0x00, 0x00]));
    assert!(pci.mmio_read(0xFEBC_0000, &mut header));
    assert_eq!(header, [0x55, 0xAA]);

    // RAXPCI02 checkpoint roundtrip preserves ROM BAR state.
    let ckpt = pci.checkpoint().unwrap();
    assert_eq!(&ckpt.state[..8], b"RAXPCI02");
    pci.reset_for_hard_reset();
    assert!(!pci.mmio_read(0xFEBC_0000, &mut header));
    pci.restore_checkpoint(ckpt).unwrap();
    assert!(pci.mmio_read(0xFEBC_0000, &mut header));
    assert_eq!(header, [0x55, 0xAA]);
}

#[test]
fn atomic_config_write_invokes_hook_once() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_ref = calls.clone();
    let mut pci = PciStub::new();
    pci.set_config_write_hook(0, 0, 0, move |offset, bytes| {
        assert_eq!(offset, 0x58);
        assert_eq!(bytes[0x59], 0x30);
        calls_ref.fetch_add(1, Ordering::Relaxed);
    });
    pci.write_config_port(0xCF8, &make_addr(0, 0, 0, 0x58).to_le_bytes());
    pci.write_config_port(0xCFC, &0x0000_3000u32.to_le_bytes());
    assert_eq!(calls.load(Ordering::Relaxed), 1);
}
