//! A driver for the NVMe controller of the PC, whose commands run on the I/O
//! workers of the VM.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rax_devices::pci::PciStub;
use rax_devices::storage::io_pool::AsyncIoPool;
use rax_devices::storage::nvme::{REG_ACQ, REG_AQA, REG_ASQ, REG_CC};
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use super::super::*;
use crate::config::{ImageAccess, ImageAttachment, StorageConfig};

const REGISTERS: u64 = PCI_MMIO_AP_BASE + 0x10_0000;
const DOORBELLS: u64 = REGISTERS + 0x1000;
const ENTRIES: u32 = 64;
/// The admin queues, and the queues for commands with their ID of 1.
const ADMIN_SQ: u64 = 0x2_0000;
const ADMIN_CQ: u64 = 0x2_1000;
const IO_SQ: u64 = 0x2_2000;
const IO_CQ: u64 = 0x2_3000;

pub(super) const BLOCK: usize = 512;

/// A disk image that is removed again.
struct Image(PathBuf);

impl Image {
    fn new(bytes: &[u8]) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let name = format!("rax-device-code-{}-{id}.raw", std::process::id());
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, bytes).unwrap();
        Image(path)
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

pub(super) struct Drive {
    bridge: Arc<Mutex<PciStub>>,
    memory: Arc<GuestMemoryMmap>,
    /// Commands submitted to the I/O queue.
    commands: u32,
    _devices: PciDevices,
    _workers: AsyncIoPool,
    _image: Image,
}

impl Drive {
    pub(super) fn new(memory: &Arc<GuestMemoryMmap>, bytes: &[u8]) -> Self {
        let image = Image::new(bytes);
        let attachment =
            ImageAttachment::capture(&image.0, ImageAccess::ReadOnly, bytes.len() as u64);
        let storage = StorageConfig {
            nvme: Some(attachment.unwrap()),
            ahci: None,
        };
        let bridge = Arc::new(Mutex::new(PciStub::new()));
        let devices = PciDevices::attach(&bridge, memory.clone(), &storage).unwrap();
        let workers = AsyncIoPool::new(1).unwrap();
        devices.attach_runtime_services(workers.handle(), None);
        let mut drive = Drive {
            bridge,
            memory: memory.clone(),
            commands: 0,
            _devices: devices,
            _workers: workers,
            _image: image,
        };
        let size = ENTRIES - 1;
        drive.set(REGISTERS + REG_AQA, size | size << 16);
        drive.set(REGISTERS + REG_ASQ, ADMIN_SQ as u32);
        drive.set(REGISTERS + REG_ACQ, ADMIN_CQ as u32);
        drive.set(REGISTERS + REG_CC, 0x0046_0001);
        // Create the completion queue, and the submission queue that uses it.
        for (slot, opcode, queue, flags) in [(0, 5, IO_CQ, 1), (1, 1, IO_SQ, 0x1_0001)] {
            let command = [(24, queue as u32), (40, size << 16 | 1), (44, flags)];
            drive.put(ADMIN_SQ + 64 * u64::from(slot), opcode, &command);
            drive.set(DOORBELLS, slot + 1);
            drive.wait(ADMIN_CQ, slot);
        }
        drive
    }

    fn set(&mut self, register: u64, value: u32) {
        let mut bridge = self.bridge.lock().unwrap();
        assert!(bridge.mmio_write(register, &value.to_le_bytes()));
    }

    /// Writes a command with some of its dwords.
    fn put(&self, address: u64, opcode: u8, dwords: &[(usize, u32)]) {
        let mut command = [0; 64];
        command[0] = opcode;
        for &(offset, value) in dwords {
            command[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        self.memory
            .write_slice(&command, GuestAddress(address))
            .unwrap();
    }

    /// Waits for the completion of the command with the number `index`.
    fn wait(&self, queue: u64, index: u32) {
        let entry = queue + u64::from(index % ENTRIES) * 16;
        // The phase of the entries changes with each pass through the queue.
        let phase = (index / ENTRIES + 1) as u16 & 1;
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            let status: u16 = self.memory.read_obj(GuestAddress(entry + 14)).unwrap();
            if status & 1 == phase {
                assert_eq!(status >> 1, 0, "command {index} failed");
                return;
            }
            assert!(Instant::now() < deadline, "command {index} did not end");
            std::thread::yield_now();
        }
    }

    /// Reads `blocks` blocks from `first` to guest RAM at `address`.
    pub(super) fn read(&mut self, first: usize, blocks: usize, address: u64) {
        let index = self.commands;
        self.commands += 1;
        let command = [
            (4, 1),
            (24, address as u32),
            (40, first as u32),
            (48, blocks as u32 - 1),
        ];
        self.put(IO_SQ + u64::from(index % ENTRIES) * 64, 2, &command);
        self.set(DOORBELLS + 8, (index + 1) % ENTRIES);
        self.wait(IO_CQ, index);
        self.set(DOORBELLS + 12, (index + 1) % ENTRIES);
    }
}
