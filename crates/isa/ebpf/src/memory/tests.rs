use crate::{EbpfCpu, EbpfExit, EbpfMemFault, EbpfMemory};
use vm_memory::{GuestAddress, GuestMemoryMmap};

#[test]
fn owned_and_borrowed_ram_share_program_bytes() {
    let mut ram = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 4096)]).unwrap();
    let program = [
        0xb7, 0, 0, 0, 42, 0, 0, 0, // mov64 r0, 42
        0x95, 0, 0, 0, 0, 0, 0, 0, // exit
    ];

    ram.write_bytes(0, &program).unwrap();
    let mut cpu = EbpfCpu::rfc9669();
    assert_eq!(cpu.run(&mut &ram), EbpfExit::Exit { r0: 42 });

    (&ram).write_bytes(4, &[17]).unwrap();
    let mut cpu = EbpfCpu::rfc9669();
    assert_eq!(cpu.run(&mut ram), EbpfExit::Exit { r0: 17 });
}

#[test]
fn unmapped_access_preserves_address_width_and_direction() {
    let mut ram = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 4096)]).unwrap();
    let fault = EbpfMemFault {
        addr: 4096,
        size: 8,
        write: false,
    };

    assert_eq!(ram.read_bytes(4096, &mut [0; 8]), Err(fault));
    assert_eq!(
        (&ram).write_bytes(4096, &[0; 8]),
        Err(EbpfMemFault {
            write: true,
            ..fault
        })
    );
}
