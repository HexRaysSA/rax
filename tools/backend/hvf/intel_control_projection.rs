//! Guest control reads across a stopped port output and detached restore.
use super::*;

pub(super) fn run(path: &Path) {
    // MOV R11,CR0; MOV R12,CR4. Repeat after completing a stopped OUT.
    let read = [0x41, 0x0f, 0x20, 0xc3, 0x41, 0x0f, 0x20, 0xe4];
    let code = [read.as_slice(), &[0xe6, 0x80], read.as_slice()].concat();
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .unwrap();
    for (case, ne) in [false, true].into_iter().enumerate() {
        let memory = guest_memory(&code);
        let (vm, mut cpu) = machine(&memory);
        let CpuState::X86_64(mut guest) = initial() else {
            unreachable!();
        };
        guest.sregs.cr0 = (guest.sregs.cr0 & !0x20) | (u64::from(ne) << 5);
        cpu.set_state(&CpuState::X86_64(guest)).unwrap();
        assert!(matches!(
            event(cpu.as_mut()),
            VcpuExit::IoOut { port: 0x80, .. }
        ));
        let boundary = vm.checkpoint_boundary().unwrap();
        let (saved, private) = cpu.capture_checkpoint_record(&boundary, None).unwrap();
        let CpuState::X86_64(stopped) = &saved.state else {
            unreachable!();
        };
        let observed = (stopped.regs.r11, stopped.regs.r12);
        assert_eq!(observed.0 & 0x20 != 0, ne, "guest CR0.NE");
        assert_eq!(
            (stopped.sregs.cr0, stopped.sregs.cr4),
            observed,
            "saved projection"
        );
        drop(boundary);
        // State reads require acknowledgment. Check before entering the guest
        // again so these reads still refer to the original MOV instructions.
        cpu.complete_io_out().unwrap();
        let live = state(cpu.as_ref());
        assert_eq!((live.regs.r11, live.regs.r12), observed);
        assert_eq!(
            (live.sregs.cr0, live.sregs.cr4),
            observed,
            "live projection"
        );
        drop(cpu);
        drop(vm);
        drop(memory);

        let memory = guest_memory(&code);
        let (_vm, mut cpu) = machine(&memory);
        cpu.restore_checkpoint_context(&saved.state, &saved.emulator, private.as_ref())
            .unwrap();
        assert!(matches!(
            event(cpu.as_mut()),
            VcpuExit::IoOut { port: 0x80, .. }
        ));
        cpu.complete_io_out().unwrap();
        halted(cpu.as_mut(), code.len(), SEED);
        let resumed = state(cpu.as_ref());
        assert_eq!(
            (resumed.regs.r11, resumed.regs.r12),
            observed,
            "resumed guest reads"
        );
        assert_eq!(
            (resumed.sregs.cr0, resumed.sregs.cr4),
            observed,
            "resumed projection"
        );
        writeln!(
            output,
            "{{\"case\":{case},\"ne\":{ne},\"cr0\":{},\"cr4\":{},\"passed\":true}}",
            observed.0, observed.1,
        )
        .unwrap();
    }
    println!("{{\"cases\":2,\"failed\":0,\"guest_execution_performed\":true}}");
}
