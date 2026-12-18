//! Experimental ARM926 handoff runner. See docs/development/gt-b2710.md.
use clap::Parser;
use rax::devices::{
    block::{BlockBackend, Qcow2},
    onenand::Medium,
};
use rax::error::{Error, Result};
use rax::host::board::{Command, Host};
use rax::machine::gt_b2710::Machine;
use rax::vm::snapshot::SnapshotBundle;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    manifest: PathBuf,
    #[arg(long)]
    factory: PathBuf,
    #[arg(long)]
    overlay: PathBuf,
    #[arg(long)]
    socket: Option<PathBuf>,
    #[arg(long)]
    battery_mv: Option<u16>,
    #[arg(long)]
    accessory: Option<String>,
    /// New directory for a stopped VM bundle and its raw disk generation.
    #[arg(long)]
    checkpoint: Option<PathBuf>,
    /// Bound execution for bring-up and diagnostics.
    #[arg(long)]
    turns: Option<u64>,
}

fn medium(overlay: &Path, backing: &Path, create: bool) -> Result<Medium> {
    let image = if create {
        Qcow2::create(overlay, backing)?
    } else {
        Qcow2::open(overlay, backing)?
    };
    Ok(Arc::new(Mutex::new(Box::new(image))))
}
fn main() -> Result<()> {
    let args = Args::parse();
    let host = Host::default();
    let mut disk = medium(&args.overlay, &args.factory, !args.overlay.try_exists()?)?;
    let mut machine = Machine::open(&args.manifest, disk.clone(), host.clone())?;
    let mut vm = machine.boot()?;
    #[cfg(unix)]
    let _server = args
        .socket
        .as_ref()
        .map(|path| rax::host::board::Server::bind(path, host.clone()))
        .transpose()?;
    #[cfg(not(unix))]
    if args.socket.is_some() {
        return Err(Error::InvalidConfig("board IPC requires Unix".into()));
    }
    let configure = |vm: &mut rax::vm::Vmm| -> Result<()> {
        if let Some(mv) = args.battery_mv {
            vm.arm926_input(Command::Battery { mv })?;
        }
        if let Some(name) = &args.accessory {
            vm.arm926_input(Command::Accessory { name: name.clone() })?;
        }
        Ok(())
    };
    configure(&mut vm)?;
    let mut turns = 0u64;
    let mut branch = 0u64;
    while args.turns.is_none_or(|limit| turns < limit) {
        let running = host.turn(&mut vm, |vm, command| {
            match command {
                Command::Reset => {
                    let mut candidate = machine.boot()?;
                    configure(&mut candidate)?;
                    *vm = candidate;
                }
                Command::Checkpoint | Command::Restore => {
                    let dir = args.checkpoint.as_ref().ok_or_else(|| {
                        Error::InvalidConfig("missing --checkpoint directory".into())
                    })?;
                    let raw = dir.join("generation.raw");
                    let bundle = dir.join("machine.rxc");
                    if command == Command::Checkpoint {
                        std::fs::create_dir(dir)?;
                        disk.lock()
                            .map_err(|_| Error::Emulator("disk poisoned".into()))?
                            .snapshot(&raw)?;
                        vm.take_snapshot_bundle(vm.retired_units())?.save(bundle)?;
                    } else {
                        let snapshot = SnapshotBundle::load(bundle)?;
                        let path = loop {
                            branch += 1;
                            let path = dir.join(format!("resume-{branch}.qcow2"));
                            if !path.try_exists()? {
                                break path;
                            }
                        };
                        let new_disk = medium(&path, &raw, true)?;
                        let new_machine =
                            Machine::open(&args.manifest, new_disk.clone(), host.clone())?;
                        let mut candidate = new_machine.boot()?;
                        candidate.restore_snapshot_bundle(&snapshot)?;
                        *vm = candidate;
                        machine = new_machine;
                        disk = new_disk;
                        eprintln!("Restored to {}", path.display());
                    }
                }
                _ => return Err(Error::InvalidConfig("unknown lifecycle event".into())),
            }
            Ok(())
        })?;
        if args.socket.is_none() {
            let bytes = host.console();
            if !bytes.is_empty() {
                std::io::stdout().write_all(&bytes)?;
            }
        }
        if !running {
            break;
        }
        if host.paused() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        } else {
            turns += 1;
        }
    }
    disk.lock()
        .map_err(|_| Error::Emulator("disk poisoned".into()))?
        .flush()?;
    if let rax::vm::vcpu::CpuState::Aarch32(cpu) = &vm.capture_cpu_states()?[0].state {
        eprintln!(
            "gt-b2710 retired={} PC={:#010x} R0={:#010x}",
            vm.retired_units(),
            cpu.regs.pc,
            cpu.regs.r[0]
        );
    }
    Ok(())
}
