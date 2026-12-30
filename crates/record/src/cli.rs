//! Command-line options for recordings, which `rax` and `rax-user` share.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};

use crate::chunk::MAX_INSTRUCTIONS;
use crate::file::Profile;
use crate::image::Image;
use crate::page::Compression;
use crate::session::{
    Feature, Filter, MIN_SIZE, Place, Plan, Range, Settings, parse_number, parse_size,
};
use crate::system::Module;

/// What the program with these options runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Guest {
    Program,
    Machine,
}

#[derive(clap::Args, Clone, Debug, Default)]
#[command(next_help_heading = "Execution recording")]
pub struct RecordArgs {
    /// Record the executed instructions in FILE, in the `.rxt` format. An
    /// existing file is replaced.
    #[arg(long, value_name = "FILE")]
    pub record: Option<PathBuf>,
    /// What to record. `coverage` stores addresses and the order of
    /// execution, `instructions` also stores the bytes of each instruction,
    /// `standard`, the default, also registers and memory accesses, and `full`
    /// also vector registers and checkpoints, which have the whole memory.
    #[arg(long, value_enum, value_name = "PROFILE", requires = "record")]
    pub record_profile: Option<Profile>,
    /// Record something in addition to the profile. The option can occur
    /// several times.
    #[arg(
        long,
        value_enum,
        value_name = "FEATURE",
        value_delimiter = ',',
        requires = "record"
    )]
    pub record_with: Vec<Feature>,
    /// Leave out something that the profile has. The option can occur several
    /// times.
    #[arg(
        long,
        value_enum,
        value_name = "FEATURE",
        value_delimiter = ',',
        requires = "record"
    )]
    pub record_without: Vec<Feature>,
    /// Record all registers again after COUNT instructions, instead of 262144.
    /// If the recording has checkpoints, the whole memory is recorded again as
    /// well, and otherwise only at the start of each recorded part.
    #[arg(long, value_name = "COUNT", value_parser = parse_interval, requires = "record")]
    pub record_checkpoint: Option<u32>,
    /// Begin to record at the instruction at ADDRESS.
    #[arg(long, value_name = "ADDRESS", value_parser = parse_number, requires = "record")]
    pub record_start: Option<u64>,
    /// Begin to record at OFFSET from the start of the program.
    #[arg(
        long,
        value_name = "OFFSET",
        value_parser = parse_number,
        requires = "record",
        conflicts_with = "record_start"
    )]
    pub record_start_offset: Option<u64>,
    /// Begin to record after COUNT instructions. A start address applies from
    /// then on.
    #[arg(long, value_name = "COUNT", value_parser = parse_number, requires = "record")]
    pub record_start_after: Option<u64>,
    /// Stop before the instruction at ADDRESS.
    #[arg(long, value_name = "ADDRESS", value_parser = parse_number, requires = "record")]
    pub record_end: Option<u64>,
    /// Stop before the instruction at OFFSET from the start of the program.
    #[arg(
        long,
        value_name = "OFFSET",
        value_parser = parse_number,
        requires = "record",
        conflicts_with = "record_end"
    )]
    pub record_end_offset: Option<u64>,
    /// Stop after COUNT recorded instructions.
    #[arg(long, value_name = "COUNT", value_parser = parse_positive, requires = "record")]
    pub record_limit: Option<u64>,
    /// Record only instructions from START to END, without END itself. With a
    /// plus sign in front of both, they are offsets from the start of the
    /// program. The option can occur several times.
    #[arg(
        long,
        value_name = "START:END",
        value_delimiter = ',',
        requires = "record"
    )]
    pub record_range: Vec<Range>,
    /// Start of the module to which offsets refer. `rax-user` uses the program
    /// by default, and `rax` the address in the file of --record-module.
    #[arg(long, value_name = "ADDRESS", value_parser = parse_number, requires = "record")]
    pub record_base: Option<u64>,
    /// Module to which offsets refer. For `rax-user`, it is the name of a file
    /// that the program loads, or its path in the guest if several modules have
    /// that name. Offsets have no meaning while it is not loaded. For `rax`, it
    /// is an ELF, PE or Mach-O file of this computer that the guest has in its
    /// memory, for example its kernel. The recording then identifies the file.
    #[arg(long, value_name = "MODULE", requires = "record")]
    pub record_module: Option<String>,
    /// Record only this virtual CPU of a machine. The option can occur several
    /// times.
    #[arg(long, value_name = "ID", value_delimiter = ',', requires = "record")]
    pub record_cpu: Vec<u64>,
    /// Record only this thread of a program. The option can occur several
    /// times.
    #[arg(long, value_name = "ID", value_delimiter = ',', requires = "record")]
    pub record_thread: Vec<u64>,
    /// Record only this process of a program. The option can occur several
    /// times.
    #[arg(long, value_name = "ID", value_delimiter = ',', requires = "record")]
    pub record_process: Vec<u32>,
    /// Record again whenever execution returns to the start address. The end
    /// address and --record-limit then apply to each of these recordings.
    #[arg(long, requires = "record")]
    pub record_repeat: bool,
    /// Stop after COUNT recordings of a repeated range.
    #[arg(
        long,
        value_name = "COUNT",
        value_parser = parse_positive,
        requires = "record_repeat"
    )]
    pub record_max_windows: Option<u64>,
    /// Stop before FILE would become larger than SIZE bytes. The suffixes K, M,
    /// G and T stand for powers of 1024.
    #[arg(long, value_name = "SIZE", value_parser = parse_limit, requires = "record")]
    pub record_max_size: Option<u64>,
    /// How much time to spend on compression.
    #[arg(long, value_enum, value_name = "LEVEL", requires = "record")]
    pub record_compression: Option<Compression>,
}

fn parse_positive(text: &str) -> Result<u64, String> {
    match parse_number(text)? {
        0 => Err("the number has to be at least 1".into()),
        number => Ok(number),
    }
}

/// Shorter intervals would make a recording much larger, and longer ones have to
/// fit in a chunk.
const INTERVALS: RangeInclusive<u32> = 1024..=MAX_INSTRUCTIONS as u32 - 1;

fn parse_interval(text: &str) -> Result<u32, String> {
    let interval = u32::try_from(parse_number(text)?).ok();
    let interval = interval.filter(|interval| INTERVALS.contains(interval));
    interval.ok_or_else(|| {
        let (first, last) = INTERVALS.into_inner();
        format!("the number has to be from {first} to {last}")
    })
}

fn parse_limit(text: &str) -> Result<u64, String> {
    match parse_size(text)? {
        size @ MIN_SIZE.. => Ok(size),
        _ => Err(format!("the size has to be at least {}K", MIN_SIZE >> 10)),
    }
}

impl RecordArgs {
    /// The recording that these options describe, if there is one.
    pub fn settings(&self, guest: Guest) -> Result<Option<Settings>, String> {
        let Some(path) = &self.record else {
            return Ok(None);
        };
        let mut with = self.record_with.iter();
        if with.any(|feature| self.record_without.contains(feature)) {
            return Err("--record-with and --record-without name the same feature".into());
        }
        let place = |address: Option<u64>, offset: Option<u64>| {
            let address = address.map(Place::Address);
            address.or(offset.map(Place::Offset))
        };
        let plan = Plan {
            start_after: self.record_start_after.unwrap_or(0),
            start: place(self.record_start, self.record_start_offset),
            end: place(self.record_end, self.record_end_offset),
            limit: self.record_limit,
            repeat: self.record_repeat,
            max_windows: self.record_max_windows,
            ranges: self.record_range.clone(),
        };
        if plan.repeat && plan.start.is_none() {
            return Err(
                "--record-repeat needs --record-start or --record-start-offset, because it \
                 waits for that address again"
                    .into(),
            );
        }
        if self.record_module.is_some() && guest == Guest::Program {
            if self.record_base.is_some() {
                return Err(
                    "--record-base and --record-module both select the module of a program; \
                     use one of them"
                        .into(),
                );
            }
            if !plan.is_relative() {
                return Err(
                    "--record-module selects the module to which offsets refer, but there is \
                     no offset; use --record-start-offset, --record-end-offset or \
                     --record-range with plus signs"
                        .into(),
                );
            }
        }
        let contexts = match guest {
            Guest::Program if !self.record_cpu.is_empty() => {
                return Err(
                    "--record-cpu selects virtual CPUs, which a program does not have; \
                     use --record-thread"
                        .into(),
                );
            }
            Guest::Machine
                if !(self.record_thread.is_empty() && self.record_process.is_empty()) =>
            {
                return Err(
                    "--record-thread and --record-process need an operating system that RAX \
                     provides; for a machine, use --record-cpu"
                        .into(),
                );
            }
            Guest::Machine
                if plan.is_relative()
                    && self.record_base.is_none()
                    && self.record_module.is_none() =>
            {
                return Err(
                    "offsets need --record-base or --record-module for a machine, because RAX \
                     does not know where the guest places its modules"
                        .into(),
                );
            }
            Guest::Program => &self.record_thread,
            Guest::Machine => &self.record_cpu,
        };
        let image = match (guest, &self.record_module) {
            (Guest::Machine, Some(path)) => Some(find_image(path, self.record_base)?),
            _ => None,
        };
        let others = Settings::new(path.clone());
        Ok(Some(Settings {
            profile: self.record_profile.unwrap_or_default(),
            with: self.record_with.clone(),
            without: self.record_without.clone(),
            chunk_instructions: self.record_checkpoint.unwrap_or(others.chunk_instructions),
            repeats_checkpoints: self.record_checkpoint.is_some(),
            plan,
            filter: Filter {
                processes: self.record_process.clone(),
                contexts: contexts.clone(),
            },
            compression: self.record_compression.unwrap_or_default(),
            max_size: self.record_max_size,
            base: image.as_ref().map(|image| image.base).or(self.record_base),
            module: self.record_module.clone().filter(|_| image.is_none()),
            image,
            ..others
        }))
    }
}

/// The image in the file at `path`, which a machine has at `base`. Without a
/// base, it is where the file says.
fn find_image(path: &str, base: Option<u64>) -> Result<Module, String> {
    let cannot = |error| format!("cannot read the module {path}: {error}");
    let file = File::open(path).map_err(cannot)?;
    let length = file.metadata().map_err(cannot)?.len();
    let read = |offset: u64, buffer: &mut [u8]| {
        let mut file = &file;
        let place = file.seek(SeekFrom::Start(offset));
        place.and_then(|_| file.read_exact(buffer)).is_ok()
    };
    let mut images = Image::find(length, &read);
    let (Some(image), None) = (images.pop(), images.pop()) else {
        return Err(format!(
            "the module {path} is not an ELF, PE or Mach-O file with one image"
        ));
    };
    let Some(base) = base.or(Some(image.preferred).filter(|base| *base != 0)) else {
        return Err(format!(
            "the module {path} begins at address 0, so it does not tell where the guest has \
             it; add --record-base, with 0 if the guest does not move it"
        ));
    };
    if base.checked_add(image.size).is_none() {
        return Err(format!(
            "the module {path} has {:#x} bytes, which do not fit at {base:#x}",
            image.size
        ));
    }
    let name = Path::new(path).file_name().unwrap_or_default();
    Ok(Module {
        number: 0,
        base,
        size: image.size,
        preferred: image.preferred,
        is_program: true,
        format: image.format,
        identity: image.identity,
        digest: image.digest,
        path: name.to_string_lossy().into_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::CHUNK_INSTRUCTIONS;
    use clap::Parser;

    #[derive(Parser, Debug)]
    struct Command {
        #[command(flatten)]
        record: RecordArgs,
    }

    fn settings(guest: Guest, options: &str) -> Result<Settings, String> {
        let arguments = ["test", "--record", "file.rxt"].into_iter();
        let command = Command::try_parse_from(arguments.chain(options.split_whitespace()));
        let command = command.map_err(|error| error.to_string())?;
        let settings = command.record.settings(guest)?;
        Ok(settings.expect("a recording was requested"))
    }

    #[test]
    fn the_definition_is_consistent() {
        use clap::CommandFactory;
        Command::command().debug_assert();
    }

    #[test]
    fn nothing_is_recorded_without_a_file() {
        let command = Command::try_parse_from(["test"]).unwrap();
        let settings = command.record.settings(Guest::Program);
        assert!(settings.unwrap().is_none());
        for option in ["--record-repeat", "--record-limit=1", "--record-range=0:1"] {
            assert!(
                Command::try_parse_from(["test", option]).is_err(),
                "{option}"
            );
        }
    }

    #[test]
    fn options_describe_the_plan() {
        let options = "--record-start-offset 0x10 --record-end 0x2000 --record-limit 5 \
            --record-start-after 7 --record-repeat --record-max-windows 3 \
            --record-range 0x1000:0x2000,+0:+8 --record-range 1:2 --record-thread 4,5 \
            --record-process 6 --record-compression archive --record-profile coverage \
            --record-max-size 3M --record-with memory,vectors --record-without bytes \
            --record-checkpoint 5000";
        let settings = settings(Guest::Program, options).unwrap();
        let ranges = ["0x1000:0x2000", "+0:+8", "1:2"];
        let plan = Plan {
            start_after: 7,
            start: Some(Place::Offset(0x10)),
            end: Some(Place::Address(0x2000)),
            limit: Some(5),
            repeat: true,
            max_windows: Some(3),
            ranges: ranges.map(|range| range.parse().unwrap()).into(),
        };
        assert_eq!(settings.plan, plan);
        let filter = Filter {
            processes: vec![6],
            contexts: vec![4, 5],
        };
        assert_eq!(settings.filter, filter);
        assert_eq!(settings.with, [Feature::Memory, Feature::Vectors]);
        assert_eq!(settings.without, [Feature::Bytes]);
        assert_eq!(settings.compression, Compression::Archive);
        assert_eq!(settings.profile, Profile::Coverage);
        assert_eq!(settings.max_size, Some(3 << 20));
        assert_eq!(settings.chunk_instructions, 5000);
        assert!(settings.repeats_checkpoints);
    }

    #[test]
    fn registers_are_recorded_again_after_a_while() {
        let settings = settings(Guest::Machine, "--record-with checkpoints").unwrap();
        assert_eq!(settings.profile, Profile::Standard);
        assert_eq!(settings.chunk_instructions, CHUNK_INSTRUCTIONS);
        assert_eq!(settings.with, [Feature::Checkpoints]);
        assert!(!settings.repeats_checkpoints);
        assert_eq!(parse_interval("1024"), Ok(1024));
        assert_eq!(parse_interval("0xffffff"), Ok(0xff_ffff));
        for text in ["1023", "0x1000000", "0x100000400", "x"] {
            assert!(parse_interval(text).is_err(), "{text}");
        }
    }

    #[test]
    fn sizes_can_have_a_unit() {
        let sizes = [
            ("65536", MIN_SIZE),
            ("0x10000", MIN_SIZE),
            ("64K", MIN_SIZE),
            ("64k", MIN_SIZE),
            ("2G", 2 << 30),
            ("1T", 1 << 40),
        ];
        for (text, size) in sizes {
            assert_eq!(parse_limit(text), Ok(size), "{text}");
        }
        for text in [
            "65535",
            "63K",
            "0",
            "K",
            "1P",
            "1KB",
            "-1M",
            "17000000T",
            "",
        ] {
            assert!(parse_limit(text).is_err(), "{text}");
        }
    }

    #[test]
    fn contradictions_are_rejected() {
        let reject = |guest, options: &str, reason: &str| {
            let error = settings(guest, options).unwrap_err();
            assert!(error.contains(reason), "{options}: {error}");
        };
        let (program, machine) = (Guest::Program, Guest::Machine);
        reject(program, "--record-cpu 0", "--record-thread");
        reject(machine, "--record-thread 1", "--record-cpu");
        reject(machine, "--record-process 1", "--record-cpu");
        reject(machine, "--record-start-offset 0", "--record-base");
        reject(machine, "--record-range +0:+1", "--record-base");
        let options = "--record-module x.so --record-start-offset 0";
        assert_eq!(
            settings(program, options).unwrap().module.as_deref(),
            Some("x.so")
        );
        reject(
            program,
            &format!("{options} --record-base 1"),
            "one of them",
        );
        reject(program, "--record-module x.so", "no offset");
        reject(machine, "--record-module /nowhere/x.so", "cannot read");
        reject(program, "--record-repeat", "--record-start");
        reject(program, "--record-max-windows 1", "--record-repeat");
        reject(program, "--record-limit 0", "at least 1");
        reject(
            program,
            "--record-start 1 --record-start-offset 1",
            "cannot be used",
        );
        reject(
            program,
            "--record-end 1 --record-end-offset 1",
            "cannot be used",
        );
        reject(program, "--record-range 5:5", "empty");
        let accepted = settings(
            machine,
            "--record-start-offset 0 --record-base 0x1000 --record-cpu 1",
        );
        assert_eq!(accepted.unwrap().base, Some(0x1000));
    }
}
