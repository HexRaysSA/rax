//! Compiled programs and the parameters they were compiled for.

use rax_model_ebpf::EbpfConfig;
use rax_model_ebpf::platform::EbpfPlatform;
use rax_smir::abi::ebpf::{CALL_TABLE_ENTRIES, EbpfCallTarget, EbpfNativeEntry};
use rax_smir::hash::{FastHashMap, FastHashSet};
use rax_smir::ir::SmirFunction;
use rax_smir::ir::types::SourceArch;
use rax_smir::lift::LiftContext;
use rax_smir::lift::ebpf::EbpfLifter;
use rax_smir::lower::cross::ebpf::{
    EbpfFrameWindow, EbpfLowerOptions, EbpfMemoryModel, EbpfSite, lower_for_host,
};
use rax_smir::runtime::executable_memory::ExecutableMemory;

use super::EbpfJitStats;
use super::program::{CompiledProgram, ProgramReader};
use super::watch::overlaps;
use crate::cpu::EbpfCpu;
use crate::memory::{EbpfMemory, MemoryView};

/// SMIR operations after which a compilation stops adding callees. They
/// compile on their first call, so a large program pays only for what runs.
const UNIT_OPERATIONS: usize = 1 << 16;

/// Compilations kept before the cache starts over. Only programs that keep
/// computing new register-call targets reach it.
const MAX_UNITS: usize = 4096;

/// Longest interpretation before a program that keeps rewriting itself is
/// compiled again, and the one that follows a rejection, in instructions.
const MAX_WARM_UP: u64 = 1 << 20;

/// What the generated code depends on besides the program bytes.
#[derive(Debug)]
struct Environment {
    config: EbpfConfig,
    names: Names,
    memory: EbpfMemoryModel,
    window: Option<EbpfFrameWindow>,
}

/// Whether a call can reach both a handler and a registered function.
fn resolves_twice(config: &EbpfConfig) -> bool {
    config
        .dialect
        .sbpf_version()
        .is_some_and(|version| !version.static_syscalls())
}

/// What the keys of calls name.
#[derive(Debug)]
struct Names {
    versions: (u64, Option<u64>),
    functions: FastHashMap<u32, u64>,
    /// Handler keys that also name functions in V0-V2.
    syscalls: FastHashSet<u32>,
}

impl Names {
    fn of(cpu: &EbpfCpu) -> Self {
        let functions = cpu.function_registry.iter();
        let syscalls = cpu.syscall_handlers.iter();
        Self {
            versions: Self::versions(cpu),
            functions: functions.map(|(key, &target)| (key, target)).collect(),
            syscalls: syscalls
                .filter(|_| resolves_twice(&cpu.config))
                .map(|(key, _)| key)
                .collect(),
        }
    }

    #[inline]
    fn versions(cpu: &EbpfCpu) -> (u64, Option<u64>) {
        let syscalls = resolves_twice(&cpu.config).then(|| cpu.syscall_handlers.version());
        (cpu.function_registry.version(), syscalls)
    }

    /// Whether `cpu` uses the same names.
    #[inline]
    fn match_cpu(&mut self, cpu: &EbpfCpu) -> bool {
        self.versions == Self::versions(cpu) || self.match_entries(cpu)
    }

    /// Compare the names one by one. A new CPU with the same names has other
    /// versions, which are kept for the next time.
    fn match_entries(&mut self, cpu: &EbpfCpu) -> bool {
        let versions = Self::versions(cpu);
        let (functions, syscalls) = (&cpu.function_registry, &cpu.syscall_handlers);
        let same = self.functions.len() == functions.len()
            && functions
                .iter()
                .all(|(key, target)| self.functions.get(&key) == Some(target))
            && (!resolves_twice(&cpu.config)
                || self.syscalls.len() == syscalls.len()
                    && syscalls.iter().all(|(key, _)| self.syscalls.contains(&key)));
        if same {
            self.versions = versions;
        }
        same
    }
}

impl Environment {
    fn new(cpu: &EbpfCpu, memory: EbpfMemoryModel, window: Option<EbpfFrameWindow>) -> Self {
        Self {
            config: cpu.config.clone(),
            names: Names::of(cpu),
            memory,
            window,
        }
    }

    fn lifter(&self) -> EbpfLifter {
        let mut lifter = EbpfLifter::new(self.config.dialect, self.config.endian);
        lifter.platform = self.config.platform.clone();
        for (&key, &target) in &self.names.functions {
            lifter.register_function(key, target);
        }
        for &key in &self.names.syscalls {
            lifter.register_syscall(key);
        }
        lifter
    }

    fn matches(&mut self, cpu: &EbpfCpu) -> bool {
        // The limits on instructions and calls are state of an activation.
        let (ours, theirs) = (&self.config, &cpu.config);
        ours.dialect == theirs.dialect
            && ours.endian == theirs.endian
            && ours.stack_frame_size == theirs.stack_frame_size
            && ours.enable_stack_frame_gaps == theirs.enable_stack_frame_gaps
            && ours.text_range == theirs.text_range
            && same_objects(&ours.platform, &theirs.platform)
            && self.names.match_cpu(cpu)
    }
}

/// Whether both platforms bind the same maps and variables. Most programs
/// have none, and every run asks.
fn same_objects(ours: &EbpfPlatform, theirs: &EbpfPlatform) -> bool {
    let binds_nothing = |platform: &EbpfPlatform| {
        platform.maps_by_fd.is_empty()
            && platform.maps_by_idx.is_empty()
            && platform.variables.is_empty()
    };
    binds_nothing(ours) && binds_nothing(theirs) || ours == theirs
}

/// Native code of one compilation.
struct Unit {
    memory: ExecutableMemory,
    entry: u32,
}

/// A point at which native execution can start.
#[derive(Clone, Copy, Debug)]
pub(super) struct Entry {
    unit: u32,
    offset: u32,
}

/// Everything needed to enter native code.
pub(super) struct Activation<'a> {
    pub enter: EbpfNativeEntry,
    pub target: *const u8,
    pub sites: &'a [EbpfSite],
    pub call_table: *const EbpfCallTarget,
}

/// Code for one way of reaching the stack frame.
struct Variant {
    units: Vec<Unit>,
    /// Sites of all units. Code of one unit can leave from another one, so
    /// the numbers in the code count over all of them.
    sites: Vec<EbpfSite>,
    /// Guest ranges of the compiled instructions.
    ranges: Vec<(u64, u64)>,
    /// Guest address of every compiled block.
    blocks: FastHashMap<u64, Entry>,
    /// Block of the last activation. Runs of a program start with the same.
    recent: Option<(u64, Entry)>,
    /// Native call targets by guest address.
    functions: FastHashMap<u64, u64>,
    call_table: Box<[EbpfCallTarget; CALL_TABLE_ENTRIES]>,
    /// Addresses that do not compile.
    rejected: FastHashSet<u64>,
}

impl Default for Variant {
    fn default() -> Self {
        Self {
            units: Vec::new(),
            sites: Vec::new(),
            ranges: Vec::new(),
            blocks: FastHashMap::default(),
            recent: None,
            functions: FastHashMap::default(),
            call_table: Box::new([EbpfCallTarget::VACANT; CALL_TABLE_ENTRIES]),
            rejected: FastHashSet::default(),
        }
    }
}

impl Variant {
    fn clear(&mut self) {
        self.units.clear();
        self.sites.clear();
        self.ranges.clear();
        self.blocks.clear();
        self.recent = None;
        self.functions.clear();
        self.call_table.fill(EbpfCallTarget::VACANT);
        self.rejected.clear();
    }

    fn publish(&mut self, guest_pc: u64) {
        if let Some(&native) = self.functions.get(&guest_pc) {
            self.call_table[EbpfCallTarget::index(guest_pc)] = EbpfCallTarget { guest_pc, native };
        }
    }
}

/// Native code of the current program.
#[derive(Default)]
pub(super) struct CodeCache {
    environment: Option<Environment>,
    program: CompiledProgram,
    /// Code without and with a frame window.
    variants: [Variant; 2],
    /// Interpreted instructions still to come before the next compilation.
    cold: u64,
    warm_up: u64,
    /// Whether to use the single-instruction atomics of an AArch64 host.
    pub(super) large_system_extensions: bool,
    /// Fail every compilation, as a host without executable memory does.
    #[cfg(test)]
    pub(super) reject: bool,
}

impl CodeCache {
    pub fn new(warm_up: u64) -> Self {
        Self {
            cold: warm_up,
            warm_up,
            large_system_extensions: has_large_system_extensions(),
            ..Self::default()
        }
    }

    /// Whether the code was compiled for the configuration and the names of
    /// `cpu`. The frame window depends on nothing else but the memory.
    pub fn serves(&mut self, cpu: &EbpfCpu) -> bool {
        self.environment
            .as_mut()
            .is_some_and(|environment| environment.matches(cpu))
    }

    /// Drop the code unless it was compiled for these parameters.
    pub fn prepare(
        &mut self,
        cpu: &EbpfCpu,
        memory: EbpfMemoryModel,
        window: Option<EbpfFrameWindow>,
    ) {
        let current = self.environment.as_mut().is_some_and(|environment| {
            environment.memory == memory && environment.window == window && environment.matches(cpu)
        });
        if !current {
            self.clear();
            self.environment = Some(Environment::new(cpu, memory, window));
            self.cold = self.warm_up;
        }
    }

    fn clear(&mut self) {
        self.program.clear();
        self.variants.iter_mut().for_each(Variant::clear);
    }

    /// Drop the code when `memory`, which `view` describes, no longer holds
    /// the program it was compiled from.
    pub fn revalidate(
        &mut self,
        view: &MemoryView,
        memory: &mut dyn EbpfMemory,
        stats: &mut EbpfJitStats,
    ) {
        if self.program.matches(view, memory) {
            return;
        }
        self.clear();
        stats.invalidations += 1;
        self.warm_up = (self.warm_up * 2).min(MAX_WARM_UP);
        self.cold = self.warm_up;
    }

    pub fn program(&self) -> &CompiledProgram {
        &self.program
    }

    pub fn window(&self) -> Option<EbpfFrameWindow> {
        self.environment.as_ref()?.window
    }

    /// Instructions to interpret before native code runs or compiles again.
    pub fn cold(&self) -> u64 {
        self.cold
    }

    /// Account for interpreted instructions.
    pub fn interpreted(&mut self, instructions: u64) {
        self.cold = self.cold.saturating_sub(instructions);
    }

    pub fn block(&mut self, pc: u64, windowed: bool) -> Option<Entry> {
        let variant = &mut self.variants[usize::from(windowed)];
        if let Some((recent, entry)) = variant.recent
            && recent == pc
        {
            return Some(entry);
        }
        let entry = *variant.blocks.get(&pc)?;
        variant.recent = Some((pc, entry));
        Some(entry)
    }

    /// Whether a compilation at `pc` is missing: of the function for a call,
    /// otherwise of the block. An address inside a compiled block is not, as
    /// the interpreter soon reaches the next block.
    pub fn lacks(&self, pc: u64, windowed: bool, called: bool) -> bool {
        let variant = &self.variants[usize::from(windowed)];
        let known = if called {
            variant.functions.contains_key(&pc)
        } else {
            overlaps(&variant.ranges, pc, 1)
        };
        !known && !variant.rejected.contains(&pc)
    }

    /// Let register calls and calls between compilations find the function
    /// at `pc`.
    pub fn publish_function(&mut self, pc: u64, windowed: bool) {
        self.variants[usize::from(windowed)].publish(pc);
    }

    /// Compile the code reachable from `pc`.
    pub fn compile(
        &mut self,
        pc: u64,
        windowed: bool,
        memory: &mut dyn EbpfMemory,
        stats: &mut EbpfJitStats,
    ) {
        if self.variants[usize::from(windowed)].units.len() >= MAX_UNITS {
            self.clear();
        }
        if self.try_compile(pc, windowed, memory, stats).is_none() {
            self.variants[usize::from(windowed)].rejected.insert(pc);
            stats.rejections += 1;
            // Another attempt at the next instruction would lift most of the
            // same code again.
            self.cold = MAX_WARM_UP;
        }
    }

    fn try_compile(
        &mut self,
        pc: u64,
        windowed: bool,
        memory: &mut dyn EbpfMemory,
        stats: &mut EbpfJitStats,
    ) -> Option<()> {
        #[cfg(test)]
        if self.reject {
            return None;
        }
        let environment = self.environment.as_ref()?;
        let variant = &mut self.variants[usize::from(windowed)];
        let reader = ProgramReader::new(memory, environment.config.text_range);
        let mut context = LiftContext::new(SourceArch::Ebpf);
        let mut counted = 0;
        let mut operations = 0;
        let mut admit = |callee: u64, functions: &[SmirFunction]| {
            let blocks = functions[counted..]
                .iter()
                .flat_map(|function| &function.blocks);
            operations += blocks.map(|block| block.ops.len()).sum::<usize>();
            counted = functions.len();
            operations < UNIT_OPERATIONS && !variant.functions.contains_key(&callee)
        };
        let functions = environment
            .lifter()
            .lift_program_part(pc, &reader, &mut context, &mut admit)
            .ok()?;
        let options = EbpfLowerOptions {
            config: &environment.config,
            memory: environment.memory,
            window: environment.window.filter(|_| windowed),
            first_site: u32::try_from(variant.sites.len()).ok()?,
            large_system_extensions: self.large_system_extensions,
        };
        let native = lower_for_host(&functions, &options).ok()?;
        let unit = variant.units.len() as u32;
        let executable = ExecutableMemory::new(&native.code).ok()?;

        stats.compilations += 1;
        stats.native_bytes += native.code.len() as u64;
        self.program.extend(&reader, &native.instruction_ranges);
        for (block, offset) in native.blocks {
            variant
                .blocks
                .entry(block)
                .or_insert(Entry { unit, offset });
        }
        for (function, offset) in native.functions {
            let native = executable.as_ptr() as u64 + u64::from(offset);
            variant.functions.entry(function).or_insert(native);
            variant.publish(function);
        }
        variant.sites.extend(native.sites);
        variant.ranges.extend(native.instruction_ranges);
        merge_ranges(&mut variant.ranges);
        variant.units.push(Unit {
            memory: executable,
            entry: native.entry,
        });
        Some(())
    }

    /// Host addresses for entering native code at `entry`.
    pub fn activation(&self, entry: Entry, windowed: bool) -> Activation<'_> {
        let variant = &self.variants[usize::from(windowed)];
        let unit = &variant.units[entry.unit as usize];
        let base = unit.memory.as_ptr();
        // SAFETY: the lowerer returned both offsets for this code, whose
        // mapping `unit` keeps alive, and emitted the entry function with
        // this signature.
        let (enter, target) = unsafe {
            let enter = base.add(unit.entry as usize);
            (
                std::mem::transmute::<*const u8, EbpfNativeEntry>(enter),
                base.add(entry.offset as usize),
            )
        };
        Activation {
            enter,
            target,
            sites: &variant.sites,
            call_table: variant.call_table.as_ptr(),
        }
    }
}

/// Sort `ranges` and join those that touch or overlap.
fn merge_ranges(ranges: &mut Vec<(u64, u64)>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, previous| {
        let joins = next.0 <= previous.1;
        if joins {
            previous.1 = previous.1.max(next.1);
        }
        joins
    });
}

#[cfg(target_arch = "aarch64")]
fn has_large_system_extensions() -> bool {
    std::arch::is_aarch64_feature_detected!("lse")
}

#[cfg(not(target_arch = "aarch64"))]
fn has_large_system_extensions() -> bool {
    false
}
