//! Checkpoint capture, restore and the triggers that write files.
//!
//! `base` captures the CPU 0 and legacy device record, `capture` the complete
//! bundle. `restore` validates and stages either one, and `publication` commits
//! RAM and native state or rolls both back. `io` settles interrupted device
//! accesses. Portable records and their encoding belong to `crate::snapshot`.
use super::*;

mod base;
mod capture;
mod io;
mod publication;
mod restore;

/// Set by the SIGUSR1 handler to request a checkpoint from the run loop. This is
/// the non-keyboard "event" trigger: `kill -USR1 <pid>` dumps a checkpoint to
/// the configured `--snapshot-out` path, the same as the `Ctrl-A s` hotkey.
pub(super) static CHECKPOINT_SIGNAL: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(unix)]
pub(super) extern "C" fn sigusr1_handler(_sig: libc::c_int) {
    CHECKPOINT_SIGNAL.store(true, std::sync::atomic::Ordering::SeqCst);
}

impl Vmm {
    /// Write a checkpoint to the configured `--snapshot-out` path (default
    /// `./checkpoint.rxc`). Invoked from the `Ctrl-A s` console hotkey and the
    /// SIGUSR1 signal. The machine is effectively paused while this runs because
    /// the run loop is single-threaded — the vCPU is not executing during the
    /// poll phase where this is called.
    pub fn console_checkpoint(&mut self) {
        let insn = self.coordinator.retired;
        let path = self.snapshot_out.clone();
        info!(path = %path.display(), insn = insn, "checkpoint requested");
        match self.take_snapshot_bundle(insn) {
            Ok(snapshot) => match snapshot.save(&path) {
                Ok(()) => {
                    // \r\n so the message renders cleanly in raw terminal mode.
                    eprint!("\r\n[rax] checkpoint written: {}\r\n", path.display());
                    info!(summary = %snapshot.base().summary(), "checkpoint written");
                    self.mark_snapshot();
                }
                Err(e) => eprint!("\r\n[rax] checkpoint save failed: {}\r\n", e),
            },
            Err(e) => eprint!("\r\n[rax] checkpoint capture failed: {}\r\n", e),
        }
    }

    /// Earliest unconsumed automatic checkpoint in the current count epoch.
    pub(super) fn next_snapshot_insn(&self) -> Option<u64> {
        let config = self.snapshot_config.as_ref()?;
        let explicit = config
            .at_instructions
            .iter()
            .copied()
            .filter(|&at| at > self.last_snapshot_insn)
            .min();
        let periodic = if config.interval == 0 {
            None
        } else {
            self.last_snapshot_insn.checked_add(config.interval)
        };
        explicit.into_iter().chain(periodic).min()
    }

    /// Check if we should take a snapshot and do so if needed
    pub(super) fn maybe_snapshot(&mut self, insn_count: u64) -> Result<()> {
        let Some(config) = &self.snapshot_config else {
            return Ok(());
        };
        if insn_count % 1_000_000_000 == 0 {
            eprintln!(
                "[SNAPSHOT] insn_count={} interval={} at={:?}",
                insn_count, config.interval, config.at_instructions
            );
        }
        if self
            .next_snapshot_insn()
            .is_none_or(|next| next > insn_count)
        {
            return Ok(());
        }
        let filename = config.filename(insn_count);
        // The file records its own completed write boundary. Publish it into
        // the live VM only after the write succeeds.
        let snapshot = self.capture_snapshot_bundle(insn_count, Some(insn_count))?;
        info!(
            filename = %filename,
            insn_count = insn_count,
            summary = %snapshot.base().summary(),
            "saving snapshot"
        );
        snapshot.save(&filename)?;
        self.last_snapshot_insn = insn_count;
        self.mark_snapshot();

        Ok(())
    }

    /// A recording shows where each CPU was when a snapshot was taken.
    fn mark_snapshot(&mut self) {
        for index in 0..self.vcpus.len() {
            self.change_cpu(index, rax_core::attempt::Change::Saved);
        }
    }
}
