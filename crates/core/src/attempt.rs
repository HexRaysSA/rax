//! The instructions that a CPU attempts, for a tool that observes execution.
//!
//! A step of a CPU does not always execute the instruction at the program
//! counter: it can take an interrupt or wait instead. Only the CPU knows, so it
//! writes each instruction that it does attempt to an [`AttemptLog`], and also
//! the exceptions before and after it.

/// Longest instruction or packet in bytes.
pub const LONGEST: usize = 16;

/// Mode of Arm code in Thumb state.
pub const THUMB: u8 = 1;
/// Mode of Arm code in Jazelle state.
pub const JAZELLE: u8 = 2;
/// Added to the mode of code that an AArch64 CPU runs in AArch32 state.
pub const AARCH32: u8 = 4;

/// The translation tables that a CPU uses for its code.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tables {
    /// Physical address of the first table, or 0 if software fills the cache of
    /// translations.
    pub root: u64,
    /// That of a second one, which translates the upper addresses, or 0.
    pub upper: u64,
    /// Number with which the CPU tells cached translations apart (PCID, ASID),
    /// or 0.
    pub tag: u64,
}

/// Bits of an address inside a [`Frame`].
pub const PAGE_BITS: u32 = 12;

/// Which tables a translation belongs to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Reach {
    /// Those with the current [`Tables::root`], or no translation at all.
    #[default]
    Root,
    /// Those with the current [`Tables::upper`].
    Upper,
    /// Any tables, because the CPU keeps the translation when it changes them.
    Everywhere,
}

/// Where the page of a virtual address is. A page has 4 KiB here, also if the
/// CPU translates more bytes at once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Frame {
    /// The physical address without its lowest [`PAGE_BITS`] bits.
    pub number: u64,
    pub reach: Reach,
    /// Whether the CPU knows that a device answers there instead of memory.
    pub is_device: bool,
}

/// Cached translations that a CPU gives up. If the tables in memory have changed,
/// it uses other ones from now on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flush {
    All,
    /// All that belong to a single address space, see [`Reach::Root`].
    Private,
    /// Those of the page with this address in any address space. If it belongs to
    /// a block of up to 2 MiB that one entry maps, those of the whole block.
    Page(u64),
}

/// The rights and the address space with which a CPU runs an instruction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Domain {
    /// x86: privilege level, 0 to 3. AArch64: exception level. AArch32: the mode
    /// field of the status register, 16 for user mode. RISC-V: 0 user, 1
    /// supervisor, 3 machine. Cortex-M: 0 unprivileged or 1 privileged thread
    /// mode, 2 handler mode. Hexagon: 0 user, 1 guest, 2 supervisor.
    pub privilege: u8,
    /// `None` if addresses are not translated.
    pub tables: Option<Tables>,
}

/// An exception for which a CPU goes on with a handler.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Exception {
    /// Whether it is independent of the last instruction.
    pub is_interrupt: bool,
    /// What the CPU uses to choose the handler: the vector of x86, the number of
    /// Cortex-M, the cause of RISC-V without its interrupt bit, or the entry in
    /// the vector table of other CPUs, whose groups for AArch64 are 0
    /// synchronous, 1 IRQ, 2 FIQ and 3 `SError`.
    pub number: u64,
    /// What the CPU tells the handler about the reason: error code, syndrome,
    /// fault status, trap value or cause.
    pub detail: u64,
    /// The address of an access that has failed.
    pub address: Option<u64>,
    /// Where the CPU goes on if the handler changes nothing.
    pub source: u64,
}

/// What a CPU does besides executing instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Notice {
    Exception(Exception),
    /// It has restored the state from before an exception.
    Return,
}

/// What a machine does with one of its CPUs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    /// The CPU, which was stopped, starts where it was told to.
    Started,
    Stopped,
    /// It starts again from the state after a reset.
    Reset,
    /// A snapshot contains its state.
    Saved,
}

/// Changes of a CPU that nobody has asked for yet. Older ones are lost.
const WAITING: usize = 8;

/// An instruction, or a packet of a Hexagon CPU, that a CPU has attempted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Attempt {
    /// Address of the first byte in the address space of the CPU. For x86, this
    /// is the linear address.
    pub address: u64,
    /// How the CPU reads the bytes: the default size of x86 operands in bits,
    /// or the state of an Arm CPU. All other code has mode 0.
    pub mode: u8,
    pub domain: Domain,
    /// Number of bytes. It is 0 if the CPU could not fetch the instruction.
    pub length: u8,
    /// The instruction in the order of its bytes in memory. The bytes after it
    /// have no meaning.
    pub bytes: [u8; LONGEST],
}

impl Attempt {
    /// The bytes of the instruction.
    pub fn code(&self) -> &[u8] {
        &self.bytes[..usize::from(self.length)]
    }
}

/// When a CPU copies its registers into an [`AttemptLog`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Moment {
    /// It is about to fetch an instruction.
    Before,
    /// It begins to deliver an exception. The first one after an instruction
    /// shows what the instruction has done.
    Interrupted,
}

/// Holds the last instruction that a CPU has attempted.
///
/// While the log is on, a CPU that executes a single instruction must use its
/// interpreter. It describes the instruction here even if a fault prevents it.
#[derive(Clone, Debug, Default)]
pub struct AttemptLog {
    is_on: bool,
    is_listening: bool,
    last: Option<Attempt>,
    /// Each one with whether it is newer than the last attempt.
    notices: Vec<(bool, Notice)>,
    changes: Vec<Change>,
    /// Registers for each [`Moment`], see [`Self::watch_registers`].
    before: Vec<u64>,
    interrupted: Vec<u64>,
    /// Whether an exception has followed the last attempt.
    is_interrupted: bool,
}

impl AttemptLog {
    /// Turns the log on or off. The last attempt remains.
    pub fn set(&mut self, is_on: bool) {
        self.is_on = is_on;
        self.is_listening = is_on;
    }

    /// Turns the log off, but keeps what happens to the CPU while it does not
    /// run, for example an interrupt that the machine delivers.
    pub fn pause(&mut self) {
        self.is_on = false;
        self.is_listening = true;
    }

    #[inline(always)]
    pub fn is_on(&self) -> bool {
        self.is_on
    }

    /// Whether the log takes notices.
    #[inline(always)]
    pub fn is_listening(&self) -> bool {
        self.is_listening
    }

    /// The CPU is about to fetch the instruction at `address`.
    #[inline(always)]
    pub fn begin(&mut self, address: u64, mode: u8, domain: impl FnOnce() -> Domain) {
        if self.is_on {
            self.last = Some(Attempt {
                address,
                mode,
                domain: domain(),
                ..Attempt::default()
            });
            self.is_interrupted = false;
        }
    }

    /// The log needs the first `cells` cells of the registers with each
    /// attempt, see [`crate::registers`].
    pub fn watch_registers(&mut self, cells: usize) {
        self.before.resize(cells, 0);
        self.interrupted.resize(cells, 0);
    }

    /// The cells that a CPU has to fill at this moment and to give back with
    /// [`Self::set_registers`].
    #[inline(always)]
    pub fn wants_registers(&mut self, moment: Moment) -> Option<Vec<u64>> {
        if !self.is_on || self.before.is_empty() {
            return None;
        }
        match moment {
            Moment::Before => Some(std::mem::take(&mut self.before)),
            Moment::Interrupted if self.last.is_none() || self.is_interrupted => None,
            Moment::Interrupted => Some(std::mem::take(&mut self.interrupted)),
        }
    }

    /// Stores the registers of this moment.
    #[inline(always)]
    pub fn set_registers(&mut self, moment: Moment, cells: Vec<u64>) {
        match moment {
            Moment::Before => self.before = cells,
            Moment::Interrupted => {
                self.interrupted = cells;
                self.is_interrupted = true;
            }
        }
    }

    /// The registers before the last attempt.
    pub fn registers_before(&self) -> &[u64] {
        &self.before
    }

    /// The registers after the last attempt, if an exception has followed it.
    /// Otherwise the CPU still has them.
    pub fn registers_after(&self) -> Option<&[u64]> {
        self.is_interrupted.then_some(&self.interrupted)
    }

    /// Adds something that has just happened. If an instruction is the reason,
    /// its attempt has to be known.
    #[inline(always)]
    pub fn notice(&mut self, notice: Notice) {
        if self.is_listening {
            self.notices.push((self.last.is_some(), notice));
        }
    }

    /// Whether there are notices or changes.
    #[inline(always)]
    pub fn has_news(&self) -> bool {
        !(self.notices.is_empty() && self.changes.is_empty())
    }

    /// What has happened since the last call, in order. Each entry tells
    /// whether it follows the last attempt, so this comes before
    /// [`Self::take`].
    pub fn take_notices(&mut self) -> Vec<(bool, Notice)> {
        std::mem::take(&mut self.notices)
    }

    /// Adds a change of the CPU, also while the log is off, because the CPU does
    /// not run then.
    pub fn change(&mut self, change: Change) {
        if self.changes.len() == WAITING {
            self.changes.remove(0);
        }
        self.changes.push(change);
    }

    /// The changes since the last call.
    #[inline]
    pub fn take_changes(&mut self) -> Vec<Change> {
        std::mem::take(&mut self.changes)
    }

    /// The CPU has fetched `code` for the current instruction.
    #[inline(always)]
    pub fn fetched(&mut self, code: &[u8]) {
        if self.is_on
            && let Some(last) = &mut self.last
        {
            let length = code.len().min(LONGEST);
            last.bytes[..length].copy_from_slice(&code[..length]);
            last.length = length as u8;
        }
    }

    /// Only the first `length` of the fetched bytes belong to the instruction.
    #[inline(always)]
    pub fn trim(&mut self, length: usize) {
        if self.is_on
            && let Some(last) = &mut self.last
        {
            last.length = last.length.min(length.min(LONGEST) as u8);
        }
    }

    /// The last attempt, if there was one since the last call.
    pub fn take(&mut self) -> Option<Attempt> {
        self.last.take()
    }

    /// Forgets the last attempt.
    #[inline(always)]
    pub fn clear(&mut self) {
        self.last = None;
    }

    /// The last attempt.
    #[inline(always)]
    pub fn last(&self) -> Option<&Attempt> {
        self.last.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_log_that_is_off_stays_empty() {
        let mut log = AttemptLog::default();
        log.begin(1, 0, || unreachable!("nobody needs it"));
        log.fetched(&[1]);
        log.notice(Notice::Return);
        assert_eq!(log.take_notices(), []);
        assert_eq!(log.take(), None);
    }

    #[test]
    fn notices_are_in_order_with_the_attempt() {
        let mut log = AttemptLog::default();
        log.set(true);
        let exception = Notice::Exception(Exception::default());
        log.notice(exception);
        let domain = Domain {
            privilege: 3,
            tables: Some(Tables::default()),
        };
        log.begin(1, 0, || domain);
        log.notice(Notice::Return);
        let expected = [(false, exception), (true, Notice::Return)];
        assert_eq!(log.take_notices(), expected);
        assert_eq!(log.take_notices(), []);
        assert_eq!(log.take().unwrap().domain, domain);
    }

    #[test]
    fn the_first_exception_ends_an_instruction() {
        let mut log = AttemptLog::default();
        log.watch_registers(2);
        assert_eq!(log.wants_registers(Moment::Before), None);
        log.set(true);
        // An interrupt before the first instruction.
        assert_eq!(log.wants_registers(Moment::Interrupted), None);
        log.begin(1, 0, Domain::default);
        let set = |log: &mut AttemptLog, moment, value| {
            let mut cells = log.wants_registers(moment).unwrap();
            cells.fill(value);
            log.set_registers(moment, cells);
        };
        set(&mut log, Moment::Before, 5);
        assert_eq!(log.registers_before(), [5; 2]);
        assert_eq!(log.registers_after(), None);
        set(&mut log, Moment::Interrupted, 6);
        // The delivery has caused another exception.
        assert_eq!(log.wants_registers(Moment::Interrupted), None);
        assert_eq!(log.registers_after(), Some(&[6; 2][..]));
        log.begin(2, 0, Domain::default);
        assert_eq!(log.registers_after(), None);
        // Nobody watches the registers any more.
        log.watch_registers(0);
        assert_eq!(log.wants_registers(Moment::Before), None);
    }

    #[test]
    fn a_paused_log_has_notices_but_no_attempts() {
        let mut log = AttemptLog::default();
        log.pause();
        assert!(log.is_listening() && !log.is_on());
        log.begin(1, 0, || unreachable!("nobody needs it"));
        log.notice(Notice::Return);
        log.set(false);
        log.notice(Notice::Return);
        assert_eq!(log.take_notices(), [(false, Notice::Return)]);
        assert_eq!(log.take(), None);
    }

    #[test]
    fn a_log_that_is_off_keeps_the_last_changes() {
        let mut log = AttemptLog::default();
        log.change(Change::Reset);
        for _ in 0..WAITING / 2 {
            log.change(Change::Stopped);
            log.change(Change::Started);
        }
        let changes = log.take_changes();
        assert_eq!(changes.len(), WAITING);
        assert_eq!(changes[..2], [Change::Stopped, Change::Started]);
        assert_eq!(log.take_changes(), []);
    }

    #[test]
    fn the_last_attempt_has_only_its_own_bytes() {
        let mut log = AttemptLog::default();
        log.set(true);
        log.begin(0x1000, 64, Domain::default);
        log.fetched(&[0xaa; 32]);
        log.trim(3);
        // Nothing makes an instruction longer again.
        log.trim(5);
        assert_eq!(log.last().unwrap().code(), [0xaa; 3]);
        log.begin(0x2000, THUMB, Domain::default);
        let attempt = log.take().unwrap();
        assert_eq!((attempt.address, attempt.mode), (0x2000, THUMB));
        assert!(attempt.code().is_empty());
        assert_eq!(attempt.bytes, [0; LONGEST]);
        assert_eq!(log.take(), None);
    }
}
