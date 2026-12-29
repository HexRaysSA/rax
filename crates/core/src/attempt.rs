//! The instructions that a CPU attempts, for a tool that observes execution.
//!
//! A step of a CPU does not always execute the instruction at the program
//! counter: it can take an interrupt or wait instead. Only the CPU knows, so it
//! writes each instruction that it does attempt to an [`AttemptLog`].

/// Longest instruction or packet in bytes.
pub const LONGEST: usize = 16;

/// Mode of Arm code in Thumb state.
pub const THUMB: u8 = 1;
/// Mode of Arm code in Jazelle state.
pub const JAZELLE: u8 = 2;
/// Added to the mode of code that an AArch64 CPU runs in AArch32 state.
pub const AARCH32: u8 = 4;

/// An instruction, or a packet of a Hexagon CPU, that a CPU has attempted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Attempt {
    /// Address of the first byte in the address space of the CPU. For x86, this
    /// is the linear address.
    pub address: u64,
    /// How the CPU reads the bytes: the default size of x86 operands in bits,
    /// or the state of an Arm CPU. All other code has mode 0.
    pub mode: u8,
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

/// Holds the last instruction that a CPU has attempted.
///
/// While the log is on, a CPU that executes a single instruction must use its
/// interpreter. It describes the instruction here even if a fault prevents it.
#[derive(Clone, Debug, Default)]
pub struct AttemptLog {
    is_on: bool,
    last: Option<Attempt>,
}

impl AttemptLog {
    /// Turns the log on or off. The last attempt remains.
    pub fn set(&mut self, is_on: bool) {
        self.is_on = is_on;
    }

    #[inline(always)]
    pub fn is_on(&self) -> bool {
        self.is_on
    }

    /// The CPU is about to fetch the instruction at `address`.
    #[inline(always)]
    pub fn begin(&mut self, address: u64, mode: u8) {
        if self.is_on {
            self.last = Some(Attempt {
                address,
                mode,
                ..Attempt::default()
            });
        }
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

    /// The last attempt.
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
        log.begin(1, 0);
        log.fetched(&[1]);
        assert_eq!(log.take(), None);
    }

    #[test]
    fn the_last_attempt_has_only_its_own_bytes() {
        let mut log = AttemptLog::default();
        log.set(true);
        log.begin(0x1000, 64);
        log.fetched(&[0xaa; 32]);
        log.trim(3);
        // Nothing makes an instruction longer again.
        log.trim(5);
        assert_eq!(log.last().unwrap().code(), [0xaa; 3]);
        log.begin(0x2000, THUMB);
        let attempt = log.take().unwrap();
        assert_eq!((attempt.address, attempt.mode), (0x2000, THUMB));
        assert!(attempt.code().is_empty());
        assert_eq!(attempt.bytes, [0; LONGEST]);
        assert_eq!(log.take(), None);
    }
}
