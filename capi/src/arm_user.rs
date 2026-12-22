//! AArch32 user-mode CPU adapter and the state it adds to saved contexts.

#[cfg(feature = "guest-arm")]
mod cpu;

#[cfg(feature = "guest-arm")]
pub(crate) use cpu::ArmUserVcpu;

/// Mutable user state omitted from the architecture-neutral CPU image.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ArmUserState {
    pub tpidrurw: u32,
    pub tpidruro: u32,
    pub exclusive_address: Option<u32>,
    pub exclusive_size: u8,
}

impl ArmUserState {
    pub fn encode(self) -> [u8; 20] {
        let fields = [
            self.tpidrurw,
            self.tpidruro,
            self.exclusive_address.unwrap_or(0),
            u32::from(self.exclusive_size),
            u32::from(self.exclusive_address.is_some()),
        ];
        let mut out = [0; 20];
        for (word, value) in out.chunks_exact_mut(4).zip(fields) {
            word.copy_from_slice(&value.to_le_bytes());
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 20 {
            return None;
        }
        let mut words = bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()));
        let tpidrurw = words.next()?;
        let tpidruro = words.next()?;
        let address = words.next()?;
        let size = words.next()?;
        let active = words.next()?;
        if active > 1
            || (active == 1 && (!matches!(size, 1 | 2 | 4 | 8) || address % size != 0))
            || (active == 0 && (address != 0 || size != 0))
        {
            return None;
        }
        Some(Self {
            tpidrurw,
            tpidruro,
            exclusive_address: (active == 1).then_some(address),
            exclusive_size: size as u8,
        })
    }
}
