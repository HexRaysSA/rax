//! ETM and DIAG transfer complete register values to external trace ports.
//! The observer connection and ETM permission are local to the target thread.
use std::sync::mpsc::Sender;

/// V69 pp.357 and 365. The pair forms select the low register of each pair.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TraceInstruction {
    Etm(u8),
    Diag(u8),
    Diag0(u8, u8),
    Diag1(u8, u8),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TraceEvent {
    Etm { pc: u32, value: u32 },
    Diag { pc: u32, value: u32 },
    Diag0 { pc: u32, first: u64, second: u64 },
    Diag1 { pc: u32, first: u64, second: u64 },
}

/// A connected sender represents an enabled trace block. ETM also needs
/// per-thread permission. A disconnected observer cannot stall the guest.
#[derive(Clone, Debug, Default)]
pub struct TracePorts {
    pub etm: Option<Sender<TraceEvent>>,
    pub etm_permitted: bool,
    pub diag: Option<Sender<TraceEvent>>,
}

impl TraceInstruction {
    pub fn opcode(self) -> &'static str {
        match self {
            Self::Etm(_) => "Y4_trace",
            Self::Diag(_) => "Y6_diag",
            Self::Diag0(..) => "Y6_diag0",
            Self::Diag1(..) => "Y6_diag1",
        }
    }

    pub fn valid(self) -> bool {
        match self {
            Self::Etm(r) | Self::Diag(r) => r < 32,
            Self::Diag0(s, t) | Self::Diag1(s, t) => s < 32 && t < 32 && (s | t) & 1 == 0,
        }
    }

    pub fn operands(self) -> (u8, Option<u8>) {
        match self {
            Self::Etm(r) | Self::Diag(r) => (r, None),
            Self::Diag0(s, t) | Self::Diag1(s, t) => (s, Some(t)),
        }
    }

    pub fn registers(self) -> impl Iterator<Item = u8> {
        let (s, t) = self.operands();
        [Some(s), t.map(|_| s ^ 1), t, t.map(|r| r ^ 1)]
            .into_iter()
            .flatten()
    }
}

impl TracePorts {
    /// Called only at successful retirement, with the original packet PC
    /// and inputs. A status trap delivered after commit still emits once.
    pub fn publish(&self, op: TraceInstruction, pc: u32, r: &[u32; 32]) {
        let word = |n: u8| r[n as usize];
        let pair = |n| u64::from(word(n)) | (u64::from(word(n ^ 1)) << 32);
        let event = match op {
            TraceInstruction::Etm(s) => TraceEvent::Etm { pc, value: word(s) },
            TraceInstruction::Diag(s) => TraceEvent::Diag { pc, value: word(s) },
            TraceInstruction::Diag0(s, t) => TraceEvent::Diag0 {
                pc,
                first: pair(s),
                second: pair(t),
            },
            TraceInstruction::Diag1(s, t) => TraceEvent::Diag1 {
                pc,
                first: pair(s),
                second: pair(t),
            },
        };
        self.forward(event);
    }

    /// Give an event to its port, if somebody observes that.
    pub fn forward(&self, event: TraceEvent) {
        let port = match event {
            TraceEvent::Etm { .. } if !self.etm_permitted => return,
            TraceEvent::Etm { .. } => &self.etm,
            _ => &self.diag,
        };
        if let Some(port) = port {
            let _ = port.send(event);
        }
    }

    /// Ports that give every event to `observer`.
    pub fn observed_by(observer: Sender<TraceEvent>) -> Self {
        Self {
            etm: Some(observer.clone()),
            etm_permitted: true,
            diag: Some(observer),
        }
    }
}
