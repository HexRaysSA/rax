//! misc.rs

use crate::lift::x86_64::*;

use crate::ir::TrapKind;
use crate::ir::ops::X86VecMap;
use crate::lift::{ControlFlow, LiftContext, LiftError, LiftResult};

impl X86_64Lifter {
    pub(crate) fn lift_vex_evex(
        &self,
        pc: u64,
        bytes: &[u8],
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        let decoded = match bytes.first().copied() {
            Some(0x62) => decode_evex_prefix_in_mode(bytes, pc, self.mode)?,
            _ => decode_vex_prefix_in_mode(bytes, pc, self.mode)?,
        };
        let prefix = match decoded {
            VecPrefixDecode::Prefix(prefix) => prefix,
            VecPrefixDecode::InvalidOpcode { bytes_consumed } => {
                return Ok(LiftResult {
                    ops: Vec::new(),
                    bytes_consumed,
                    control_flow: ControlFlow::Trap {
                        kind: TrapKind::InvalidOpcode,
                    },
                    branch_targets: Vec::new(),
                });
            }
        };

        if prefix.map == X86VecMap::Map0F
            && bytes.get(prefix.bytes) == Some(&0x01)
            && matches!(bytes.get(prefix.bytes + 1), Some(0xC5 | 0xC6))
        {
            // PCONFIG and the WRMSRNS/MSRLIST family have only legacy
            // encodings. VEX and EVEX forms of the same opcode/ModR/M
            // sequences are invalid and raise #UD before vector, platform,
            // MSR, or list-memory state can be observed.
            return Ok(LiftResult {
                ops: Vec::new(),
                bytes_consumed: prefix.bytes + 2,
                control_flow: ControlFlow::Trap {
                    kind: TrapKind::InvalidOpcode,
                },
                branch_targets: Vec::new(),
            });
        }

        self.lift_vec_opcode(prefix, bytes, pc, ctx)
    }
}
