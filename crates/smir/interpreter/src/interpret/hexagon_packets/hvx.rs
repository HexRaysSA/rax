//! The selected physical vector file is shared by the core. SMIR keeps
//! V/Q values in 64-bit chunks, including only two live chunks per Q.
use super::*;
use crate::context::{HexagonRegState, VecValue};
use rax_model_hexagon::{HexagonHardware, hardware::hvx::Registers, opcode};
use rax_smir::ir::types::{ArchReg, HexagonReg, VReg};

fn vector_access(op: &SmirOp) -> bool {
    matches!(
        op.kind,
        OpKind::HvxIndexed(_)
            | OpKind::HvxMemory(_)
            | OpKind::HvxArithmetic(_)
            | OpKind::HvxConvert(_)
            | OpKind::HexagonCheckVectorWrites(_)
    ) || op
        .kind
        .dests()
        .into_iter()
        .chain(op.kind.source_vregs())
        .any(|reg| {
            matches!(
                reg,
                VReg::Arch(ArchReg::Hexagon(HexagonReg::V(_) | HexagonReg::Q(_)))
            )
        })
}

/// Inspect the instruction image even if optimization removed a dead
/// vector operation. Duplex halves and padding cannot be HVX instructions.
pub(super) fn check(hw: &HexagonHardware, body: &[SmirOp]) -> Result<(), BlockResult> {
    let Some(end) = body
        .iter()
        .position(|op| op.kind.hexagon_clock_profile().is_some())
    else {
        return Ok(());
    };
    let uses_hvx = match body[end].kind {
        #[cfg(not(feature = "guest-hexagon"))]
        OpKind::HexagonEncodedCommit { .. } => {
            return Err(BlockResult::Exit(ExitReason::Unsupported {
                addr: body[end].guest_pc,
                operation: "encoded Hexagon packet without the guest-hexagon feature",
            }));
        }
        #[cfg(feature = "guest-hexagon")]
        OpKind::HexagonEncodedCommit { isa, words } => {
            if hw.hvx_enabled() && hw.read(29) as u8 == HexagonHardware::revision(isa) {
                return Ok(());
            }
            let mut vector = false;
            for word in words.into_iter().filter(|word| word & 0xc000 != 0) {
                let Some(op) =
                    opcode::decode_word(word).filter(|op| op.class == opcode::EncClass::ExtMmvec)
                else {
                    continue;
                };
                vector = true;
                // The caller can supply a block lifted for another revision.
                // Recheck the encoding before considering the enable bit.
                if hw.read(29) as u8 != HexagonHardware::revision(isa) {
                    use rax_core::guest::HexagonIsa::*;
                    let actual = [V60, V62, V65, V66, V67, V68, V69]
                        .into_iter()
                        .find(|&profile| HexagonHardware::revision(profile) == hw.read(29) as u8);
                    if !actual.is_some_and(|profile| {
                        rax_model_hexagon::decode::check_opcode(&op, profile).is_ok()
                    }) {
                        return Err(BlockResult::Exit(ExitReason::Interrupt { vector: 0x15 }));
                    }
                }
            }
            vector
        }
        // Handwritten SMIR has no encoded instruction image.
        _ => body[..end].iter().any(vector_access),
    };
    if uses_hvx && !hw.hvx_enabled() {
        let vector = if hw.has_hvx() { 0x16 } else { 0x15 };
        return Err(BlockResult::Exit(ExitReason::Interrupt { vector }));
    }
    Ok(())
}

fn pack<const N: usize>(words: &[u32; N]) -> VecValue {
    let mut dst = [0; 16];
    for (out, pair) in dst.iter_mut().zip(words.chunks_exact(2)) {
        *out = u64::from(pair[0]) | (u64::from(pair[1]) << 32);
    }
    dst
}

fn unpack<const N: usize>(src: &VecValue) -> [u32; N] {
    std::array::from_fn(|i| (src[i / 2] >> ((i % 2) * 32)) as u32)
}

pub(super) fn project(hw: &HexagonHardware, v: &mut [VecValue; 32], q: &mut [VecValue; 4]) {
    if hw.has_hvx() {
        let file = hw.vectors(hw.vector_index());
        *v = file.v.each_ref().map(pack);
        *q = file.q.each_ref().map(pack);
    }
}

pub(super) fn retire(
    hw: &mut HexagonHardware,
    old: &HexagonRegState,
    v: &mut [VecValue; 32],
    q: &mut [VecValue; 4],
) {
    if !hw.has_hvx() {
        return;
    }
    let index = old
        .hardware
        .as_deref()
        .expect("Monitor entry")
        .vector_index();
    // A standalone initial context may have its V/Q values supplied
    // directly by the caller before the first SSR write.
    if old.v != *v
        || old.q != *q
        || (hw.hvx[index].is_none()
            && (v.iter().any(|r| *r != [0; 16]) || q.iter().any(|r| r[..2] != [0; 2])))
    {
        hw.set_vectors(
            index,
            Registers {
                v: v.each_ref().map(unpack),
                q: q.each_ref().map(unpack),
            },
        );
    }
    if index != hw.vector_index() {
        project(hw, v, q);
    }
}
