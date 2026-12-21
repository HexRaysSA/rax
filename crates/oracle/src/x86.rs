//! x86 instruction decoding for every code size.

use rax_smir::ir::types::SourceArch;
use serde_json::{Value, json};

use super::{
    OracleOptions, X86CodeSize, hex_u8, hex_u64, input_json, lift_smir, side_effects_not_run,
    x86_legacy,
};

pub(super) fn decode_x86(bytes: &[u8], opts: &OracleOptions) -> Result<Value, String> {
    match opts.x86_code_size {
        X86CodeSize::Bits64 => Ok(decode_x86_64(bytes, opts)),
        size => x86_legacy::decode_json(
            bytes,
            opts.pc,
            size,
            input_json(bytes),
            side_effects_not_run(),
        ),
    }
}

fn decode_x86_64(bytes: &[u8], opts: &OracleOptions) -> Value {
    let prefix = decode_x86_prefix_metadata(bytes);
    let smir = if opts.include_smir {
        lift_smir(SourceArch::X86_64, bytes, opts)
    } else {
        json!({"available": false, "reason": "disabled"})
    };
    let control_flow = smir
        .get("control_flow")
        .cloned()
        .unwrap_or_else(|| json!({"kind": "unknown"}));

    json!({
        "isa": "x86_64",
        "pc": hex_u64(opts.pc),
        "input": input_json(bytes),
        "decoded_ops": [prefix],
        "packet_flags": null,
        "control_flow": control_flow,
        "smir": smir,
        "side_effects": side_effects_not_run(),
    })
}

fn decode_x86_prefix_metadata(bytes: &[u8]) -> Value {
    let mut cursor = 0usize;
    let mut prefixes = Vec::new();
    while cursor < bytes.len() {
        let b = bytes[cursor];
        let name = match b {
            0x26 => "es",
            0x2e => "cs",
            0x36 => "ss",
            0x3e => "ds",
            0x64 => "fs",
            0x65 => "gs",
            0x66 => "operand_size",
            0x67 => "address_size",
            0xf0 => "lock",
            0xf2 => "repne",
            0xf3 => "rep",
            0x40..=0x4f => "rex",
            _ => break,
        };
        prefixes.push(json!({"byte": hex_u8(b), "name": name}));
        cursor += 1;
    }

    let opcode = if cursor < bytes.len() {
        let first = bytes[cursor];
        if first == 0x0f && cursor + 1 < bytes.len() {
            let second = bytes[cursor + 1];
            if matches!(second, 0x38 | 0x3a) && cursor + 2 < bytes.len() {
                vec![first, second, bytes[cursor + 2]]
            } else {
                vec![first, second]
            }
        } else if matches!(first, 0xc4 | 0xc5 | 0x62) {
            let prefix_len = if first == 0xc5 {
                2
            } else if first == 0xc4 {
                3
            } else {
                4
            };
            let opcode_idx = cursor + prefix_len;
            if opcode_idx < bytes.len() {
                bytes[cursor..=opcode_idx].to_vec()
            } else {
                bytes[cursor..].to_vec()
            }
        } else {
            vec![first]
        }
    } else {
        Vec::new()
    };

    json!({
        "offset": 0,
        "prefixes": prefixes,
        "opcode_offset": cursor,
        "opcode_bytes": opcode.iter().map(|b| hex_u8(*b)).collect::<Vec<_>>(),
        "debug": "x86_64 prefix/opcode metadata; semantic decode is in smir",
    })
}
