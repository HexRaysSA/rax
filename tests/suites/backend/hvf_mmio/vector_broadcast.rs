//! VEX broadcasts read one scalar or 128-bit tuple from the device.
use super::*;

const FORMS: [(u8, &str, u8, bool); 8] = [
    (0x18, "vbroadcastss", 4, false),
    (0x19, "vbroadcastsd", 8, true),
    (0x1a, "vbroadcastf128", 16, true),
    (0x58, "vpbroadcastd", 4, false),
    (0x59, "vpbroadcastq", 8, false),
    (0x5a, "vbroadcasti128", 16, true),
    (0x78, "vpbroadcastb", 1, false),
    (0x79, "vpbroadcastw", 2, false),
];

#[test]
fn vex_broadcast_device_inputs_retain_exact_width_and_destination_after_restore() {
    let reply = [
        0xfe, 0x7f, 0x00, 0x80, 0xef, 0xcd, 0xab, 0x89, 0x34, 0x12, 0xbc, 0x9a, 0x76, 0x54, 0x10,
        0x32,
    ];
    let mut rejected = Vec::new();
    for (opcode, name, width, wide_only) in FORMS {
        for wide in [false, true] {
            if wide_only && !wide {
                continue;
            }
            let code = [0xc4, 0x62, 0x79 | (u8::from(wide) << 2), opcode, 0x3f];
            let (mut context, mut ram, mut exit) = fixture(&code);
            context.registers[7] += 3;
            exit.linear += 3;
            exit.physical += 3;
            // The next byte is RAM. A wider access would be a different transaction.
            ram.bytes(exit.physical + u64::from(width), &[0x55]);
            let plan = match prepare(&context, &mut ram, exit) {
                Ok(plan) => plan,
                Err(error) => {
                    rejected.push((name, wide, error));
                    continue;
                }
            };
            let metadata = instruction_metadata::decode(64, context.rip, &code).unwrap();
            assert_eq!(metadata.mnemonic, name);
            assert_eq!(
                (plan.physical, plan.linear, plan.length),
                (exit.physical, exit.linear, 5)
            );
            assert_eq!(plan.action.data_access(), (width, false));
            let Action::UnaryVector(input) = plan.action else {
                panic!("{plan:?}");
            };
            let mut pending = mmio::InputState::default();
            pending.begin_unary_vector(input).unwrap();
            let saved = rax::codec::serialize(&pending).unwrap();
            let mut restored: mmio::InputState = rax::codec::deserialize_strict(&saved).unwrap();
            restored.validate_checkpoint().unwrap();
            assert_eq!(restored.descriptor(), Some((width, None)));

            let reply = &reply[..usize::from(width)];
            let mut host = Host::default();
            pending.complete(&mut host, &reply[..reply.len() - 1]);
            assert!(host.0.is_empty());
            restored.complete(&mut host, reply);
            restored.complete(&mut host, reply);
            let update = if wide {
                Write::Ymm(15, std::array::from_fn(|index| reply[index % reply.len()]))
            } else {
                Write::Xmm(
                    15,
                    std::array::from_fn(|index| reply[index % reply.len()]),
                    true,
                )
            };
            assert_eq!(host.0, [update, Write::Retire(5)], "{name}, wide={wide}");
        }
    }
    assert!(rejected.is_empty(), "rejected VEX broadcasts: {rejected:?}");
}

#[test]
fn vex_broadcast_admits_only_the_architectural_form_and_a_device_read() {
    for (opcode, name, width, wide_only) in FORMS {
        let legal = [0xc4, 0x62, 0x7d, opcode, 0x3f];
        for bad_flags in [0xfd, 0x75, 0x7c] {
            // W=1, encoded vvvv!=1111, missing 66.
            let mut code = legal;
            code[2] = bad_flags;
            assert!(
                instruction_metadata::decode(64, 0x1000, &code).is_err(),
                "{name}"
            );
        }
        if wide_only {
            let mut code = legal;
            code[2] &= !4;
            assert!(
                instruction_metadata::decode(64, 0x1000, &code).is_err(),
                "{name}"
            );
        }
        let mut register = legal;
        register[4] = 0xff;
        let decoded = instruction_metadata::decode(64, 0x1000, &register);
        if width == 16 {
            assert!(decoded.is_err(), "{name}");
        } else {
            let metadata = decoded.unwrap();
            assert_eq!(metadata.operands[1].reg, "xmm7", "{name}");
            assert_eq!(metadata.operands[1].width_bits, 128, "{name}");
        }
        let (context, mut ram, exit) = fixture(&register);
        assert!(prepare(&context, &mut ram, exit).is_err(), "{name}");

        let (context, mut ram, mut exit) = fixture(&legal);
        exit.qualification = 0x182;
        assert!(prepare(&context, &mut ram, exit).is_err(), "{name}");
    }
}
