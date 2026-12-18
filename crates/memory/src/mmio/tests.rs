use super::MmioRmwOp;

#[test]
fn transform_boundaries_use_fixed_width_wrapping_and_preserve_rejected_inputs() {
    for size in [1u8, 2, 4, 8] {
        let width = usize::from(size);
        let mut value = vec![0xff; width];
        MmioRmwOp::Add {
            value: 0,
            carry: true,
        }
        .apply(&mut value)
        .unwrap();
        assert_eq!(value, vec![0; width]);
        MmioRmwOp::Subtract {
            value: 0,
            borrow: true,
        }
        .apply(&mut value)
        .unwrap();
        assert_eq!(value, vec![0xff; width]);
        MmioRmwOp::Negate.apply(&mut value).unwrap();
        assert_eq!(value[0], 1);
        assert!(value[1..].iter().all(|b| *b == 0));
        let before = value.clone();
        assert!(MmioRmwOp::BitSet(size * 8).apply(&mut value).is_err());
        assert_eq!(value, before);
    }
    for width in [0, 3, 5, 9, 256] {
        let mut value = vec![0xa5; width];
        assert!(MmioRmwOp::Not.apply(&mut value).is_err());
        assert_eq!(value, vec![0xa5; width]);
    }
}
