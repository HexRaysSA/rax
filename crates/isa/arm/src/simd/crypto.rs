//! Shared Advanced SIMD instruction helpers.

/// SM4 S-box (GB/T 32907-2016).
const SM4_SBOX: [u8; 256] = [
    0xd6, 0x90, 0xe9, 0xfe, 0xcc, 0xe1, 0x3d, 0xb7, 0x16, 0xb6, 0x14, 0xc2, 0x28, 0xfb, 0x2c, 0x05,
    0x2b, 0x67, 0x9a, 0x76, 0x2a, 0xbe, 0x04, 0xc3, 0xaa, 0x44, 0x13, 0x26, 0x49, 0x86, 0x06, 0x99,
    0x9c, 0x42, 0x50, 0xf4, 0x91, 0xef, 0x98, 0x7a, 0x33, 0x54, 0x0b, 0x43, 0xed, 0xcf, 0xac, 0x62,
    0xe4, 0xb3, 0x1c, 0xa9, 0xc9, 0x08, 0xe8, 0x95, 0x80, 0xdf, 0x94, 0xfa, 0x75, 0x8f, 0x3f, 0xa6,
    0x47, 0x07, 0xa7, 0xfc, 0xf3, 0x73, 0x17, 0xba, 0x83, 0x59, 0x3c, 0x19, 0xe6, 0x85, 0x4f, 0xa8,
    0x68, 0x6b, 0x81, 0xb2, 0x71, 0x64, 0xda, 0x8b, 0xf8, 0xeb, 0x0f, 0x4b, 0x70, 0x56, 0x9d, 0x35,
    0x1e, 0x24, 0x0e, 0x5e, 0x63, 0x58, 0xd1, 0xa2, 0x25, 0x22, 0x7c, 0x3b, 0x01, 0x21, 0x78, 0x87,
    0xd4, 0x00, 0x46, 0x57, 0x9f, 0xd3, 0x27, 0x52, 0x4c, 0x36, 0x02, 0xe7, 0xa0, 0xc4, 0xc8, 0x9e,
    0xea, 0xbf, 0x8a, 0xd2, 0x40, 0xc7, 0x38, 0xb5, 0xa3, 0xf7, 0xf2, 0xce, 0xf9, 0x61, 0x15, 0xa1,
    0xe0, 0xae, 0x5d, 0xa4, 0x9b, 0x34, 0x1a, 0x55, 0xad, 0x93, 0x32, 0x30, 0xf5, 0x8c, 0xb1, 0xe3,
    0x1d, 0xf6, 0xe2, 0x2e, 0x82, 0x66, 0xca, 0x60, 0xc0, 0x29, 0x23, 0xab, 0x0d, 0x53, 0x4e, 0x6f,
    0xd5, 0xdb, 0x37, 0x45, 0xde, 0xfd, 0x8e, 0x2f, 0x03, 0xff, 0x6a, 0x72, 0x6d, 0x6c, 0x5b, 0x51,
    0x8d, 0x1b, 0xaf, 0x92, 0xbb, 0xdd, 0xbc, 0x7f, 0x11, 0xd9, 0x5c, 0x41, 0x1f, 0x10, 0x5a, 0xd8,
    0x0a, 0xc1, 0x31, 0x88, 0xa5, 0xcd, 0x7b, 0xbd, 0x2d, 0x74, 0xd0, 0x12, 0xb8, 0xe5, 0xb4, 0xb0,
    0x89, 0x69, 0x97, 0x4a, 0x0c, 0x96, 0x77, 0x7e, 0x65, 0xb9, 0xf1, 0x09, 0xc5, 0x6e, 0xc6, 0x84,
    0x18, 0xf0, 0x7d, 0xec, 0x3a, 0xdc, 0x4d, 0x20, 0x79, 0xee, 0x5f, 0x3e, 0xd7, 0xcb, 0x39, 0x48,
];

/// AES S-box and inverse S-box (FIPS-197).
const AES_SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];
const AES_INV_SBOX: [u8; 256] = [
    0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb,
    0x7c, 0xe3, 0x39, 0x82, 0x9b, 0x2f, 0xff, 0x87, 0x34, 0x8e, 0x43, 0x44, 0xc4, 0xde, 0xe9, 0xcb,
    0x54, 0x7b, 0x94, 0x32, 0xa6, 0xc2, 0x23, 0x3d, 0xee, 0x4c, 0x95, 0x0b, 0x42, 0xfa, 0xc3, 0x4e,
    0x08, 0x2e, 0xa1, 0x66, 0x28, 0xd9, 0x24, 0xb2, 0x76, 0x5b, 0xa2, 0x49, 0x6d, 0x8b, 0xd1, 0x25,
    0x72, 0xf8, 0xf6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xd4, 0xa4, 0x5c, 0xcc, 0x5d, 0x65, 0xb6, 0x92,
    0x6c, 0x70, 0x48, 0x50, 0xfd, 0xed, 0xb9, 0xda, 0x5e, 0x15, 0x46, 0x57, 0xa7, 0x8d, 0x9d, 0x84,
    0x90, 0xd8, 0xab, 0x00, 0x8c, 0xbc, 0xd3, 0x0a, 0xf7, 0xe4, 0x58, 0x05, 0xb8, 0xb3, 0x45, 0x06,
    0xd0, 0x2c, 0x1e, 0x8f, 0xca, 0x3f, 0x0f, 0x02, 0xc1, 0xaf, 0xbd, 0x03, 0x01, 0x13, 0x8a, 0x6b,
    0x3a, 0x91, 0x11, 0x41, 0x4f, 0x67, 0xdc, 0xea, 0x97, 0xf2, 0xcf, 0xce, 0xf0, 0xb4, 0xe6, 0x73,
    0x96, 0xac, 0x74, 0x22, 0xe7, 0xad, 0x35, 0x85, 0xe2, 0xf9, 0x37, 0xe8, 0x1c, 0x75, 0xdf, 0x6e,
    0x47, 0xf1, 0x1a, 0x71, 0x1d, 0x29, 0xc5, 0x89, 0x6f, 0xb7, 0x62, 0x0e, 0xaa, 0x18, 0xbe, 0x1b,
    0xfc, 0x56, 0x3e, 0x4b, 0xc6, 0xd2, 0x79, 0x20, 0x9a, 0xdb, 0xc0, 0xfe, 0x78, 0xcd, 0x5a, 0xf4,
    0x1f, 0xdd, 0xa8, 0x33, 0x88, 0x07, 0xc7, 0x31, 0xb1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xec, 0x5f,
    0x60, 0x51, 0x7f, 0xa9, 0x19, 0xb5, 0x4a, 0x0d, 0x2d, 0xe5, 0x7a, 0x9f, 0x93, 0xc9, 0x9c, 0xef,
    0xa0, 0xe0, 0x3b, 0x4d, 0xae, 0x2a, 0xf5, 0xb0, 0xc8, 0xeb, 0xbb, 0x3c, 0x83, 0x53, 0x99, 0x61,
    0x17, 0x2b, 0x04, 0x7e, 0xba, 0x77, 0xd6, 0x26, 0xe1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0c, 0x7d,
];

/// 64x64 -> 128-bit polynomial (carry-less) multiply (PMULL.1Q).
#[inline]
pub fn poly_mul_64(a: u64, b: u64) -> u128 {
    let mut result: u128 = 0;
    for i in 0..64 {
        if (a >> i) & 1 != 0 {
            result ^= (b as u128) << i;
        }
    }
    result
}

/// Extract 32-bit element `e` from a 128-bit vector.
#[inline]
pub fn sha_elem(v: u128, e: u32) -> u32 {
    (v >> (e * 32)) as u32
}

/// Insert 32-bit element `e` into a 128-bit vector.
#[inline]
pub fn sha_set_elem(v: &mut u128, e: u32, x: u32) {
    let sh = e * 32;
    *v = (*v & !(0xFFFF_FFFFu128 << sh)) | ((x as u128) << sh);
}

/// SHAchoose: ((y EOR z) AND x) EOR z
#[inline]
pub fn sha_choose(x: u32, y: u32, z: u32) -> u32 {
    ((y ^ z) & x) ^ z
}

/// SHAmajority: (x AND y) OR ((x OR y) AND z)
#[inline]
pub fn sha_majority(x: u32, y: u32, z: u32) -> u32 {
    (x & y) | ((x | y) & z)
}

/// SHAparity: x EOR y EOR z
#[inline]
pub fn sha_parity(x: u32, y: u32, z: u32) -> u32 {
    x ^ y ^ z
}

/// SHA256 compression hash update (4 rounds). `part1` selects which 128-bit
/// half (X for SHA256H, Y for SHA256H2) is returned, per the ASL SHA256hash.
pub fn sha256_hash(x_in: u128, y_in: u128, w: u128, part1: bool) -> u128 {
    let mut x = x_in;
    let mut y = y_in;
    for e in 0..4 {
        let chs = sha_choose(sha_elem(y, 0), sha_elem(y, 1), sha_elem(y, 2));
        let maj = sha_majority(sha_elem(x, 0), sha_elem(x, 1), sha_elem(x, 2));
        // SIGMA1(Y<31:0>) = ROR(y0,6) ^ ROR(y0,11) ^ ROR(y0,25)
        let y0 = sha_elem(y, 0);
        let sigma1 = y0.rotate_right(6) ^ y0.rotate_right(11) ^ y0.rotate_right(25);
        let t = sha_elem(y, 3)
            .wrapping_add(sigma1)
            .wrapping_add(chs)
            .wrapping_add(sha_elem(w, e));
        // X<127:96> = t + X<127:96>
        let x3 = t.wrapping_add(sha_elem(x, 3));
        sha_set_elem(&mut x, 3, x3);
        // SIGMA0(X<31:0>) = ROR(x0,2) ^ ROR(x0,13) ^ ROR(x0,22)
        let x0 = sha_elem(x, 0);
        let sigma0 = x0.rotate_right(2) ^ x0.rotate_right(13) ^ x0.rotate_right(22);
        // Y<127:96> = t + SIGMA0(X<31:0>) + maj
        sha_set_elem(&mut y, 3, t.wrapping_add(sigma0).wrapping_add(maj));
        // <Y, X> = ROL(Y : X, 32) over the 256-bit concatenation (Y high, X low).
        let carry = (y >> 96) as u32; // Y<127:96>
        let new_y = (y << 32) | (x >> 96);
        let new_x = (x << 32) | (carry as u128);
        x = new_x;
        y = new_y;
    }
    if part1 { x } else { y }
}

/// SHA1 hash update (4 rounds) for SHA1C/SHA1P/SHA1M. `f` is the round
/// function (choose / parity / majority). Returns the new X (V[d]).
pub fn sha1_hash(x_in: u128, y_in: u32, w: u128, f: fn(u32, u32, u32) -> u32) -> u128 {
    let mut x = x_in;
    let mut y = y_in;
    for e in 0..4 {
        let t = f(sha_elem(x, 1), sha_elem(x, 2), sha_elem(x, 3));
        y = y
            .wrapping_add(sha_elem(x, 0).rotate_left(5))
            .wrapping_add(t)
            .wrapping_add(sha_elem(w, e));
        // X<63:32> = ROL(X<63:32>, 30)
        let x1 = sha_elem(x, 1).rotate_left(30);
        sha_set_elem(&mut x, 1, x1);
        // <Y, X> = ROL(Y : X, 32): Y is 32 bits, X is 128 bits (160-bit rotate).
        let new_y = sha_elem(x, 3); // X<127:96>
        let new_x = ((x & ((1u128 << 96) - 1)) << 32) | (y as u128); // X<95:0> : Y
        y = new_y;
        x = new_x;
    }
    x
}

pub fn sha1_schedule_0(x: u128, y: u128, z: u128) -> u128 {
    ((y << 64) | (x >> 64)) ^ x ^ z
}

pub fn sha1_schedule_1(x: u128, y: u128) -> u128 {
    let t = x ^ (y >> 32);
    let mut result = 0;
    for lane in 0..4 {
        sha_set_elem(&mut result, lane, sha_elem(t, lane).rotate_left(1));
    }
    result ^ (u128::from(sha_elem(t, 0).rotate_left(2)) << 96)
}

pub fn sha256_schedule_0(x: u128, y: u128) -> u128 {
    let t = (y << 96) | (x >> 32);
    let mut result = 0;
    for lane in 0..4 {
        let word = sha_elem(t, lane);
        let sigma = word.rotate_right(7) ^ word.rotate_right(18) ^ (word >> 3);
        sha_set_elem(&mut result, lane, sigma.wrapping_add(sha_elem(x, lane)));
    }
    result
}

pub fn sha256_schedule_1(x: u128, y: u128, z: u128) -> u128 {
    let t = (z << 96) | (y >> 32);
    let mut result = 0;
    for lane in 0..4 {
        let word = if lane < 2 {
            sha_elem(z, lane + 2)
        } else {
            sha_elem(result, lane - 2)
        };
        let sigma = word.rotate_right(17) ^ word.rotate_right(19) ^ (word >> 10);
        let sum = sigma
            .wrapping_add(sha_elem(x, lane))
            .wrapping_add(sha_elem(t, lane));
        sha_set_elem(&mut result, lane, sum);
    }
    result
}

/// Apply the SM4 S-box to each of the four bytes of a 32-bit word.
pub fn sm4_sub(x: u32) -> u32 {
    let b = x.to_le_bytes();
    u32::from_le_bytes([
        SM4_SBOX[b[0] as usize],
        SM4_SBOX[b[1] as usize],
        SM4_SBOX[b[2] as usize],
        SM4_SBOX[b[3] as usize],
    ])
}

/// One SM4 round transform (4 sub-rounds). `key_or_const` supplies the four
/// 32-bit round inputs (round keys for SM4E, constants for SM4EKEY). `enc`
/// selects the encryption linear transform (ROL 2/10/18/24) vs the key
/// expansion transform (ROL 13/23).
pub fn sm4_rounds(mut rr: u128, key_or_const: u128, enc: bool) -> u128 {
    for index in 0..4 {
        let k = (key_or_const >> (index * 32)) as u32;
        let mut intval = (rr >> 96) as u32 ^ (rr >> 64) as u32 ^ (rr >> 32) as u32 ^ k;
        intval = sm4_sub(intval);
        intval = if enc {
            intval
                ^ intval.rotate_left(2)
                ^ intval.rotate_left(10)
                ^ intval.rotate_left(18)
                ^ intval.rotate_left(24)
        } else {
            intval ^ intval.rotate_left(13) ^ intval.rotate_left(23)
        };
        intval ^= rr as u32; // EOR roundresult<31:0>
        rr = (rr >> 32) | ((intval as u128) << 96);
    }
    rr
}

/// SM3 TT1/TT2 round transforms. `sel`: 0=TT1A, 1=TT1B, 2=TT2A, 3=TT2B.
/// `i` is the immediate lane index selecting the word of Vm.
pub fn sm3_tt(vd: u128, vn: u128, vm: u128, i: u32, sel: u32) -> u128 {
    let word = |v: u128, k: u32| (v >> (32 * k)) as u32;
    let d0 = word(vd, 0);
    let d1 = word(vd, 1);
    let d2 = word(vd, 2);
    let d3 = word(vd, 3);
    let wj = word(vm, i);
    let vn3 = word(vn, 3);
    let (tt, rot, mix) = match sel {
        0b00 => {
            // SM3TT1A
            let ss2 = vn3 ^ d3.rotate_left(12);
            let tt1 = d1 ^ (d3 ^ d2);
            (
                tt1.wrapping_add(d0).wrapping_add(ss2).wrapping_add(wj),
                9u32,
                false,
            )
        }
        0b01 => {
            // SM3TT1B (majority)
            let ss2 = vn3 ^ d3.rotate_left(12);
            let tt1 = (d3 & d1) | (d3 & d2) | (d1 & d2);
            (
                tt1.wrapping_add(d0).wrapping_add(ss2).wrapping_add(wj),
                9,
                false,
            )
        }
        0b10 => {
            // SM3TT2A
            let tt2 = d1 ^ (d3 ^ d2);
            (
                tt2.wrapping_add(d0).wrapping_add(vn3).wrapping_add(wj),
                19,
                true,
            )
        }
        _ => {
            // SM3TT2B
            let tt2 = (d3 & d2) | ((!d3) & d1);
            (
                tt2.wrapping_add(d0).wrapping_add(vn3).wrapping_add(wj),
                19,
                true,
            )
        }
    };
    let r0 = d1;
    let r1 = d2.rotate_left(rot);
    let r2 = d3;
    let r3 = if mix {
        tt ^ tt.rotate_left(9) ^ tt.rotate_left(17)
    } else {
        tt
    };
    (r0 as u128) | ((r1 as u128) << 32) | ((r2 as u128) << 64) | ((r3 as u128) << 96)
}

/// SM3PARTW1 message expansion.
pub fn sm3_partw1(vd: u128, vn: u128, vm: u128) -> u128 {
    let word = |v: u128, k: u32| (v >> (32 * k)) as u32;
    let vdn = vd ^ vn;
    let mut w = [0u32; 4];
    w[0] = word(vdn, 0) ^ word(vm, 1).rotate_left(15);
    w[1] = word(vdn, 1) ^ word(vm, 2).rotate_left(15);
    w[2] = word(vdn, 2) ^ word(vm, 3).rotate_left(15);
    for i in 0..4 {
        if i == 3 {
            w[3] = word(vdn, 3) ^ w[0].rotate_left(15);
        }
        w[i] = w[i] ^ w[i].rotate_left(15) ^ w[i].rotate_left(23);
    }
    (w[0] as u128) | ((w[1] as u128) << 32) | ((w[2] as u128) << 64) | ((w[3] as u128) << 96)
}

/// SM3PARTW2 message expansion.
pub fn sm3_partw2(vd: u128, vn: u128, vm: u128) -> u128 {
    let word = |v: u128, k: u32| (v >> (32 * k)) as u32;
    let mut tmp = [0u32; 4];
    for k in 0..4 {
        tmp[k as usize] = word(vn, k) ^ word(vm, k).rotate_left(7);
    }
    let mut r = [0u32; 4];
    for k in 0..4 {
        r[k] = word(vd, k as u32) ^ tmp[k];
    }
    let mut tmp2 = tmp[0].rotate_left(15);
    tmp2 = tmp2 ^ tmp2.rotate_left(15) ^ tmp2.rotate_left(23);
    r[3] ^= tmp2;
    (r[0] as u128) | ((r[1] as u128) << 32) | ((r[2] as u128) << 64) | ((r[3] as u128) << 96)
}

/// GF(2^8) multiply with the AES reduction polynomial (0x11b).
#[inline]
pub fn aes_gmul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    for _ in 0..8 {
        if b & 1 != 0 {
            p ^= a;
        }
        let hi = a & 0x80;
        a <<= 1;
        if hi != 0 {
            a ^= 0x1b;
        }
        b >>= 1;
    }
    p
}

#[inline]
pub fn aes_sub_bytes(state: u128, inverse: bool) -> u128 {
    let table = if inverse { &AES_INV_SBOX } else { &AES_SBOX };
    let mut b = state.to_le_bytes();
    for x in b.iter_mut() {
        *x = table[*x as usize];
    }
    u128::from_le_bytes(b)
}

/// AES ShiftRows on the column-major 16-byte state (or InvShiftRows).
#[inline]
pub fn aes_shift_rows(state: u128, inverse: bool) -> u128 {
    let s = state.to_le_bytes();
    let mut out = [0u8; 16];
    for r in 0..4usize {
        for c in 0..4usize {
            let src_c = if inverse {
                (c + 4 - r) % 4
            } else {
                (c + r) % 4
            };
            out[c * 4 + r] = s[src_c * 4 + r];
        }
    }
    u128::from_le_bytes(out)
}

/// AES MixColumns (or InvMixColumns) on the column-major 16-byte state.
#[inline]
pub fn aes_mix_columns(state: u128, inverse: bool) -> u128 {
    let s = state.to_le_bytes();
    let mut out = [0u8; 16];
    for c in 0..4usize {
        let a = [s[c * 4], s[c * 4 + 1], s[c * 4 + 2], s[c * 4 + 3]];
        let col = if inverse {
            [
                aes_gmul(a[0], 14) ^ aes_gmul(a[1], 11) ^ aes_gmul(a[2], 13) ^ aes_gmul(a[3], 9),
                aes_gmul(a[0], 9) ^ aes_gmul(a[1], 14) ^ aes_gmul(a[2], 11) ^ aes_gmul(a[3], 13),
                aes_gmul(a[0], 13) ^ aes_gmul(a[1], 9) ^ aes_gmul(a[2], 14) ^ aes_gmul(a[3], 11),
                aes_gmul(a[0], 11) ^ aes_gmul(a[1], 13) ^ aes_gmul(a[2], 9) ^ aes_gmul(a[3], 14),
            ]
        } else {
            [
                aes_gmul(a[0], 2) ^ aes_gmul(a[1], 3) ^ a[2] ^ a[3],
                a[0] ^ aes_gmul(a[1], 2) ^ aes_gmul(a[2], 3) ^ a[3],
                a[0] ^ a[1] ^ aes_gmul(a[2], 2) ^ aes_gmul(a[3], 3),
                aes_gmul(a[0], 3) ^ a[1] ^ a[2] ^ aes_gmul(a[3], 2),
            ]
        };
        out[c * 4..c * 4 + 4].copy_from_slice(&col);
    }
    u128::from_le_bytes(out)
}
