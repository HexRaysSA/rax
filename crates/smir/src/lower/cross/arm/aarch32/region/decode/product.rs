//! Advanced SIMD operations of the optional extensions that add up products
//! or combine complex numbers. The A32 and T32 encodings are the same.

use super::super::vector::{Complex, Product, Vector};
use super::Decoder;
use rax_model_arm::decoder::aarch32::{BfloatFields, ProductShape};
use rax_model_arm::decoder::{Aarch32Decoder, Mnemonic};

impl Decoder<'_> {
    /// VCADD and VCMLA.
    pub(super) fn complex_numbers(&self) -> Option<Vector> {
        let fields = Aarch32Decoder::complex_simd_fields(self.raw)?.ok()?;
        let op = match (fields.mnemonic, fields.rotation) {
            (Mnemonic::VCADD, 1) => Complex::Fcadd90,
            (Mnemonic::VCADD, _) => Complex::Fcadd270,
            (_, 0) => Complex::Fcmla0,
            (_, 1) => Complex::Fcmla90,
            (_, 2) => Complex::Fcmla180,
            _ => Complex::Fcmla270,
        };
        Some(Vector::Complex {
            op,
            size: fields.element_bits.ilog2() as u8 - 3,
            quad: fields.registers == 2,
            d: fields.d,
            n: fields.n,
            m: fields.m,
            lane: fields.index,
        })
    }

    /// VSDOT, VUDOT, VUSDOT, VSUDOT, VSMMLA, VUMMLA and VUSMMLA.
    pub(super) fn byte_products(&self) -> Option<Vector> {
        let fields = Aarch32Decoder::int8_product_fields(self.raw)?.ok()?;
        let op = match fields.mnemonic {
            Mnemonic::VSDOT => Product::Sdot,
            Mnemonic::VUDOT => Product::Udot,
            Mnemonic::VUSDOT => Product::Usdot,
            Mnemonic::VSUDOT => Product::Sudot,
            Mnemonic::VSMMLA => Product::Smmla,
            Mnemonic::VUMMLA => Product::Ummla,
            Mnemonic::VUSMMLA => Product::Usmmla,
            _ => return None,
        };
        let (quad, lane) = match fields.shape {
            ProductShape::Dot { registers, index } => (registers == 2, index),
            ProductShape::Matrix => (true, None),
        };
        Some(Vector::Product {
            op,
            quad,
            d: fields.d,
            n: fields.n,
            m: fields.m,
            lane,
        })
    }

    /// The BF16 forms of VDOT, VMMLA, VFMAB and VFMAT.
    pub(super) fn brain_products(&self) -> Option<Vector> {
        let product = |op: Product, quad: bool, registers: [u8; 3], lane: Option<u8>| {
            let [d, n, m] = registers;
            Some(Vector::Product {
                op,
                quad,
                d,
                n,
                m,
                lane,
            })
        };
        match Aarch32Decoder::bfloat_fields(self.raw)?.ok()? {
            BfloatFields::Dot {
                d,
                n,
                m,
                registers,
                index,
            } => product(Product::Bfdot, registers == 2, [d, n, m], index),
            BfloatFields::Matrix { d, n, m } => product(Product::Bfmmla, true, [d, n, m], None),
            BfloatFields::WideningFma {
                d,
                n,
                m,
                index,
                top,
            } => {
                let op = if top {
                    Product::Bfmlalt
                } else {
                    Product::Bfmlalb
                };
                product(op, true, [d, n, m], index)
            }
            BfloatFields::ScalarConvert { .. } | BfloatFields::VectorConvert { .. } => None,
        }
    }
}
