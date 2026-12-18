use super::*;

impl RiscVCpu {
    pub(super) fn execute(&mut self, insn: &Insn, pc: u64) -> Result<RiscVExit, Trap> {
        // Default fall-through PC; control-flow ops override.
        self.pc = pc.wrapping_add(insn.len as u64) & self.xmask();

        if insn.op.is_fp() {
            return self.exec_fp(insn, pc);
        }

        let rd = insn.rd;
        let rs1 = insn.rs1;
        let rs2 = insn.rs2;
        let a = self.x(rs1);
        let b = self.x(rs2);
        let imm = insn.imm as u64;

        match insn.op {
            // ---- LUI / AUIPC ----
            Op::Lui => self.set_x(rd, imm),
            Op::Auipc => self.set_x(rd, pc.wrapping_add(imm)),

            // ---- jumps ----
            Op::Jal => {
                let target = pc.wrapping_add(imm);
                if self.cfg.isa.c == false && target & 0b11 != 0 {
                    return Err(Trap {
                        cause: cause::INSTR_MISALIGNED,
                        tval: target,
                    });
                }
                self.set_x(rd, pc.wrapping_add(insn.len as u64));
                self.pc = target & self.xmask();
            }
            Op::Jalr => {
                let target = a.wrapping_add(imm) & !1;
                if self.cfg.isa.c == false && target & 0b11 != 0 {
                    return Err(Trap {
                        cause: cause::INSTR_MISALIGNED,
                        tval: target,
                    });
                }
                self.set_x(rd, pc.wrapping_add(insn.len as u64));
                self.pc = target & self.xmask();
            }

            // ---- branches ----
            Op::Beq => self.branch(self.sx(a) == self.sx(b), pc, imm)?,
            Op::Bne => self.branch(self.sx(a) != self.sx(b), pc, imm)?,
            Op::Blt => self.branch(self.sx(a) < self.sx(b), pc, imm)?,
            Op::Bge => self.branch(self.sx(a) >= self.sx(b), pc, imm)?,
            Op::Bltu => self.branch(a < b, pc, imm)?,
            Op::Bgeu => self.branch(a >= b, pc, imm)?,

            // ---- loads ----
            Op::Lb => self.load(rd, a, imm, 1, true)?,
            Op::Lh => self.load(rd, a, imm, 2, true)?,
            Op::Lw => self.load(rd, a, imm, 4, true)?,
            Op::Ld => self.load(rd, a, imm, 8, true)?,
            Op::LdPair => self.load_pair(rd, a, imm)?,
            Op::Lbu => self.load(rd, a, imm, 1, false)?,
            Op::Lhu => self.load(rd, a, imm, 2, false)?,
            Op::Lwu => self.load(rd, a, imm, 4, false)?,

            // ---- stores ----
            Op::Sb => self.store(a, imm, b, 1)?,
            Op::Sh => self.store(a, imm, b, 2)?,
            Op::Sw => self.store(a, imm, b, 4)?,
            Op::Sd => self.store(a, imm, b, 8)?,
            Op::SdPair => self.store_pair(a, imm, rs2)?,

            // ---- OP-IMM ----
            Op::Addi => self.set_x(rd, a.wrapping_add(imm)),
            Op::Slti => self.set_x(rd, (self.sx(a) < imm as i64) as u64),
            Op::Sltiu => self.set_x(rd, ((a & self.xmask()) < (imm & self.xmask())) as u64),
            Op::Xori => self.set_x(rd, a ^ imm),
            Op::Ori => self.set_x(rd, a | imm),
            Op::Andi => self.set_x(rd, a & imm),
            Op::Slli => self.set_x(rd, self.sll(a, imm)),
            Op::Srli => self.set_x(rd, self.srl(a, imm)),
            Op::Srai => self.set_x(rd, self.sra(a, imm)),

            // ---- OP ----
            Op::Add => self.set_x(rd, a.wrapping_add(b)),
            Op::Sub => self.set_x(rd, a.wrapping_sub(b)),
            Op::Sll => self.set_x(rd, self.sll(a, b)),
            Op::Slt => self.set_x(rd, (self.sx(a) < self.sx(b)) as u64),
            Op::Sltu => self.set_x(rd, (a < b) as u64),
            Op::Xor => self.set_x(rd, a ^ b),
            Op::Srl => self.set_x(rd, self.srl(a, b)),
            Op::Sra => self.set_x(rd, self.sra(a, b)),
            Op::Or => self.set_x(rd, a | b),
            Op::And => self.set_x(rd, a & b),

            // ---- OP-IMM-32 (RV64) ----
            Op::Addiw => self.set_x(rd, word((a as u32).wrapping_add(imm as u32))),
            Op::Slliw => self.set_x(rd, word((a as u32) << (imm & 0x1f))),
            Op::Srliw => self.set_x(rd, word((a as u32) >> (imm & 0x1f))),
            Op::Sraiw => self.set_x(rd, word(((a as u32 as i32) >> (imm & 0x1f)) as u32)),

            // ---- OP-32 (RV64) ----
            Op::Addw => self.set_x(rd, word((a as u32).wrapping_add(b as u32))),
            Op::Subw => self.set_x(rd, word((a as u32).wrapping_sub(b as u32))),
            Op::Sllw => self.set_x(rd, word((a as u32) << (b & 0x1f))),
            Op::Sltw => self.set_x(rd, ((a as u32 as i32) < (b as u32 as i32)) as u64),
            Op::Srlw => self.set_x(rd, word((a as u32) >> (b & 0x1f))),
            Op::Sraw => self.set_x(rd, word(((a as u32 as i32) >> (b & 0x1f)) as u32)),

            // ---- FENCE / system ----
            Op::FenceI => {
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                #[cfg(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                self.jit.invalidate_code_caches();
            }
            Op::Fence => {
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            }
            Op::Pause => {
                std::hint::spin_loop();
            }
            Op::NtlP1
            | Op::NtlPall
            | Op::NtlS1
            | Op::NtlAll
            | Op::PrefetchI
            | Op::PrefetchR
            | Op::PrefetchW => {}
            // Flush JIT fast-TLB on any address-space fence so stale host pointers cannot survive.
            Op::SfenceVma | Op::SinvalVma | Op::HfenceGvma | Op::HinvalGvma => {
                if self.priv_ == Priv::User || self.supervisor_translation_trapped() {
                    return Err(Trap::illegal(insn.raw));
                }
                #[cfg(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                self.jit.invalidate_code_caches();
            }
            Op::SfenceWInval | Op::SfenceInvalIr | Op::HfenceVvma | Op::HinvalVvma => {
                if self.priv_ == Priv::User {
                    return Err(Trap::illegal(insn.raw));
                }
            }
            Op::CboInval | Op::CboClean | Op::CboFlush => self.manage_cache_block(a)?,
            Op::CboZero => self.zero_cache_block(a)?,
            Op::Ecall => {
                self.pc = pc; // leave PC at the ECALL for the handler/embedder
                let trap = Trap {
                    cause: match self.priv_ {
                        Priv::User => cause::ECALL_U,
                        Priv::Supervisor => cause::ECALL_S,
                        Priv::Machine => cause::ECALL_M,
                    },
                    tval: 0,
                };
                let _ = trap;
                return Ok(RiscVExit::Ecall);
            }
            Op::Ebreak => {
                self.pc = pc;
                return Ok(RiscVExit::Ebreak);
            }
            Op::CmPush | Op::CmPop | Op::CmPopRetz | Op::CmPopRet => {
                self.exec_zcmp_stack(insn, pc)?
            }
            Op::CmMvsa01 => {
                self.set_x(rd, self.x(10));
                self.set_x(rs1, self.x(11));
            }
            Op::CmMva01s => {
                self.set_x(10, self.x(rd));
                self.set_x(11, self.x(rs1));
            }
            Op::CmJt | Op::CmJalt => self.exec_zcmt(insn, pc)?,
            Op::HlvB => self.load(rd, a, 0, 1, true)?,
            Op::HlvBu => self.load(rd, a, 0, 1, false)?,
            Op::HlvH => self.load(rd, a, 0, 2, true)?,
            Op::HlvHu | Op::HlvxHu => self.load(rd, a, 0, 2, false)?,
            Op::HlvW => self.load(rd, a, 0, 4, true)?,
            Op::HlvWu | Op::HlvxWu => self.load(rd, a, 0, 4, false)?,
            Op::HlvD => self.load(rd, a, 0, 8, true)?,
            Op::HsvB => self.store(a, 0, b, 1)?,
            Op::HsvH => self.store(a, 0, b, 2)?,
            Op::HsvW => self.store(a, 0, b, 4)?,
            Op::HsvD => self.store(a, 0, b, 8)?,
            Op::NdsLbgp => self.load(rd, a, imm, 1, true)?,
            Op::NdsLbugp => self.load(rd, a, imm, 1, false)?,
            Op::NdsLhgp => self.load(rd, a, imm, 2, true)?,
            Op::NdsLhugp => self.load(rd, a, imm, 2, false)?,
            Op::NdsLwgp => self.load(rd, a, imm, 4, true)?,
            Op::NdsLwugp => self.load(rd, a, imm, 4, false)?,
            Op::NdsLdgp => self.load(rd, a, imm, 8, true)?,
            Op::NdsSbgp => self.store(a, imm, b, 1)?,
            Op::NdsShgp => self.store(a, imm, b, 2)?,
            Op::NdsSwgp => self.store(a, imm, b, 4)?,
            Op::NdsSdgp => self.store(a, imm, b, 8)?,
            Op::NdsAddigp => self.set_x(rd, a.wrapping_add(imm)),
            Op::NdsBfoz | Op::NdsBfos => {
                self.set_x(
                    rd,
                    andes_bitfield(a, rs2, imm as u8, matches!(insn.op, Op::NdsBfos)),
                );
            }
            Op::NdsBbc => self.branch(((a >> rs2) & 1) == 0, pc, imm)?,
            Op::NdsBbs => self.branch(((a >> rs2) & 1) != 0, pc, imm)?,
            Op::NdsBeqc => self.branch((a & self.xmask()) == rs2 as u64, pc, imm)?,
            Op::NdsBnec => self.branch((a & self.xmask()) != rs2 as u64, pc, imm)?,
            Op::NdsLeaH => self.set_x(rd, a.wrapping_add(b << 1)),
            Op::NdsLeaW => self.set_x(rd, a.wrapping_add(b << 2)),
            Op::NdsLeaD => self.set_x(rd, a.wrapping_add(b << 3)),
            Op::NdsLeaBZe => self.set_x(rd, a.wrapping_add(b as u32 as u64)),
            Op::NdsLeaHZe => self.set_x(rd, a.wrapping_add((b as u32 as u64) << 1)),
            Op::NdsLeaWZe => self.set_x(rd, a.wrapping_add((b as u32 as u64) << 2)),
            Op::NdsLeaDZe => self.set_x(rd, a.wrapping_add((b as u32 as u64) << 3)),
            Op::NdsFfb | Op::NdsFfmism | Op::NdsFfzmism | Op::NdsFlmism => {
                self.set_x(rd, andes_byte_scan(insn.op, a, b, self.rv32()))
            }
            Op::ThDcacheCall
            | Op::ThDcacheCiall
            | Op::ThDcacheIall
            | Op::ThDcacheCpa
            | Op::ThDcacheCipa
            | Op::ThDcacheIpa
            | Op::ThDcacheCva
            | Op::ThDcacheCiva
            | Op::ThDcacheIva
            | Op::ThDcacheCsw
            | Op::ThDcacheCisw
            | Op::ThDcacheIsw
            | Op::ThDcacheCpal1
            | Op::ThDcacheCval1
            | Op::ThIcacheIall
            | Op::ThIcacheIalls
            | Op::ThIcacheIpa
            | Op::ThIcacheIva
            | Op::ThL2cacheCall
            | Op::ThL2cacheCiall
            | Op::ThL2cacheIall
            | Op::ThSfenceVmas
            | Op::ThSync
            | Op::ThSyncS
            | Op::ThSyncI
            | Op::ThSyncIS
            | Op::ThIpush
            | Op::ThIpop => {}
            Op::ThAddsl => self.set_x(rd, a.wrapping_add(b.wrapping_shl(insn.imm as u32))),
            Op::ThSrri => self.set_x(rd, self.ror(a, imm)),
            Op::ThSrriw => self.set_x(rd, word((a as u32).rotate_right((imm & 0x1f) as u32))),
            Op::ThExt | Op::ThExtu => {
                self.set_x(
                    rd,
                    thead_extract(
                        a,
                        rs2,
                        insn.imm as u8,
                        self.xbits(),
                        matches!(insn.op, Op::ThExt),
                    ),
                );
            }
            Op::ThFf0 => self.set_x(rd, thead_ff(a, self.xbits(), false)),
            Op::ThFf1 => self.set_x(rd, thead_ff(a, self.xbits(), true)),
            Op::ThRev => self.set_x(rd, rev8(a, self.rv32())),
            Op::ThRevw => self.set_x(rd, (a as u32).swap_bytes() as u64),
            Op::ThTstNbz => self.set_x(rd, thead_tstnbz(a, self.rv32())),
            Op::ThTst => {
                let bit = if imm < self.xbits() as u64 {
                    (a >> imm) & 1
                } else {
                    0
                };
                self.set_x(rd, bit);
            }
            Op::ThMveqz => self.set_x(rd, if b == 0 { a } else { self.x(rd) }),
            Op::ThMvnez => self.set_x(rd, if b != 0 { a } else { self.x(rd) }),
            Op::ThMula | Op::ThMuls | Op::ThMulah | Op::ThMulsh | Op::ThMulaw | Op::ThMulsw => {
                self.set_x(rd, thead_mac(insn.op, self.x(rd), a, b));
            }
            Op::ThFmvHwX => {
                let old = self.f(rd) & 0x0000_0000_ffff_ffff;
                self.set_f(rd, old | ((a & 0xffff_ffff) << 32));
            }
            Op::ThFmvXHw => self.set_x(rd, (self.f(rs1) >> 32) & 0xffff_ffff),
            Op::ThAndn => self.set_x(rd, a & !b),
            Op::ThOrn => self.set_x(rd, a | !b),
            Op::ThXorn => self.set_x(rd, !(a ^ b)),
            Op::ThPackl => self.set_x(rd, thead_packl(a, b, self.xbits())),
            Op::ThPackh => self.set_x(rd, ((b & 0xff) << 8) | (a & 0xff)),
            Op::ThPackhl => self.set_x(rd, thead_packhl(a, b, self.xbits())),
            op if thead_auto_mem(op).is_some() => self.exec_thead_auto_mem(insn)?,
            op if thead_reg_mem(op).is_some() => self.exec_thead_reg_mem(insn)?,
            op if thead_pair_mem(op).is_some() => self.exec_thead_pair_mem(insn)?,
            op if thead_fmem(op).is_some() => self.exec_thead_fmem(insn)?,
            Op::H3Block => return Ok(RiscVExit::Wfi),
            Op::H3Unblock => {}
            Op::H3Bextm => {
                let nbits = imm & 0xf;
                let mask = (1u64 << nbits) - 1;
                self.set_x(rd, (a >> (b & 0x1f)) & mask);
            }
            Op::H3Bextmi => {
                let nbits = imm & 0xf;
                let mask = (1u64 << nbits) - 1;
                self.set_x(rd, (a >> (rs2 as u64)) & mask);
            }
            Op::Wfi => {
                // U-mode WFI is optional. Intercept S-mode WFI immediately
                // when TW is set, including with a locally enabled interrupt.
                if self.priv_ == Priv::User
                    || (self.priv_ == Priv::Supervisor && self.mstatus & MSTATUS_TW != 0)
                {
                    return Err(Trap::illegal(insn.raw));
                }
                return Ok(if self.locally_enabled_interrupt_pending() {
                    RiscVExit::Continue
                } else {
                    RiscVExit::Wfi
                });
            }
            Op::WrsNto | Op::WrsSto => {}
            Op::Uret | Op::SfenceVm => return Err(Trap::illegal(insn.raw)),
            Op::Mret => {
                // MRET is an M-mode instruction: any lower privilege raises an
                // illegal-instruction exception (Privileged ISA §3.3.2).
                if self.priv_ != Priv::Machine {
                    return Err(Trap::illegal(insn.raw));
                }
                self.mret()
            }
            Op::Sret => self.sret(insn)?,

            // ---- Zicsr ----
            Op::Csrrw | Op::Csrrs | Op::Csrrc | Op::Csrrwi | Op::Csrrsi | Op::Csrrci => {
                self.exec_csr(insn)?
            }

            // ---- M ----
            Op::Mul => self.set_x(rd, a.wrapping_mul(b)),
            Op::Mulh => self.set_x(rd, self.mulh(a, b)),
            Op::Mulhsu => self.set_x(rd, self.mulhsu(a, b)),
            Op::Mulhu => self.set_x(rd, self.mulhu(a, b)),
            Op::Div => self.set_x(rd, self.div(a, b)),
            Op::Divu => self.set_x(rd, self.divu(a, b)),
            Op::Rem => self.set_x(rd, self.rem(a, b)),
            Op::Remu => self.set_x(rd, self.remu(a, b)),
            Op::Mulw => self.set_x(rd, word((a as u32).wrapping_mul(b as u32))),
            Op::Divw => self.set_x(rd, divw(a as u32, b as u32, true, false)),
            Op::Divuw => self.set_x(rd, divw(a as u32, b as u32, false, false)),
            Op::Remw => self.set_x(rd, divw(a as u32, b as u32, true, true)),
            Op::Remuw => self.set_x(rd, divw(a as u32, b as u32, false, true)),

            // ---- A ----
            Op::LrW | Op::LrD | Op::ScW | Op::ScD => self.exec_lrsc(insn)?,
            Op::AmoswapW
            | Op::AmoaddW
            | Op::AmoxorW
            | Op::AmoandW
            | Op::AmoorW
            | Op::AmominW
            | Op::AmomaxW
            | Op::AmominuW
            | Op::AmomaxuW
            | Op::AmoswapD
            | Op::AmoaddD
            | Op::AmoxorD
            | Op::AmoandD
            | Op::AmoorD
            | Op::AmominD
            | Op::AmomaxD
            | Op::AmominuD
            | Op::AmomaxuD => self.exec_amo(insn)?,
            Op::AmocasW | Op::AmocasD | Op::AmocasQ => self.exec_amocas(insn)?,

            // ---- Zba ----
            Op::Sh1add => self.set_x(rd, (a << 1).wrapping_add(b)),
            Op::Sh2add => self.set_x(rd, (a << 2).wrapping_add(b)),
            Op::Sh3add => self.set_x(rd, (a << 3).wrapping_add(b)),
            Op::AddUw => self.set_x(rd, (a & 0xffff_ffff).wrapping_add(b)),
            Op::Sh1addUw => self.set_x(rd, ((a & 0xffff_ffff) << 1).wrapping_add(b)),
            Op::Sh2addUw => self.set_x(rd, ((a & 0xffff_ffff) << 2).wrapping_add(b)),
            Op::Sh3addUw => self.set_x(rd, ((a & 0xffff_ffff) << 3).wrapping_add(b)),
            Op::SlliUw => self.set_x(rd, (a & 0xffff_ffff) << (imm & 0x3f)),

            // ---- Zbb ----
            Op::Andn => self.set_x(rd, a & !b),
            Op::Orn => self.set_x(rd, a | !b),
            Op::Xnor => self.set_x(rd, !(a ^ b)),
            Op::Clz => self.set_x(rd, self.clz(a)),
            Op::Ctz => self.set_x(rd, self.ctz(a)),
            Op::Cpop => self.set_x(rd, (a & self.xmask()).count_ones() as u64),
            Op::Max => self.set_x(rd, if self.sx(a) >= self.sx(b) { a } else { b }),
            Op::Maxu => self.set_x(rd, if a >= b { a } else { b }),
            Op::Min => self.set_x(rd, if self.sx(a) <= self.sx(b) { a } else { b }),
            Op::Minu => self.set_x(rd, if a <= b { a } else { b }),
            Op::SextB => self.set_x(rd, a as u8 as i8 as i64 as u64),
            Op::SextH => self.set_x(rd, a as u16 as i16 as i64 as u64),
            Op::ZextH => self.set_x(rd, a & 0xffff),
            Op::Rol => self.set_x(rd, self.rol(a, b)),
            Op::Ror => self.set_x(rd, self.ror(a, b)),
            Op::Rori => self.set_x(rd, self.ror(a, imm)),
            Op::Orcb => self.set_x(rd, orc_b(a, self.xmask())),
            Op::Rev8 => self.set_x(rd, rev8(a, self.rv32())),
            Op::Clzw => self.set_x(rd, ((a as u32).leading_zeros()) as u64),
            Op::Ctzw => self.set_x(rd, clz_ctz_w(a as u32, true)),
            Op::Cpopw => self.set_x(rd, (a as u32).count_ones() as u64),
            Op::Rolw => self.set_x(rd, word((a as u32).rotate_left((b & 0x1f) as u32))),
            Op::Rorw => self.set_x(rd, word((a as u32).rotate_right((b & 0x1f) as u32))),
            Op::Roriw => self.set_x(rd, word((a as u32).rotate_right((imm & 0x1f) as u32))),

            // ---- Zbc ----
            Op::Clmul => self.set_x(rd, clmul(a, b, self.xbits())),
            Op::Clmulh => self.set_x(rd, clmulh(a, b, self.xbits())),
            Op::Clmulr => self.set_x(rd, clmulr(a, b, self.xbits())),

            // ---- Zbs ----
            Op::Bclr => self.set_x(rd, a & !(1u64 << (b & (self.xbits() as u64 - 1)))),
            Op::Bclri => self.set_x(rd, a & !(1u64 << (imm & (self.xbits() as u64 - 1)))),
            Op::Bext => self.set_x(rd, (a >> (b & (self.xbits() as u64 - 1))) & 1),
            Op::Bexti => self.set_x(rd, (a >> (imm & (self.xbits() as u64 - 1))) & 1),
            Op::Binv => self.set_x(rd, a ^ (1u64 << (b & (self.xbits() as u64 - 1)))),
            Op::Binvi => self.set_x(rd, a ^ (1u64 << (imm & (self.xbits() as u64 - 1)))),
            Op::Bset => self.set_x(rd, a | (1u64 << (b & (self.xbits() as u64 - 1)))),
            Op::Bseti => self.set_x(rd, a | (1u64 << (imm & (self.xbits() as u64 - 1)))),

            // ---- Xsoteria (Google Soteria/GSC vendor extension, RV32) ----
            // `a` is held zero-extended to 32 bits on RV32; results are masked
            // back to XLEN by `set_x`. Shift amounts and grev control take the
            // low 5 bits (XLEN=32 => log2(32)=5), matching the bitmanip GREV.
            Op::Grev => self.set_x(rd, grev32(a as u32, (b & 31) as u32) as u64),
            Op::Grevi => self.set_x(rd, grev32(a as u32, (imm & 31) as u32) as u64),
            Op::Bitc => self.set_x(rd, a & !(1u64 << (b & 31))),
            Op::Bitci => self.set_x(rd, a & !(1u64 << (imm & 31))),
            Op::Bits => self.set_x(rd, a | (1u64 << (b & 31))),
            Op::Bitsi => self.set_x(rd, a | (1u64 << (imm & 31))),
            Op::Pcnt => self.set_x(rd, (a as u32).count_ones() as u64),
            Op::Fls => self.set_x(rd, fls32(a as u32)),

            // ---- Zicond ----
            Op::CzeroEqz => self.set_x(rd, if b == 0 { 0 } else { a }),
            Op::CzeroNez => self.set_x(rd, if b != 0 { 0 } else { a }),

            // ---- Zbkb ----
            Op::Pack => {
                let half = self.xbits() / 2;
                let mask = (1u64 << half) - 1;
                self.set_x(rd, ((b & mask) << half) | (a & mask));
            }
            Op::Packh => self.set_x(rd, ((b & 0xff) << 8) | (a & 0xff)),
            Op::Packw => self.set_x(rd, word((((b & 0xffff) << 16) | (a & 0xffff)) as u32)),
            Op::Brev8 => self.set_x(rd, brev8(a) & self.xmask()),
            Op::Zip => self.set_x(rd, zip32(a as u32) as u64),
            Op::Unzip => self.set_x(rd, unzip32(a as u32) as u64),

            // ---- Zbkx ----
            Op::Xperm4 => self.set_x(rd, crypto::xperm4(a, b, self.xbits())),
            Op::Xperm8 => self.set_x(rd, crypto::xperm8(a, b, self.xbits())),

            // ---- Zknh (SHA) ----
            Op::Sha256Sig0 => self.set_x(rd, crypto::sha256sig0(a)),
            Op::Sha256Sig1 => self.set_x(rd, crypto::sha256sig1(a)),
            Op::Sha256Sum0 => self.set_x(rd, crypto::sha256sum0(a)),
            Op::Sha256Sum1 => self.set_x(rd, crypto::sha256sum1(a)),
            Op::Sha512Sig0 => self.set_x(rd, crypto::sha512sig0(a)),
            Op::Sha512Sig1 => self.set_x(rd, crypto::sha512sig1(a)),
            Op::Sha512Sum0 => self.set_x(rd, crypto::sha512sum0(a)),
            Op::Sha512Sum1 => self.set_x(rd, crypto::sha512sum1(a)),
            Op::Sha512Sig0l => self.set_x(rd, crypto::sha512sig0l(a, b)),
            Op::Sha512Sig0h => self.set_x(rd, crypto::sha512sig0h(a, b)),
            Op::Sha512Sig1l => self.set_x(rd, crypto::sha512sig1l(a, b)),
            Op::Sha512Sig1h => self.set_x(rd, crypto::sha512sig1h(a, b)),
            Op::Sha512Sum0r => self.set_x(rd, crypto::sha512sum0r(a, b)),
            Op::Sha512Sum1r => self.set_x(rd, crypto::sha512sum1r(a, b)),

            // ---- Zksh (SM3) ----
            Op::Sm3p0 => self.set_x(rd, crypto::sm3p0(a)),
            Op::Sm3p1 => self.set_x(rd, crypto::sm3p1(a)),

            // ---- Zksed (SM4) ----
            Op::Sm4ed => self.set_x(rd, crypto::sm4ed(a, b, (insn.raw >> 30) & 3)),
            Op::Sm4ks => self.set_x(rd, crypto::sm4ks(a, b, (insn.raw >> 30) & 3)),

            // ---- Zkne / Zknd (AES) ----
            Op::Aes32esi => self.set_x(rd, crypto::aes32esi(a, b, (insn.raw >> 30) & 3)),
            Op::Aes32esmi => self.set_x(rd, crypto::aes32esmi(a, b, (insn.raw >> 30) & 3)),
            Op::Aes32dsi => self.set_x(rd, crypto::aes32dsi(a, b, (insn.raw >> 30) & 3)),
            Op::Aes32dsmi => self.set_x(rd, crypto::aes32dsmi(a, b, (insn.raw >> 30) & 3)),
            Op::Aes64es => self.set_x(rd, crypto::aes64es(a, b)),
            Op::Aes64esm => self.set_x(rd, crypto::aes64esm(a, b)),
            Op::Aes64ds => self.set_x(rd, crypto::aes64ds(a, b)),
            Op::Aes64dsm => self.set_x(rd, crypto::aes64dsm(a, b)),
            Op::Aes64im => self.set_x(rd, crypto::aes64im(a)),
            Op::Aes64ks1i => self.set_x(rd, crypto::aes64ks1i(a, (insn.raw >> 20) & 0xf)),
            Op::Aes64ks2 => self.set_x(rd, crypto::aes64ks2(a, b)),

            // ---- V: vector configuration ----
            Op::Vsetvli => {
                let avl = if rs1 == 0 {
                    if rd == 0 { Avl::Keep } else { Avl::Max }
                } else {
                    Avl::Reg(a)
                };
                let vl = self.set_vtype(imm, avl);
                self.set_x(rd, vl);
            }
            Op::Vsetivli => {
                let vl = self.set_vtype(imm, Avl::Reg(rs1 as u64));
                self.set_x(rd, vl);
            }
            Op::Vsetvl => {
                let avl = if rs1 == 0 {
                    if rd == 0 { Avl::Keep } else { Avl::Max }
                } else {
                    Avl::Reg(a)
                };
                let vl = self.set_vtype(b, avl);
                self.set_x(rd, vl);
            }

            // ---- V: vector data path ----
            Op::Vle
            | Op::Vse
            | Op::Vlse
            | Op::Vsse
            | Op::Vlxei
            | Op::Vsxei
            | Op::Vlm
            | Op::Vsm
            | Op::Vlre
            | Op::Vsre
            | Op::Vlseg
            | Op::Vsseg
            | Op::Vleff
            | Op::Vadd
            | Op::Vsub
            | Op::Vrsub
            | Op::Vand
            | Op::Vor
            | Op::Vxor
            | Op::Vminu
            | Op::Vmin
            | Op::Vmaxu
            | Op::Vmax
            | Op::Vsll
            | Op::Vsrl
            | Op::Vsra
            | Op::Vmerge
            | Op::Vmseq
            | Op::Vmsne
            | Op::Vmsltu
            | Op::Vmslt
            | Op::Vmsleu
            | Op::Vmsle
            | Op::Vmsgtu
            | Op::Vmsgt
            | Op::Vmul
            | Op::Vmulh
            | Op::Vmulhu
            | Op::Vmulhsu
            | Op::Vdivu
            | Op::Vdiv
            | Op::Vremu
            | Op::Vrem
            | Op::Vfadd
            | Op::Vfsub
            | Op::Vfrsub
            | Op::Vfmul
            | Op::Vfdiv
            | Op::Vfrdiv
            | Op::Vfsqrt
            | Op::Vfmin
            | Op::Vfmax
            | Op::Vfsgnj
            | Op::Vfsgnjn
            | Op::Vfsgnjx
            | Op::Vmfeq
            | Op::Vmfne
            | Op::Vmflt
            | Op::Vmfle
            | Op::Vmfgt
            | Op::Vmfge
            | Op::Vfmacc
            | Op::Vfnmacc
            | Op::Vfmsac
            | Op::Vfnmsac
            | Op::Vfmadd
            | Op::Vfnmadd
            | Op::Vfmsub
            | Op::Vfnmsub
            | Op::Vredsum
            | Op::Vredand
            | Op::Vredor
            | Op::Vredxor
            | Op::Vredminu
            | Op::Vredmin
            | Op::Vredmaxu
            | Op::Vredmax
            | Op::Vfredusum
            | Op::Vfredosum
            | Op::Vfredmin
            | Op::Vfredmax
            | Op::VmvXS
            | Op::VmvSX
            | Op::VfmvFS
            | Op::VfmvSF
            | Op::Vmand
            | Op::Vmnand
            | Op::Vmandn
            | Op::Vmxor
            | Op::Vmor
            | Op::Vmnor
            | Op::Vmorn
            | Op::Vmxnor
            | Op::VzextVf2
            | Op::VsextVf2
            | Op::VzextVf4
            | Op::VsextVf4
            | Op::VzextVf8
            | Op::VsextVf8
            | Op::Vcpop
            | Op::Vfirst
            | Op::Vmsbf
            | Op::Vmsof
            | Op::Vmsif
            | Op::Viota
            | Op::Vid
            | Op::Vslideup
            | Op::Vslidedown
            | Op::Vslide1up
            | Op::Vslide1down
            | Op::Vfslide1up
            | Op::Vfslide1down
            | Op::Vrgather
            | Op::Vrgatherei16
            | Op::Vcompress
            | Op::Vadc
            | Op::Vmadc
            | Op::Vsbc
            | Op::Vmsbc
            | Op::Vsaddu
            | Op::Vsadd
            | Op::Vssubu
            | Op::Vssub
            | Op::Vaaddu
            | Op::Vaadd
            | Op::Vasubu
            | Op::Vasub
            | Op::Vssrl
            | Op::Vssra
            | Op::Vsmul
            | Op::Vwaddu
            | Op::Vwadd
            | Op::Vwsubu
            | Op::Vwsub
            | Op::VwadduW
            | Op::VwaddW
            | Op::VwsubuW
            | Op::VwsubW
            | Op::Vwmulu
            | Op::Vwmulsu
            | Op::Vwmul
            | Op::Vwmaccu
            | Op::Vwmacc
            | Op::Vwmaccsu
            | Op::Vwmaccus
            | Op::Vnsrl
            | Op::Vnsra
            | Op::Vnclipu
            | Op::Vnclip
            | Op::VfcvtXuF
            | Op::VfcvtXF
            | Op::VfcvtFXu
            | Op::VfcvtFX
            | Op::VfcvtRtzXuF
            | Op::VfcvtRtzXF
            | Op::VfwcvtXuF
            | Op::VfwcvtXF
            | Op::VfwcvtFXu
            | Op::VfwcvtFX
            | Op::VfwcvtFF
            | Op::VfwcvtRtzXuF
            | Op::VfwcvtRtzXF
            | Op::VfncvtXuF
            | Op::VfncvtXF
            | Op::VfncvtFXu
            | Op::VfncvtFX
            | Op::VfncvtFF
            | Op::VfncvtRodFF
            | Op::VfncvtRtzXuF
            | Op::VfncvtRtzXF
            | Op::Vfwadd
            | Op::Vfwsub
            | Op::Vfwmul
            | Op::VfwaddW
            | Op::VfwsubW
            | Op::Vfwmacc
            | Op::Vfwnmacc
            | Op::Vfwmsac
            | Op::Vfwnmsac
            | Op::Vwredsumu
            | Op::Vwredsum
            | Op::Vfwredusum
            | Op::Vfwredosum
            | Op::Vfclass
            | Op::Vmvr
            | Op::Vfrsqrt7
            | Op::Vfrec7
            | Op::ThVmaqa
            | Op::ThVmaqau
            | Op::ThVmaqasu
            | Op::ThVmaqaus => self.exec_vector(insn)?,

            Op::Illegal => return Err(Trap::illegal(insn.raw)),

            // FP handled above via exec_fp.
            _ => return Err(Trap::illegal(insn.raw)),
        }
        Ok(RiscVExit::Continue)
    }

    // ---------------------------------------------------------------
    // Control-flow / memory helpers.
    // ---------------------------------------------------------------

    #[inline]
    fn branch(&mut self, taken: bool, pc: u64, imm: u64) -> Result<(), Trap> {
        if taken {
            let target = pc.wrapping_add(imm);
            if !self.cfg.isa.c && target & 0b11 != 0 {
                return Err(Trap {
                    cause: cause::INSTR_MISALIGNED,
                    tval: target,
                });
            }
            self.pc = target & self.xmask();
        }
        Ok(())
    }

    pub(super) fn load(
        &mut self,
        rd: u8,
        base: u64,
        imm: u64,
        size: usize,
        signed: bool,
    ) -> Result<(), Trap> {
        let addr = base.wrapping_add(imm) & self.xmask();
        let mut buf = [0u8; 8];
        self.load_bytes(addr, &mut buf[..size])?;
        let raw = u64::from_le_bytes(buf);
        let val = if signed {
            sign_extend(raw, size)
        } else {
            raw & mask_bytes(size)
        };
        self.set_x(rd, val);
        Ok(())
    }

    pub(super) fn store(&mut self, base: u64, imm: u64, val: u64, size: usize) -> Result<(), Trap> {
        let addr = base.wrapping_add(imm) & self.xmask();
        self.store_bytes(addr, &val.to_le_bytes()[..size])
    }

    fn load_pair(&mut self, rd: u8, base: u64, imm: u64) -> Result<(), Trap> {
        let addr = base.wrapping_add(imm) & self.xmask();
        let val = self.load_value(addr, 8)?;
        // Zilsd defines rd=x0 as discarding the complete 64-bit result; x1 is
        // not the high destination in this special case.
        if rd != 0 {
            self.set_x(rd, val as u32 as u64);
            self.set_x(rd.wrapping_add(1), (val >> 32) as u32 as u64);
        }
        Ok(())
    }

    fn store_pair(&mut self, base: u64, imm: u64, rs2: u8) -> Result<(), Trap> {
        let addr = base.wrapping_add(imm) & self.xmask();
        // Zilsd/Zclsd define an x0 source pair as 64 zero bits; x1 is not read.
        let val = if rs2 == 0 {
            0
        } else {
            (self.x(rs2) as u32 as u64) | ((self.x(rs2.wrapping_add(1)) as u32 as u64) << 32)
        };
        self.store_bytes(addr, &val.to_le_bytes())
    }

    fn exec_thead_auto_mem(&mut self, insn: &Insn) -> Result<(), Trap> {
        let kind = thead_auto_mem(insn.op).expect("T-Head auto memory op");
        let inc = (sext5(insn.rs2) as i64).wrapping_shl(insn.imm as u32) as u64;
        let old_base = self.x(insn.rs1);
        let new_base = old_base.wrapping_add(inc) & self.xmask();
        let addr = if kind.pre { new_base } else { old_base };

        if kind.pre {
            self.set_x(insn.rs1, new_base);
        }
        if kind.load {
            self.load(insn.rd, addr, 0, kind.size, kind.signed)?;
        } else {
            self.store(addr, 0, self.x(insn.rd), kind.size)?;
        }
        if !kind.pre {
            self.set_x(insn.rs1, new_base);
        }
        Ok(())
    }

    fn exec_thead_reg_mem(&mut self, insn: &Insn) -> Result<(), Trap> {
        let kind = thead_reg_mem(insn.op).expect("T-Head indexed memory op");
        let offset = self.x(insn.rs2).wrapping_shl(insn.imm as u32);
        let addr = self.x(insn.rs1).wrapping_add(offset) & self.xmask();
        if kind.load {
            self.load(insn.rd, addr, 0, kind.size, kind.signed)
        } else {
            self.store(addr, 0, self.x(insn.rd), kind.size)
        }
    }

    fn exec_thead_pair_mem(&mut self, insn: &Insn) -> Result<(), Trap> {
        let kind = thead_pair_mem(insn.op).expect("T-Head pair memory op");
        let addr = self.x(insn.rs1).wrapping_add(insn.imm as u64) & self.xmask();
        if kind.load {
            self.load(insn.rd, addr, 0, kind.size, kind.signed)?;
            self.load(
                insn.rs2,
                addr.wrapping_add(kind.size as u64),
                0,
                kind.size,
                kind.signed,
            )
        } else {
            self.store(addr, 0, self.x(insn.rd), kind.size)?;
            self.store(
                addr.wrapping_add(kind.size as u64),
                0,
                self.x(insn.rs2),
                kind.size,
            )
        }
    }

    fn exec_thead_fmem(&mut self, insn: &Insn) -> Result<(), Trap> {
        let kind = thead_fmem(insn.op).expect("T-Head FP indexed memory op");
        let offset = self.x(insn.rs2).wrapping_shl(insn.imm as u32);
        let addr = self.x(insn.rs1).wrapping_add(offset) & self.xmask();
        match (kind.load, kind.size) {
            (true, 4) => {
                let bits = self.load_value(addr, 4)?;
                self.set_f(insn.rd, 0xffff_ffff_0000_0000 | bits);
                Ok(())
            }
            (true, 8) => {
                let bits = self.load_value(addr, 8)?;
                self.set_f(insn.rd, bits);
                Ok(())
            }
            (false, 4) => self.store_bytes(addr, &(self.f(insn.rd) as u32).to_le_bytes()),
            (false, 8) => self.store_bytes(addr, &self.f(insn.rd).to_le_bytes()),
            _ => unreachable!(),
        }
    }
}
