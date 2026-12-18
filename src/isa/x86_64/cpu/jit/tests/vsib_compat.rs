//! Mode-specific cache admission for EVEX gather and scatter.

use super::*;
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

#[test]
fn jit_vsib_cached_run_compatibility_fallback_uses_32_bit_effective_addresses() {
    for scatter in [false, true] {
        // Both candidate addresses are mapped and contain different payloads:
        // an incorrect mode transition must produce a wrong result, not an incidental
        // helper fault that independently causes the correct direct fallback.
        let memory = Arc::new(
            GuestMemoryMmap::<()>::from_ranges(&[
                (GuestAddress(0), 0x4000),
                (GuestAddress(0x1_0000_2000), 0x1000),
            ])
            .unwrap(),
        );
        let instruction = [
            0x62,
            0xF2,
            0x7D,
            0x4B,
            if scatter { 0xA0 } else { 0x90 },
            0x0C,
            0x10,
            0xF4,
        ];
        memory.write_slice(&instruction, GuestAddress(0)).unwrap();
        memory
            .write_obj(0x1122_3344u32, GuestAddress(0x2000))
            .unwrap();
        memory
            .write_obj(0xAABB_CCDDu32, GuestAddress(0x1_0000_2000))
            .unwrap();
        let mut vcpu = X86_64Vcpu::new(0, memory.clone());
        vcpu.sregs.cr0 = 1;
        vcpu.sregs.efer = 1 << 10;
        vcpu.sregs.cs.l = false;
        vcpu.sregs.cs.db = true;
        // Flat compatibility mode requires a 32-bit stack segment too.
        vcpu.sregs.ss.db = true;
        vcpu.sregs.ss.base = 0;
        vcpu.sregs.es.base = 0;
        vcpu.sregs.cs.base = 0;
        vcpu.sregs.ds.base = 0;
        vcpu.regs.rip = 0;
        vcpu.regs.rax = 0x1_0000_2000;
        vcpu.regs.rsp = 0x3000;
        vcpu.regs.rflags = 0xCD7;
        vcpu.mxcsr = 0x3FA1;
        vcpu.regs.xmm[1] = [0x5555_6666_7788_99AA, 0xA1B2_C3D4_E5F6_0718];
        vcpu.regs.ymm_high[1] = [0x1234_5678_90AB_CDEF; 2];
        vcpu.regs.zmm_high[1] = [0xF0F1_F2F3_F4F5_F6F7; 4];
        vcpu.regs.xmm[2] = [0; 2];
        vcpu.regs.k[3] = 0xFEDC_0000_0000_0001;
        #[cfg(target_arch = "x86_64")]
        {
            vcpu.set_jit_mem(true);
            vcpu.set_jit_call(false);
        }
        let before = vcpu.regs.clone();

        // A real long-mode entry must remain unreachable after switching CS.
        // The native guard itself is exercised by the EVEX VSIB gate tests.
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx512f") {
            vcpu.sregs.cs.l = true;
            vcpu.sregs.cs.db = false;
            let long_key = vcpu.jit_cache_key(0);
            let region = vcpu.jit_compile_region().unwrap().expect("long-mode VSIB");
            assert!(region.uses_vector && region.narrow_vector_opmasks);
            assert_eq!(region.vsib_instructions.len(), 1);
            vcpu.jit_cache.insert(long_key, Some(Arc::new(region)));
            vcpu.sregs.cs.l = false;
            vcpu.sregs.cs.db = true;
            assert_ne!(long_key, vcpu.jit_cache_key(0));
        }

        // Without 67h the native replay classifier expects 64-bit addresses.
        // Mode32 instead lifts a W32 truncation, so cache the actual rejection.
        let key = vcpu.jit_cache_key(0);
        let region = vcpu.jit_compile_region().unwrap();
        assert!(region.is_none());
        vcpu.jit_cache.insert(key, region.map(Arc::new));
        for _ in 0..8 {
            let exit = vcpu.run().unwrap();
            assert!(matches!(exit, VcpuExit::Hlt), "{exit:?}");
            if vcpu.halted {
                break;
            }
        }
        assert!(vcpu.halted);

        assert_eq!(vcpu.regs.rip, 8);
        assert_eq!(vcpu.regs.rax, before.rax);
        assert_eq!(vcpu.regs.rsp, before.rsp);
        assert_eq!(vcpu.regs.rflags, before.rflags);
        assert_eq!(vcpu.mxcsr, 0x3FA1);
        assert_eq!(vcpu.regs.k[3], 0);
        assert_eq!(
            vcpu.regs.xmm[1][0],
            if scatter {
                before.xmm[1][0]
            } else {
                0x5555_6666_1122_3344
            }
        );
        assert_eq!(vcpu.regs.xmm[1][1], before.xmm[1][1]);
        assert_eq!(vcpu.regs.ymm_high[1], before.ymm_high[1]);
        assert_eq!(vcpu.regs.zmm_high[1], before.zmm_high[1]);
        assert_eq!(vcpu.regs.xmm[2], before.xmm[2]);
        assert_eq!(
            memory.read_obj::<u32>(GuestAddress(0x2000)).unwrap(),
            if scatter { 0x7788_99AA } else { 0x1122_3344 }
        );
        assert_eq!(
            memory.read_obj::<u32>(GuestAddress(0x1_0000_2000)).unwrap(),
            0xAABB_CCDD,
            "a compatibility-mode VSIB must never access the untruncated address"
        );
        assert!(
            vcpu.jit_vsib_resume_pc.is_none(),
            "no pending native restart"
        );
    }
}
