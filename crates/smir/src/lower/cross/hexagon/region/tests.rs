//! Shape and exits of regions. The vCPU tests compare the results of all
//! packets with the interpreter.
use super::*;

const PC: u32 = 0x1000;

fn image(code: &[u32]) -> impl FnMut(u32) -> Option<[Option<u32>; 4]> + '_ {
    move |pc| {
        let first = pc.checked_sub(PC)? as usize / 4;
        let mut words = [None; 4];
        for (index, word) in words.iter_mut().enumerate() {
            let value = *code.get(first + index)?;
            *word = Some(value);
            if matches!((value >> 14) & 3, 0 | 3) {
                return Some(words);
            }
        }
        None
    }
}

fn compile(code: &[u32], registers: &HexagonRegisters) -> Region {
    Region::compile(
        HexagonIsa::V68,
        PC,
        registers,
        Options::default(),
        0,
        &mut image(code),
    )
    .expect("region")
}

#[repr(align(4096))]
struct HostPage([u8; PAGE as usize]);

#[test]
fn accesses_stop_without_an_entry_for_their_page() {
    const SOURCE: u32 = 0x2000;
    const TARGET: u32 = 0x3000;
    let code = [
        0x9180_c001, // { r1 = memw(r0+#0) }
        0xa182_c100, // { memw(r2+#0) = r1 }
        0x529f_c000, // { jumpr r31 }
    ];
    let mut registers = HexagonRegisters::default();
    registers.r[0] = SOURCE + 8;
    registers.r[2] = TARGET + 4;
    registers.r[31] = 0x9000;
    let region = compile(&code, &registers);
    let mut source = Box::new(HostPage([0x5a; PAGE as usize]));
    let mut target = Box::new(HostPage([0; PAGE as usize]));
    let (source, target) = (source.0.as_mut_ptr(), target.0.as_mut_ptr());
    let mut frame = RegionFrame::default();
    let run = |frame: &mut RegionFrame| {
        frame.load(&registers);
        region.run(frame, 0, 100).expect("budget")
    };
    let miss = |index: usize, address, access| {
        let need = Need::Page {
            access,
            bytes: 4,
            aligned: true,
        };
        let miss = Some(Miss { address, need });
        (index as u32, RegionExit::Packet { index, miss })
    };
    let read = miss(0, SOURCE + 8, PageAccess::Read);
    let write = miss(1, TARGET + 4, PageAccess::Write);
    let done = (3, RegionExit::Leave { pc: 0x9000 });
    // SAFETY: Both pages live until the end of the test, and only the code
    // of the region uses them.
    let insert_source = |frame: &mut RegionFrame| unsafe {
        frame.insert_page(SOURCE, source, &[PageAccess::Read]);
    };
    // SAFETY: The same.
    let insert_target = |frame: &mut RegionFrame| unsafe {
        frame.insert_page(TARGET, target, &[PageAccess::Write]);
    };

    assert_eq!(run(&mut frame), read);
    insert_source(&mut frame);
    assert_eq!(run(&mut frame), write);
    insert_target(&mut frame);
    assert_eq!(run(&mut frame), done);
    // SAFETY: The region has returned, so nothing writes to the page.
    let stored = unsafe { std::slice::from_raw_parts(target, 12) };
    assert_eq!(stored, [0, 0, 0, 0, 0x5a, 0x5a, 0x5a, 0x5a, 0, 0, 0, 0]);

    // Host addresses find the entries of stores.
    frame.remove_writable_page(target as usize);
    assert_eq!(run(&mut frame), write);
    insert_target(&mut frame);

    // A page in the same place of the table takes the entry along.
    let mut pages = PageSet::default();
    pages.insert(SOURCE + PAGE * TABLE_ENTRIES as u32);
    frame.remove_pages(&pages);
    assert_eq!(run(&mut frame), read);
    insert_source(&mut frame);
    assert_eq!(run(&mut frame), done);

    frame.clear_writable_pages();
    assert_eq!(run(&mut frame), write);
    frame.clear_pages();
    assert_eq!(run(&mut frame), read);
}

/// Code of `emit` for memory that other processors use, or for private memory.
fn arm_code(ordered: bool, emit: impl FnOnce(&mut aarch64::Emitter<'_>)) -> Vec<u32> {
    let mut code = CodeBuffer::new();
    let mut emitter = aarch64::Emitter::new(&mut code, ordered);
    emit(&mut emitter);
    emitter.finish().expect("branches");
    let (words, _) = code.as_slice().as_chunks::<4>();
    words.iter().map(|&word| u32::from_le_bytes(word)).collect()
}

/// The words come from llvm-mc.
#[test]
fn aarch64_accesses_to_shared_memory_keep_the_order_of_the_packets() {
    let private = |emit: fn(&mut aarch64::Emitter<'_>)| arm_code(false, emit);
    let shared = |emit: fn(&mut aarch64::Emitter<'_>)| arm_code(true, emit);
    assert_eq!(shared(|e| e.fetch(1, 2, 1, false)), [0x08df_fc41]); // LDARB W1,[X2]
    assert_eq!(shared(|e| e.fetch(1, 2, 4, false)), [0x88df_fc41]); // LDAR W1,[X2]
    assert_eq!(shared(|e| e.fetch(1, 2, 8, false)), [0xc8df_fc41]); // LDAR X1,[X2]
    assert_eq!(shared(|e| e.store(2, 3, 2, false)), [0x489f_fc43]); // STLRH W3,[X2]
    assert_eq!(shared(|e| e.store(2, 31, 8, false)), [0xc89f_fc5f]); // STLR XZR,[X2]
    assert_eq!(private(|e| e.fetch(1, 2, 2, false)), [0x7940_0041]); // LDRH W1,[X2]
    assert_eq!(private(|e| e.store(2, 3, 4, false)), [0xb900_0043]); // STR W3,[X2]

    const BEHIND_STORES: u32 = 0xc8df_fc11; // LDAR X17,[X0]
    const DMB_ISHLD: u32 = 0xd503_39bf;
    const DMB_ISHST: u32 = 0xd503_3abf;
    const BEFORE_LOADS: [u32; 2] = [0xf940_0011, 0xc89f_fc11]; // LDR X17,[X0]; STLR X17,[X0]
    let plain = private(|e| e.fetch_line(2, VECTORS, false));
    assert_eq!(plain.len(), 16);
    let lines = shared(|e| e.fetch_line(2, VECTORS, false));
    assert_eq!(lines, [&[BEHIND_STORES], &*plain, &[DMB_ISHLD]].concat());
    for mask in [None, Some(PREDICATES)] {
        let store = |ordered| arm_code(ordered, |e| e.store_line(2, VECTORS, mask, false));
        let expected = [&[DMB_ISHST], &*store(false), &BEFORE_LOADS].concat();
        assert_eq!(store(true), expected, "mask {mask:?}");
    }

    // Elements can have any alignment, so they keep the plain instructions.
    let gather = |e: &mut aarch64::Emitter<'_>| {
        e.begin_elements(false);
        e.fetch_element(1, 2, 2);
        e.end_elements(false);
    };
    assert_eq!(arm_code(false, gather), [0x7940_0041]);
    assert_eq!(shared(gather), [BEHIND_STORES, 0x7940_0041, DMB_ISHLD]);
    let scatter = |e: &mut aarch64::Emitter<'_>| {
        e.begin_elements(true);
        e.store_element(2, 3, 4);
        e.end_elements(true);
    };
    assert_eq!(arm_code(false, scatter), [0xb900_0043]);
    let expected = [&[DMB_ISHST, 0xb900_0043], &BEFORE_LOADS[..]].concat();
    assert_eq!(shared(scatter), expected);

    const ADD: u32 = 0x0b03_0210; // ADD W16,W16,W3
    for (bytes, plain, exclusive) in [
        // LDRH, STRH, LDXRH and STXRH
        (2, [0x7940_0050, 0x7900_0050], [0x485f_7c50, 0x4811_7c50]),
        // LDR, STR, LDXR and STXR
        (4, [0xb940_0050, 0xb900_0050], [0x885f_7c50, 0x8811_7c50]),
    ] {
        let add = |ordered| arm_code(ordered, |e| e.add_element(2, 3, bytes));
        assert_eq!(add(false), [plain[0], ADD, plain[1]]);
        let retry = 0x35ff_ffb1; // CBNZ W17,.-12
        assert_eq!(add(true), [exclusive[0], ADD, exclusive[1], retry]);
    }
}

/// The bytes come from llvm-mc. R8 has the host address, and R9 the value.
#[test]
fn x86_stores_to_shared_memory_complete_before_the_next_load() {
    let code = |ordered, emit: fn(&mut x86_64::Emitter<'_>)| {
        let mut code = CodeBuffer::new();
        emit(&mut x86_64::Emitter::new(&mut code, ordered));
        code.as_slice().to_vec()
    };
    const MOVE: [u8; 3] = [0x4c, 0x89, 0xc8]; // mov rax, r9
    const MFENCE: [u8; 3] = [0x0f, 0xae, 0xf0];
    let byte = code(true, |e| e.store(8, 9, 1, false));
    assert_eq!(byte, [MOVE, [0x41, 0x86, 0x00]].concat()); // xchg [r8], al
    let word = code(true, |e| e.store(8, 9, 4, false));
    assert_eq!(word, [MOVE, [0x41, 0x87, 0x00]].concat()); // xchg [r8], eax
    let double = code(true, |e| e.store(8, 9, 8, false));
    assert_eq!(double, [MOVE, [0x49, 0x87, 0x00]].concat()); // xchg [r8], rax
    let private = code(false, |e| e.store(8, 9, 2, false));
    assert_eq!(private, [0x66, 0x45, 0x89, 0x08]); // mov [r8], r9w

    let line = |ordered| code(ordered, |e| e.store_line(8, VECTORS, None, false));
    assert_eq!(line(true), [&*line(false), &MFENCE].concat());
    let scatter = |e: &mut x86_64::Emitter<'_>| {
        e.begin_elements(true);
        e.store_element(8, 9, 2);
        e.end_elements(true);
    };
    assert_eq!(code(true, scatter), [&*private, &MFENCE].concat());
    let word = code(true, |e| e.add_element(8, 9, 4));
    assert_eq!(word, [0xf0, 0x45, 0x0f, 0xc1, 0x08]); // lock xadd [r8], r9d
    let half = code(true, |e| e.add_element(8, 9, 2));
    assert_eq!(half, [0xf0, 0x66, 0x45, 0x0f, 0xc1, 0x08]); // lock xadd [r8], r9w
    let private = code(false, |e| e.add_element(8, 9, 2));
    let load = [0x41, 0x0f, 0xb7, 0x00]; // movzx eax, word ptr [r8]
    let add = [0x44, 0x01, 0xc8]; // add eax, r9d
    let store = [0x66, 0x41, 0x89, 0x00]; // mov [r8], ax
    assert_eq!(private, [&load[..], &add, &store].concat());
    // The host already keeps the order of loads.
    for load in [
        |e: &mut x86_64::Emitter<'_>| e.fetch(9, 8, 4, false),
        |e: &mut x86_64::Emitter<'_>| e.fetch_line(8, VECTORS, false),
    ] {
        assert_eq!(code(true, load), code(false, load));
    }
}

#[test]
fn hardware_loop_runs_inside_one_region_until_its_budget_or_end() {
    let code = [
        0x6903_c028, // { loop0(0x1004,#100) }
        0x7f00_8000, // { nop
        0x3100_3801, //   r0 = add(r0,#1); r1 = add(r1,r0) }:endloop0
        0x7061_c002, // { r2 = r1 }
        0x529f_c000, // { jumpr r31 }
    ];
    let mut registers = HexagonRegisters::default();
    registers.r[31] = 0x9000;
    let region = compile(&code, &registers);
    let mut frame = RegionFrame::default();
    for (budget, retired, exit, results) in [
        (3, 3, RegionExit::Budget { pc: 0x1004 }, [2, 1, 0]),
        (7, 7, RegionExit::Budget { pc: 0x1004 }, [6, 15, 0]),
        // The last two packets share one check.
        (102, 101, RegionExit::Budget { pc: 0x100c }, [100, 4950, 0]),
        (
            1000,
            103,
            RegionExit::Leave { pc: 0x9000 },
            [100, 4950, 4950],
        ),
    ] {
        frame.load(&registers);
        assert_eq!(region.run(&mut frame, 0, budget), Some((retired, exit)));
        let mut result = registers.clone();
        frame.store(&mut result, region.changed());
        assert_eq!(result.r[..3], results, "budget {budget}");
    }
}
