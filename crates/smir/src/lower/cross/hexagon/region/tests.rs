//! Shape and exits of regions. The vCPU tests compare the results of all
//! packets with the interpreter.
use super::machine::{Place, Recent};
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
        let need = Need::Page(Probe {
            access,
            bytes: 4,
            aligned: true,
            purpose: Purpose::Scalar,
            slot: 0,
        });
        let miss = Some(Miss {
            address,
            need,
            first: true,
        });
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
    // All pages with an address in the range. The first range ends in front
    // of the next page with the entry of the source.
    let behind = SOURCE + PAGE * TABLE_ENTRIES as u32;
    for (addresses, stopped) in [
        (TARGET..=behind - 1, write),
        (SOURCE + PAGE - 1..=SOURCE + PAGE - 1, read),
        (TARGET..=behind, read),
        (0..=u32::MAX, read),
    ] {
        let mut pages = PageSet::default();
        pages.insert_range(addresses);
        frame.remove_pages(&pages);
        assert_eq!(run(&mut frame), stopped);
        insert_source(&mut frame);
        insert_target(&mut frame);
        assert_eq!(run(&mut frame), done);
    }

    frame.clear_writable_pages();
    assert_eq!(run(&mut frame), write);
    frame.clear_pages();
    assert_eq!(run(&mut frame), read);
}

/// Stream of each access of a region, and whether the access leads.
fn streams_of(code: &[u32]) -> Vec<Option<(usize, bool)>> {
    let registers = HexagonRegisters::default();
    let isa = HexagonIsa::V68;
    let nodes = form::form(isa, PC, &registers, Options::default(), &mut image(code));
    let packets = nodes.iter().map(|node| node.packet.as_ref().expect("code"));
    packets
        .flat_map(|packet| &packet.steps)
        .filter_map(|step| match step {
            Step::Translate { stream, .. } => Some(stream.map(|stream| {
                let [page, _] = stream.cells();
                ((page - STREAMS) / 2, stream.leads)
            })),
            _ => None,
        })
        .collect()
}

#[test]
fn accesses_near_each_other_share_a_stream() {
    const RETURN: u32 = 0x529f_c000; // { jumpr r31 }
    const LOOP: u32 = 0x6903_c028; // { loop0(.+4,#100) }
    const END: [u32; 2] = [0x7f00_8000, 0x7f00_c000]; // { nop; nop }:endloop0
    const FIRST: u32 = 0x9180_c001; // { r1 = memw(r0+#0) }
    const SECOND: u32 = 0x9180_c022; // { r2 = memw(r0+#4) }
    const THIRD: u32 = 0x9180_c044; // { r4 = memw(r0+#8) }
    let leads = |stream| Some((stream, true));
    let follows = |stream| Some((stream, false));

    assert_eq!(streams_of(&[FIRST, RETURN]), [None]);
    let streams = streams_of(&[FIRST, SECOND, RETURN]);
    assert_eq!(streams, [leads(0), follows(0)]);
    // { r5 = memw(r29+#4); r6 = memw(r29+#8) }
    let streams = streams_of(&[0x3c15_1c26, RETURN]);
    assert_eq!(streams, [leads(0), follows(0)]);
    // { r2 = memw(r0+#2048) }
    assert_eq!(streams_of(&[FIRST, 0x9380_c002, RETURN]), [None, None]);
    // { r5 = memw_locked(r0) }
    assert_eq!(streams_of(&[FIRST, 0x9200_c005, RETURN]), [None, None]);
    // { r0 = r3 } gives the next access a new base.
    let streams = streams_of(&[FIRST, 0x7063_c000, SECOND, THIRD, RETURN]);
    assert_eq!(streams, [None, leads(0), follows(0)]);
    // { memw(r0+#4) = r1 } and { memw(r0+#12) = r2 }
    let streams = streams_of(&[FIRST, 0xa180_c101, THIRD, 0xa180_c203, RETURN]);
    assert_eq!(streams, [leads(0), leads(8), follows(0), follows(8)]);
    // { r5 = memw(##0x20010) }, and the same for 0x20020 and 0x21020
    let absolute = [
        0x4800,
        0x4980_c205,
        0x4800,
        0x4980_c405,
        0x4840,
        0x4980_c405,
        RETURN,
    ];
    assert_eq!(streams_of(&absolute), [leads(0), follows(0), None]);

    // An address that moves by small steps, and one from memory:
    // { r4 = memw(r0++#4) } { r5 = memw(r1+r4<<#2) }
    let code = [LOOP, 0x9b80_c024, 0x3a81_e405, END[0], END[1], RETURN];
    assert_eq!(streams_of(&code), [follows(0), None]);
    // { r5 = memw(r1+r2<<#2) } { r2 = add(r2,#1); nop }:endloop0
    let code = [LOOP, 0x3a81_e205, 0xb002_8022, 0x7f00_c000, RETURN];
    assert_eq!(streams_of(&code), [follows(0)]);
    // The elements of a list are anywhere, and only the fields of one of them
    // are near each other.
    // { r0 = memw(r0+#0) } { jump .-4 }
    assert_eq!(streams_of(&[0x9180_c000, 0x59ff_fffe]), [None]);
    // { r1 = memw(r0+#4) } { r0 = memw(r0+#0) } { jump .-8 }
    let streams = streams_of(&[0x9180_c021, 0x9180_c000, 0x59ff_fffc]);
    assert_eq!(streams, [leads(0), follows(0)]);

    // { r5 = memw(rN+#0) } for more bases than streams
    let loads = [3, 4, 6, 7, 8, 9, 11, 12, 13].map(|base: u32| 0x9180_c005 | base << 16);
    let code = [&[LOOP], &loads[..], &END, &[RETURN]].concat();
    let mut expected: Vec<_> = (0..8).map(follows).collect();
    expected.push(None);
    assert_eq!(streams_of(&code), expected);
}

#[test]
fn a_stream_ends_with_the_entry_of_its_page() {
    const SOURCE: u32 = 0x2000;
    const TARGET: u32 = 0x3000;
    /// Page with the same entry as the source.
    const BESIDE: u32 = SOURCE + PAGE * TABLE_ENTRIES as u32;
    // The sums need all host registers, so the streams stay in the frame.
    let code = [
        0x6900_c00a, // { loop0(0x1004,#2) }
        0x9b80_c025, // { r5 = memw(r0++#4) }
        0xab82_c508, // { memw(r2++#4) = r5 }
        0xf308_4908, // { r8 = add(r8,r9)
        0xf309_4809, //   r9 = add(r9,r8)
        0x3876_3867, //   r6 = add(r6,r7); r7 = add(r7,r6) }
        0xf30a_4b0a, // { r10 = add(r10,r11)
        0xf30b_4a0b, //   r11 = add(r11,r10)
        0xf30c_4d0c, //   r12 = add(r12,r13)
        0xf30d_cc0d, //   r13 = add(r13,r12) }
        0xf30e_4f0e, // { r14 = add(r14,r15)
        0xf30f_4e0f, //   r15 = add(r15,r14)
        0x3898_3889, //   r16 = add(r16,r17); r17 = add(r17,r16) }
        0xf313_9213, // { r19 = add(r19,r18)
        0xf314_5514, //   r20 = add(r20,r21)
        0x38ba_38cd, //   r18 = add(r18,r19); r21 = add(r21,r20) }:endloop0
        0x529f_c000, // { jumpr r31 }
    ];
    let mut registers = HexagonRegisters::default();
    registers.r[0] = SOURCE + 8;
    registers.r[2] = TARGET + 16;
    registers.r[31] = 0x9000;
    let region = compile(&code, &registers);
    let page = |byte| Box::new(HostPage([byte; PAGE as usize]));
    let [mut source, mut other, mut target] = [0x11, 0x22, 0].map(page);
    let [source, other, target] =
        [&mut source, &mut other, &mut target].map(|page| page.0.as_mut_ptr());

    use PageAccess::{Read, Write};
    // SAFETY: All pages live until the end of the test, and only the code of
    // the region uses them.
    let insert = |frame: &mut RegionFrame, address, host, permitted: &[PageAccess]| unsafe {
        frame.insert_page(address, host, permitted);
    };
    let run = |frame: &mut RegionFrame| {
        frame.load(&registers);
        region.run(frame, 0, 100).expect("budget").1
    };
    let miss = |index, address, access| {
        let need = Need::Page(Probe {
            access,
            bytes: 4,
            aligned: true,
            purpose: Purpose::Scalar,
            slot: 0,
        });
        let first = true;
        let miss = Some(Miss {
            address,
            need,
            first,
        });
        RegionExit::Packet { index, miss }
    };
    let read = miss(1, SOURCE + 8, Read);
    let write = miss(2, TARGET + 16, Write);
    let done = RegionExit::Leave { pc: 0x9000 };
    let set = |address| {
        let mut pages = PageSet::default();
        pages.insert(address);
        pages
    };

    type Change<'a> = &'a dyn Fn(&mut RegionFrame);
    let changes: [(&str, Change<'_>, RegionExit); 9] = [
        ("all pages", &|frame| frame.clear_pages(), read),
        ("source", &|frame| frame.remove_pages(&set(SOURCE)), read),
        ("beside", &|frame| frame.remove_pages(&set(BESIDE)), read),
        ("target", &|frame| frame.remove_pages(&set(TARGET)), write),
        ("stores", &|frame| frame.clear_writable_pages(), write),
        (
            "stores of one page",
            &|frame| frame.remove_writable_page(target as usize),
            write,
        ),
        (
            "permission to load",
            &|frame| insert(frame, SOURCE, source, &[Write]),
            read,
        ),
        (
            "permission to store",
            &|frame| insert(frame, TARGET, target, &[Read]),
            write,
        ),
        (
            "another page",
            &|frame| insert(frame, BESIDE, other, &[Read]),
            read,
        ),
    ];
    let mut frame = RegionFrame::default();
    let restore = |frame: &mut RegionFrame| {
        insert(frame, SOURCE, source, &[Read]);
        insert(frame, TARGET, target, &[Write]);
        assert_eq!(run(frame), done);
        let pages = [Read, Write].map(|access| {
            let cell = streams::page_cells(access).next().expect("streams");
            frame.cell(cell)
        });
        assert_eq!(pages, [SOURCE, TARGET].map(u64::from), "pages in cells");
    };
    for (name, change, expected) in changes {
        restore(&mut frame);
        change(&mut frame);
        assert_eq!(run(&mut frame), expected, "{name}");
    }

    restore(&mut frame);
    insert(&mut frame, SOURCE, other, &[Read]);
    assert_eq!(run(&mut frame), done);
    // SAFETY: The region has returned, so nothing writes to the page.
    let stored = unsafe { std::slice::from_raw_parts(target, 28) };
    let expected = [&[0; 16], &[0x22; 8][..], &[0; 4]].concat();
    assert_eq!(stored, expected, "source at another host address");
}

/// Both cells of a stream always describe the same page, whichever of them has
/// a host register in the region that left them.
#[test]
fn regions_with_other_host_registers_agree_on_the_page_of_a_stream() {
    const FIRST: u32 = 0x2000;
    const SECOND: u32 = 0x3000;
    const SUMS: std::ops::Range<u32> = 5..25;
    // { loop0(0x1004,#2) } { r2 = memw(r0+#0) } { r3 = memw(r0+#4) }
    // { r1 = memw(r0++#4) } and { rN = add(rN,#1) } twice for each sum
    // { nop; nop }:endloop0 { jumpr r31 }
    let compiled: Vec<_> = (0..=SUMS.len())
        .map(|sums| {
            let mut code = vec![0x6900_c00a, 0x9180_c002, 0x9180_c023, 0x9b80_c021];
            for register in SUMS.take(sums) {
                code.extend([0xb000_c020 | register << 16 | register; 2]);
            }
            code.extend([0x7f00_8000, 0x7f00_c000, 0x529f_c000]);
            compile(&code, &HexagonRegisters::default())
        })
        .collect();
    let mut pages = [0x11, 0x22].map(|byte| Box::new(HostPage([byte; PAGE as usize])));
    let mut frame = RegionFrame::default();
    for (address, page) in [FIRST, SECOND].into_iter().zip(&mut pages) {
        // SAFETY: Both pages live until the end of the test, and only the code
        // of the regions uses them.
        unsafe { frame.insert_page(address, page.0.as_mut_ptr(), &[PageAccess::Read]) };
    }
    let load = |frame: &mut RegionFrame, region: usize, address| {
        let mut registers = HexagonRegisters::default();
        registers.r[0] = address;
        registers.r[31] = 0x9000;
        frame.load(&registers);
        let exit = compiled[region].run(frame, 0, 1000).expect("budget").1;
        assert_eq!(exit, RegionExit::Leave { pc: 0x9000 });
        frame.cell(1)
    };
    for region in 0..compiled.len() {
        for other in [0, SUMS.len()] {
            let steps = [
                (other, FIRST),
                (region, SECOND),
                (region, FIRST),
                (other, SECOND),
                (region, FIRST),
                (other, FIRST),
                (region, SECOND),
                (other, SECOND),
            ];
            for (step, (index, address)) in steps.into_iter().enumerate() {
                let expected = if address == FIRST {
                    0x1111_1111
                } else {
                    0x2222_2222
                };
                let loaded = load(&mut frame, index, address);
                assert_eq!(
                    loaded, expected,
                    "region {region}, other {other}, step {step}"
                );
            }
        }
    }
}

/// Scalar and vector access to the page of a stream.
const RECALLED: [Probe; 2] = [
    Probe {
        access: PageAccess::Read,
        bytes: 4,
        aligned: true,
        purpose: Purpose::Scalar,
        slot: 0,
    },
    Probe {
        access: PageAccess::Read,
        bytes: 128,
        aligned: false,
        purpose: Purpose::Line,
        slot: 0,
    },
];

/// The words come from llvm-mc. X2 has the guest address.
#[test]
fn aarch64_compares_an_address_with_the_page_of_its_stream() {
    let in_cells = Recent {
        page: Place::Cell(256),
        distance: Place::Cell(257),
    };
    let in_registers = Recent {
        page: Place::Register(19),
        distance: Place::Register(20),
    };
    let [scalar, line] = RECALLED;
    let recall = |probe, recent, result| {
        arm_code(false, |emitter| {
            let other = emitter.label();
            assert_eq!(emitter.recall_page(1, 2, probe, recent, other), result);
            emitter.bind(other);
        })
    };
    let expected = [
        0xf944_0010, // ldr x16, [x0, #2048]
        0x1214_5451, // and w17, w2, #0xfffff003
        0xeb10_023f, // cmp x17, x16
        0x5400_0041, // b.ne .+8
        0xf944_0411, // ldr x17, [x0, #2056]
    ];
    assert_eq!(recall(scalar, in_cells, 17), expected);
    // and w17, w2, #0xfffff003; cmp x17, x19; b.ne .+4
    let expected = [0x1214_5451, 0xeb13_023f, 0x5400_0021];
    assert_eq!(recall(scalar, in_registers, 20), expected);
    let expected = [
        0xf944_0010, // ldr x16, [x0, #2048]
        0xcb10_0051, // sub x17, x2, x16
        0xf13e_023f, // cmp x17, #3968
        0x5400_0048, // b.hi .+8
        0xf944_0411, // ldr x17, [x0, #2056]
    ];
    assert_eq!(recall(line, in_cells, 17), expected);

    // str x16, [x0, #2048]; str x17, [x0, #2056]
    let code = arm_code(false, |e| e.keep_page(in_cells, 17));
    assert_eq!(code, [0xf904_0010, 0xf904_0411]);
    // mov x19, x16; mov x20, x17
    let code = arm_code(false, |e| e.keep_page(in_registers, 17));
    assert_eq!(code, [0xaa10_03f3, 0xaa11_03f4]);
}

/// The bytes come from llvm-mc. R8 has the guest address.
#[test]
fn x86_compares_an_address_with_the_page_of_its_stream() {
    let code = |emit: &dyn Fn(&mut x86_64::Emitter<'_>)| {
        let mut code = CodeBuffer::new();
        let mut emitter = x86_64::Emitter::new(&mut code, false);
        emit(&mut emitter);
        emitter.finish().expect("branches");
        code.as_slice().to_vec()
    };
    let in_cells = Recent {
        page: Place::Cell(256),
        distance: Place::Cell(257),
    };
    // R12 and RBX
    let in_registers = Recent {
        page: Place::Register(12),
        distance: Place::Register(3),
    };
    let [scalar, line] = RECALLED;
    let recall = |probe, recent, result| {
        code(&|emitter| {
            let other = emitter.label();
            assert_eq!(emitter.recall_page(9, 8, probe, recent, other), result);
            emitter.bind(other);
        })
    };
    const MOVE: &[u8] = &[0x44, 0x89, 0xc1]; // mov ecx, r8d
    const DISTANCE: &[u8] = &[0x4c, 0x8b, 0x8f, 0x08, 0x08, 0, 0]; // mov r9, [rdi+2056]
    let expected = [
        MOVE,
        &[0x81, 0xe1, 0x03, 0xf0, 0xff, 0xff], // and ecx, -4093
        &[0x48, 0x3b, 0x8f, 0, 0x08, 0, 0],    // cmp rcx, [rdi+2048]
        &[0x0f, 0x85, 7, 0, 0, 0],             // jne .+13
        DISTANCE,
    ];
    assert_eq!(recall(scalar, in_cells, 9), expected.concat());
    let expected = [
        MOVE,
        &[0x4c, 0x29, 0xe1],                   // sub rcx, r12
        &[0x48, 0x81, 0xf9, 0x80, 0x0f, 0, 0], // cmp rcx, 3968
        &[0x0f, 0x87, 0, 0, 0, 0],             // ja .+6
    ];
    assert_eq!(recall(line, in_registers, 3), expected.concat());
    let expected = [
        MOVE,
        &[0x48, 0x2b, 0x8f, 0, 0x08, 0, 0], // sub rcx, [rdi+2048]
        &[0x48, 0x81, 0xf9, 0x80, 0x0f, 0, 0],
        &[0x0f, 0x87, 7, 0, 0, 0], // ja .+13
        DISTANCE,
    ];
    assert_eq!(recall(line, in_cells, 9), expected.concat());

    // mov [rdi+2048], rcx; mov [rdi+2056], r9
    let expected = [
        [0x48, 0x89, 0x8f, 0, 0x08, 0, 0],
        [0x4c, 0x89, 0x8f, 0x08, 0x08, 0, 0],
    ];
    assert_eq!(code(&|e| e.keep_page(in_cells, 9)), expected.concat());
    // mov r12, rcx; mov rbx, r9
    let expected = [0x49, 0x89, 0xcc, 0x4c, 0x89, 0xcb];
    assert_eq!(code(&|e| e.keep_page(in_registers, 9)), expected);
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

/// AArch64 code of the first packet of a region, up to its first jump without
/// a condition. If the packet has a conditional jump, the budget check of the
/// next one ends it.
fn first_packet(code: &[u32]) -> Vec<u32> {
    let code = [code, &[0x529f_c000]].concat(); // { jumpr r31 }
    let (words, packets) = region_code(&code);
    let words = &words[packets[0]..];
    let end = match packets.get(1) {
        Some(end) => end - packets[0],
        None => 1 + words.iter().position(is_jump).expect("B"),
    };
    words[..end].to_vec()
}

/// AArch64 code of a region, and where the code of each packet begins.
fn region_code(code: &[u32]) -> (Vec<u32>, Vec<usize>) {
    let registers = HexagonRegisters::default();
    let isa = HexagonIsa::V68;
    let nodes = form::form(isa, PC, &registers, Options::default(), &mut image(code));
    let mut offsets = Vec::new();
    let words = arm_code(false, |emitter| {
        let assembled = Assembly::new(&nodes, &[], false, 0).run(emitter);
        offsets = assembled.ok().expect("code").offsets;
    });
    (words, offsets.iter().map(|offset| offset / 4).collect())
}

/// B without a condition.
fn is_jump(word: &u32) -> bool {
    word >> 26 == 5
}

#[test]
fn a_loop_ends_with_one_branch() {
    let (code, _) = region_code(&LOOP);
    // B.cond over the next instruction.
    let skips = |word: u32| word & 0xffff_fff0 == 0x5400_0040;
    let twice = |words: &[u32]| skips(words[0]) && is_jump(&words[1]);
    assert!(!code.windows(2).any(twice), "{code:08x?}");
}

/// Packets with consecutive instructions of their code, and how many of them
/// compare or test.
const SHAPES: [(&str, &[u32], &[u32], usize); 15] = [
    // One comparison for the predicate and the branch.
    (
        "{ p0 = cmp.eq(r0,r1); if (p0.new) jump:nt 0x20 }",
        &[0x1400_c110],
        // cmp w1, w2; mov x3, #255; csel x3, x3, xzr, eq; str x3, [x0, #256];
        // b.eq
        &[
            0x6b02_003f,
            0xd280_1fe3,
            0x9a9f_0063,
            0xf900_8003,
            0x5400_01a0,
        ],
        1,
    ),
    // One comparison for the predicate and both selections, of which the
    // second one has the opposite condition.
    (
        "{ p0 = cmp.gt(r0,r1); if (p0.new) r2 = add(r3,#1); if (!p0.new) r2 = add(r4,#1) }",
        &[0xf240_4100, 0x7403_6022, 0x7484_e022],
        // csel x4, x5, x4, le
        &[0x9a84_d0a4],
        1,
    ),
    (
        "{ if (p0) r1 = memw(r2+#4) }",
        &[0x4182_c021],
        // ldr x17, [x17, #16]; ldr w19, [x17, x1]
        &[0xf940_0a31, 0xb861_6a33],
        1,
    ),
    // tbz w2, #0
    (
        "{ if (p0) r1 = memw(r2+#4) }",
        &[0x4182_c021],
        &[0x3600_0122],
        1,
    ),
    // tbnz w2, #0
    (
        "{ if (!p0) r1 = memub(r2+#4) }",
        &[0x4522_c081],
        &[0x3700_0122],
        1,
    ),
    // The old value of r1 is needed behind the load.
    (
        "{ r3 = add(r1,#1); if (p0) r1 = memw(r2+#4) }",
        &[0xb001_4023, 0x4182_c021],
        // add w1, w19, #1; tst x2, #0x1; csel x19, x4, x19, ne
        &[0x1100_0661, 0xf240_005f, 0x9a93_1093],
        2,
    ),
    // The predicate is computed behind the load, which can leave the region.
    (
        "{ p1 = cmp.gtu(r0,r1); if (p1.new) r2 = memw(r3+#0) }",
        &[0xf260_4101, 0x4383_c802],
        // ldr w19, [x17, x3]; cmp w1, w2; mov x3, #255; csel x1, xzr, x3, ls
        &[0xb863_6a33, 0x6b02_003f, 0xd280_1fe3, 0x9a83_93e1],
        3,
    ),
    (
        "{ r0 = memw(r0+#4) }",
        &[0x9180_c020],
        // ldr x17, [x17, #16]; ldr w19, [x17, x1]
        &[0xf940_0a31, 0xb861_6a33],
        1,
    ),
    (
        "{ p1 = cmp.gt(r0,#5); if (p0) r3 = add(r3,#1) }",
        &[0x7540_40a1, 0x7403_c023],
        // tst x3, #0x1; csel x19, x2, x19, ne
        &[0xf240_007f, 0x9a93_1053],
        2,
    ),
    (
        "{ memd(r2+#8) = r5:4 }",
        &[0xa1c2_c401],
        // orr x1, x1, x3, lsl #32; str x1, [x2]
        &[0xaa03_8021, 0xf900_0041],
        1,
    ),
    (
        "{ r0 = addasl(r1,r2,#3) }",
        &[0xc402_c160],
        // add w1, w1, w2, lsl #3
        &[0x0b02_0c21],
        0,
    ),
    // mvn w1, w1
    ("{ r0 = sub(#-1,r1) }", &[0x7661_ffe0], &[0x2a21_03e1], 0),
    // The load gets some bytes of the store if their addresses are near.
    (
        "{ memw(r1+#0) = r7 ; r4 = memw(r0+#0) }",
        &[0xa181_4700, 0x9180_c004],
        // sub x5, x3, x2; cmp x5, #4; b.lo; str w4, [x2]
        &[0xcb02_0065, 0xf100_10bf, 0x5400_01e3, 0xb900_0044],
        3,
    ),
    // The load always gets a byte of the store and does not read memory.
    (
        "{ memw(r1+#0) = r7 ; r4 = memub(r1+#1) }",
        &[0xa181_4700, 0x9121_c024],
        // ubfx x3, x1, #8, #8; str w1, [x2]
        &[0xd348_3c23, 0xb900_0041],
        2,
    ),
    // These bytes are different ones.
    (
        "{ memw(r1+#0) = r7 ; r4 = memw(r1+#4) }",
        &[0xa181_4700, 0x9181_c024],
        // ldr w1, [x17, x1]; ldr x3, [x0, #56]; str w3, [x2]
        &[0xb861_6a21, 0xf940_1c03, 0xb900_0043],
        2,
    ),
];

#[test]
fn operations_of_a_packet_share_instructions() {
    // CMP, SUBS and TST without a result.
    let compares = |word: &&u32| {
        let word = **word;
        word & 0x1f == 31 && matches!(word >> 24 & 0x7f, 0x6b | 0x71 | 0x72 | 0x6a)
    };
    for (name, packet, expected, count) in SHAPES {
        let code = first_packet(packet);
        let label = format!("{name}: {code:08x?}");
        let found = code.windows(expected.len()).any(|words| words == expected);
        assert!(found, "{label}");
        assert_eq!(code.iter().filter(compares).count(), count, "{label}");
    }
}

/// Three increments of each register that keeps a host register in the whole
/// region, and packets that use others: `{ Rd = add(Rs,#1) }` as (d, s).
const INCREMENTED: u32 = 15;
const INCREMENTS: usize = 3 * INCREMENTED as usize;
const CHAIN: [(u32, u32); 6] = [(20, 21), (22, 20), (23, 1), (24, 20), (20, 22), (25, 20)];

fn increments() -> Vec<(u32, u32)> {
    let registers = (0..INCREMENTED).cycle().take(INCREMENTS);
    registers
        .map(|register| (register, register))
        .chain(CHAIN)
        .collect()
}

fn block_of_increments() -> Vec<u32> {
    let mut code: Vec<_> = (increments().into_iter())
        .map(|(to, from)| 0xb000_c020 | from << 16 | to)
        .collect();
    code.push(0x529f_c000); // { jumpr r31 }
    code
}

#[test]
fn a_packet_finds_the_results_of_earlier_ones_in_registers() {
    let (words, packets) = region_code(&block_of_increments());
    // LDR Xt,[X0,#cell]
    let load = |cell: u32| move |word: &&u32| **word & !31 == 0xf940_0000 | cell << 10;
    // The entries of packets that expect copies are behind the other code.
    let entries = &packets[INCREMENTS + 1..INCREMENTS + CHAIN.len()];
    let usual = &words[packets[0]..entries[0]];
    let loads = |words: &[u32], cell| words.iter().filter(load(cell)).count();
    assert_eq!(loads(usual, 21), 1, "{usual:08x?}");
    for cell in [20, 22] {
        assert_eq!(loads(usual, cell), 0, "r{cell}: {usual:08x?}");
    }
    let mut copies = Vec::new();
    for &entry in entries {
        let words = &words[entry..];
        let end = words.iter().position(is_jump).expect("B");
        let cells: Vec<_> = (0..32)
            .filter(|&cell| loads(&words[..end], cell) != 0)
            .collect();
        assert_eq!(cells.len(), end, "{:08x?}", &words[..end]);
        copies.push(cells);
    }
    // R20 has a new value in front of the last packet.
    assert_eq!(
        copies,
        [vec![20], vec![20, 22], vec![20, 22], vec![22], vec![20]]
    );
}

#[test]
fn a_run_can_start_at_every_packet_of_a_block() {
    let mut registers = HexagonRegisters::default();
    for (index, register) in registers.r.iter_mut().enumerate() {
        *register = 1000 * index as u32;
    }
    let steps = increments();
    let region = compile(&block_of_increments(), &registers);
    for start in 0..steps.len() {
        let mut frame = RegionFrame::default();
        frame.load(&registers);
        let retired = (steps.len() - start) as u32 + 1;
        let exit = RegionExit::Leave {
            pc: registers.r[31],
        };
        assert_eq!(region.run(&mut frame, start, 100), Some((retired, exit)));
        let mut result = registers.clone();
        frame.store(&mut result, region.changed());
        let mut expected = registers.r;
        for &(to, from) in &steps[start..] {
            expected[to as usize] = expected[from as usize] + 1;
        }
        assert_eq!(result.r, expected, "from packet {start}");
    }
}

const LOOP: [u32; 5] = [
    0x6903_c028, // { loop0(0x1004,#100) }
    0x7f00_8000, // { nop
    0x3100_3801, //   r0 = add(r0,#1); r1 = add(r1,r0) }:endloop0
    0x7061_c002, // { r2 = r1 }
    0x529f_c000, // { jumpr r31 }
];

#[test]
fn hardware_loop_runs_inside_one_region_until_its_budget_or_end() {
    let mut registers = HexagonRegisters::default();
    registers.r[31] = 0x9000;
    let region = compile(&LOOP, &registers);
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
