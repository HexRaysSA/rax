//! The compression function for x86-64 hosts with AVX2 and BMI2 but no SHA
//! extensions, such as Intel cores from Haswell to Comet Lake.
//!
//! The rounds of one message form a chain of dependent scalar operations, FIPS
//! 180-4 section 6.2.2, and they set the speed. The message schedule depends
//! only on its own block, so vector instructions extend it between the scalar
//! instructions of the rounds. Each 256-bit register holds four schedule words
//! of one block in its low half and four of the next block in its high half.
//!
//! The first two blocks of a call extend both schedules during rounds 0 to 47
//! of the first block. After that, the second block of each pair extends two
//! thirds of the schedules of the next pair into a second table, and the first
//! block of that pair extends the rest. Spreading the vector instructions over
//! both blocks keeps them from crowding the rounds. A call with one block
//! extends only its own schedule, with 128-bit registers, because the high
//! halves would be unused work. Leaving them out saves 1% to 2% of the cycles
//! of such a call on a P-core of the i9-13900KF.
//!
//! This is assembly because its speed depends on that interleaving and on
//! keeping all eight working variables in registers.

use std::arch::naked_asm;
#[cfg(test)]
use std::ffi::c_void;
use std::mem::{MaybeUninit, offset_of};

use crate::{BLOCK, K};

/// Size and alignment of each table that the kernel walks in steps of 16
/// rounds. A walk ends when the low nine bits of its pointer are zero.
const TABLE: usize = 512;

/// Alignment of [`Frame`]. Its two tables differ only in address bit 9.
const FRAME: usize = 2 * TABLE;

/// Constants addressed from one register.
#[repr(C, align(512))]
struct Constants {
    /// Four round constants for the low 128-bit lane, repeated for the high.
    k: [[u32; 8]; 16],
    /// Shuffle that reverses the bytes within each 32-bit word.
    big_endian: [u8; 16],
    /// Shuffle that moves the low word of each quadword to words 0 and 1.
    to_low: [u8; 16],
    /// Shuffle that moves the low word of each quadword to words 2 and 3.
    to_high: [u8; 16],
}

static CONSTANTS: Constants = Constants {
    k: repeat_round_constants(),
    big_endian: [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12],
    to_low: [0, 1, 2, 3, 8, 9, 10, 11, Z, Z, Z, Z, Z, Z, Z, Z],
    to_high: [Z, Z, Z, Z, Z, Z, Z, Z, 0, 1, 2, 3, 8, 9, 10, 11],
};

/// A `VPSHUFB` index that produces a zero byte.
const Z: u8 = 0x80;

const fn repeat_round_constants() -> [[u32; 8]; 16] {
    let mut table = [[0; 8]; 16];
    let mut t = 0;
    while t < 64 {
        table[t / 4][t % 4] = K[t];
        table[t / 4][t % 4 + 4] = K[t];
        t += 1;
    }
    table
}

/// Memory that the kernel uses in place of its own stack frame. Only the
/// callee-saved registers go to the stack, where the unwinder can find them.
#[repr(C, align(1024))]
struct Frame {
    /// Two tables of schedule words plus round constants, laid out like
    /// [`Constants::k`]: the low half of each row belongs to the first block
    /// of a pair. The rounds read one table while the next pair fills the
    /// other.
    wk: [[[u32; 8]; 16]; 2],
    state: *mut u32,
    next: *const u8,
    end: *const u8,
    constants: *const Constants,
}

const _: () = {
    assert!(size_of::<[[u32; 8]; 16]>() == TABLE);
    assert!(align_of::<Constants>() == TABLE && offset_of!(Constants, k) == 0);
    assert!(align_of::<Frame>() == FRAME && offset_of!(Frame, wk) == 0);
};

/// Compresses `blocks` and returns true if the host has the instructions.
/// Otherwise leaves `state` unchanged.
pub(crate) fn compress(state: &mut [u32; 8], blocks: &[[u8; BLOCK]]) -> bool {
    let supported = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi2");
    if supported && !blocks.is_empty() {
        let mut frame = MaybeUninit::<Frame>::uninit();
        let range = blocks.as_ptr_range();
        // SAFETY: The host reports AVX2 and BMI2. `range` covers one or more
        // whole blocks of a live slice, and the kernel reads no other input.
        // `state` and `frame` are exclusive borrows that outlive the call, and
        // the kernel writes each part of the frame before reading it.
        unsafe {
            compress_avx2(
                state.as_mut_ptr(),
                range.start.cast(),
                range.end.cast(),
                frame.as_mut_ptr(),
                &CONSTANTS,
            )
        };
    }
    supported
}

/// Address of the kernel, for the test of its unwind information.
#[cfg(test)]
pub(crate) fn kernel_address() -> *const c_void {
    compress_avx2 as *const c_void
}

// Register assignment:
//   eax ebx ecx edx r8d r9d r10d r11d   working variables a to h
//   r13d r14d                           b ^ c, and choose then a ^ b; the two
//                                       exchange roles each round
//   esi edi                             temporaries
//   r15                                 row of the table that the rounds read
//   rbp                                 row of `Constants::k`
//   r12                                 row that the next schedule words fill
//   ymm0 to ymm3                        last 16 schedule words of both blocks
//   ymm4 to ymm7                        temporaries
//   ymm8 ymm9 ymm10                     `to_low`, `to_high` and `big_endian`

/// One round, FIPS 180-4 section 6.2.2, reading its sum of schedule word and
/// round constant from word `$word` of the row at `r15 + $row`. `$d` becomes
/// the next `e`, and `$h` the next `a`.
///
/// The sum is added to `h` first because it does not depend on this round's
/// `e` or `a`. Choose is `((f ^ g) & e) ^ g`, built in `$ab` before that
/// register receives `a ^ b`, so the round needs only two temporaries.
/// Majority is `((a ^ b) & (b ^ c)) ^ b`, and this round's `a ^ b` is the next
/// round's `b ^ c`. `$v0` to `$v2` hold vector instructions to run alongside.
/// On the path from `e` to the next `e`, `$v0` follows choose and Sigma1 but
/// precedes the last two additions. `$v1` and `$v2` follow the whole path.
macro_rules! round {
    (
        $a:literal, $b:literal, $d:literal, $e:literal, $f:literal, $g:literal, $h:literal,
        $bc:literal, $ab:literal, $row:expr, $word:literal, $v0:expr, $v1:expr, $v2:expr
    ) => {
        concat!(
            concat!("add ", $h, ", dword ptr "),
            concat!("[r15 + ", $row, " + 4 * ", $word, "]\n"),
            concat!("mov ", $ab, ", ", $f, "\n"),
            concat!("xor ", $ab, ", ", $g, "\n"),
            concat!("rorx edi, ", $e, ", 6\n"),
            concat!("and ", $ab, ", ", $e, "\n"),
            concat!("rorx esi, ", $e, ", 11\n"),
            concat!("xor esi, edi\n"),
            concat!("rorx edi, ", $e, ", 25\n"),
            concat!("xor ", $ab, ", ", $g, "\n"),
            concat!("xor esi, edi\n"),
            concat!("add ", $h, ", ", $ab, "\n"),
            $v0,
            concat!("mov ", $ab, ", ", $a, "\n"),
            concat!("xor ", $ab, ", ", $b, "\n"),
            concat!("add ", $h, ", esi\n"),
            concat!("rorx edi, ", $a, ", 2\n"),
            concat!("rorx esi, ", $a, ", 13\n"),
            concat!("and ", $bc, ", ", $ab, "\n"),
            concat!("add ", $d, ", ", $h, "\n"),
            $v1,
            concat!("xor esi, edi\n"),
            concat!("rorx edi, ", $a, ", 22\n"),
            concat!("xor ", $bc, ", ", $b, "\n"),
            concat!("xor esi, edi\n"),
            concat!("add esi, ", $bc, "\n"),
            concat!("add ", $h, ", esi\n"),
            $v2,
        )
    };
}

/// Four rounds that read their sums from the row at `r15 + $row`.
///
/// With `home`, `a` to `h` start in eax, ebx, ecx, edx, r8d, r9d, r10d and
/// r11d. With `swapped`, they start in the same registers with the halves
/// exchanged. Four rounds move each variable four places, so each placement
/// ends in the other. `$v0` to `$v11` are vector instructions to run
/// alongside, three per round.
macro_rules! four_rounds {
    (home, $($rest:tt)*) => {
        four_rounds!(@ "eax", "ebx", "ecx", "edx", "r8d", "r9d", "r10d", "r11d", $($rest)*)
    };
    (swapped, $($rest:tt)*) => {
        four_rounds!(@ "r8d", "r9d", "r10d", "r11d", "eax", "ebx", "ecx", "edx", $($rest)*)
    };
    (
        @ $a:literal, $b:literal, $c:literal, $d:literal,
        $e:literal, $f:literal, $g:literal, $h:literal, $row:expr
    ) => {
        four_rounds!(
            @ $a, $b, $c, $d, $e, $f, $g, $h, $row, "", "", "", "", "", "", "", "", "", "", "", ""
        )
    };
    (
        @ $a:literal, $b:literal, $c:literal, $d:literal,
        $e:literal, $f:literal, $g:literal, $h:literal, $row:expr,
        $v0:expr, $v1:expr, $v2:expr, $v3:expr, $v4:expr, $v5:expr,
        $v6:expr, $v7:expr, $v8:expr, $v9:expr, $v10:expr, $v11:expr
    ) => {
        concat!(
            round!($a, $b, $d, $e, $f, $g, $h, "r13d", "r14d", $row, 0, $v0, $v1, $v2),
            round!($h, $a, $c, $d, $e, $f, $g, "r14d", "r13d", $row, 1, $v3, $v4, $v5),
            round!($g, $h, $b, $c, $d, $e, $f, "r13d", "r14d", $row, 2, $v6, $v7, $v8),
            round!($f, $g, $a, $b, $c, $d, $e, "r14d", "r13d", $row, 3, $v9, $v10, $v11),
        )
    };
}

/// Eight rounds without vector work, reading four words from each of the two
/// rows at `r15`, from byte `$lane` of each row. The working variables start
/// and end in their home registers.
///
/// Short loops let a long message run mostly from the micro-op cache. With
/// sixteen rounds per pass and loops aligned to 16 bytes, an otherwise idle
/// P-core of the i9-13900KF took about 1250 of the 1780 micro-ops per block from
/// its legacy decoders. With eight rounds and 32 bytes it takes about 75, at
/// equal speed. Calls of 4 to 64 blocks still take most of theirs from there.
macro_rules! eight_rounds {
    ($lane:literal) => {
        concat!(
            four_rounds!(home, $lane),
            four_rounds!(swapped, concat!($lane, " + 32")),
        )
    };
}

/// Four rounds from the row at `r15 + $row` that also extend the schedule by
/// four words, with registers of width `$v`: "ymm" for both blocks of a pair,
/// "xmm" for one block.
///
/// The registers numbered `$w0` to `$w3` hold words `t - 16..t`, oldest first.
/// Words `t..t + 4` replace `$w0`, and their sum with the constants at
/// `rbp + $k` goes to `r15 + $out`. Each word needs sigma1 of the word two
/// before it, so the first two words of a group are finished before sigma1 of
/// the last two is known. AVX2 has no rotate: sigma0 combines two shifts per
/// rotation, and sigma1 shifts quadwords that hold each word twice.
macro_rules! four_rounds_and_extend {
    (
        $v:literal, $placement:ident, $row:literal,
        $w0:literal, $w1:literal, $w2:literal, $w3:literal, $k:literal, $out:literal
    ) => {
        four_rounds!(
            $placement,
            $row,
            // Words t - 15 and t - 7.
            concat!(
                concat!("vpalignr ", $v, "4, ", $v, $w1, ", ", $v, $w0, ", 4\n"),
                concat!("vpalignr ", $v, "5, ", $v, $w3, ", ", $v, $w2, ", 4\n"),
            ),
            // sigma0 of words t - 15, added to words t - 16 and t - 7.
            concat!(
                concat!("vpsrld ", $v, "6, ", $v, "4, 7\n"),
                concat!("vpaddd ", $v, $w0, ", ", $v, $w0, ", ", $v, "5\n"),
                concat!("vpslld ", $v, "7, ", $v, "4, 25\n"),
            ),
            concat!(
                concat!("vpsrld ", $v, "5, ", $v, "4, 3\n"),
                concat!("vpxor ", $v, "6, ", $v, "6, ", $v, "7\n"),
            ),
            concat!(
                concat!("vpsrld ", $v, "7, ", $v, "4, 18\n"),
                concat!("vpxor ", $v, "6, ", $v, "6, ", $v, "5\n"),
                concat!("vpslld ", $v, "4, ", $v, "4, 14\n"),
            ),
            concat!(
                concat!("vpxor ", $v, "6, ", $v, "6, ", $v, "7\n"),
                // Words t - 2 and t - 1, each doubled into a quadword.
                concat!("vpshufd ", $v, "5, ", $v, $w3, ", 0xfa\n"),
            ),
            concat!(
                concat!("vpxor ", $v, "6, ", $v, "6, ", $v, "4\n"),
                // sigma1 of those words.
                concat!("vpsrld ", $v, "7, ", $v, "5, 10\n"),
                concat!("vpsrlq ", $v, "4, ", $v, "5, 17\n"),
            ),
            concat!(
                concat!("vpaddd ", $v, $w0, ", ", $v, $w0, ", ", $v, "6\n"),
                concat!("vpsrlq ", $v, "5, ", $v, "5, 19\n"),
                concat!("vpxor ", $v, "7, ", $v, "7, ", $v, "4\n"),
            ),
            concat!(
                concat!("vpxor ", $v, "7, ", $v, "7, ", $v, "5\n"),
                concat!("vpshufb ", $v, "7, ", $v, "7, ", $v, "8\n"),
            ),
            concat!(
                // Words t and t + 1 are complete.
                concat!("vpaddd ", $v, $w0, ", ", $v, $w0, ", ", $v, "7\n"),
                concat!("vpshufd ", $v, "5, ", $v, $w0, ", 0x50\n"),
            ),
            concat!(
                concat!("vpsrld ", $v, "7, ", $v, "5, 10\n"),
                concat!("vpsrlq ", $v, "4, ", $v, "5, 17\n"),
                concat!("vpsrlq ", $v, "5, ", $v, "5, 19\n"),
            ),
            concat!(
                concat!("vpxor ", $v, "7, ", $v, "7, ", $v, "4\n"),
                concat!("vpxor ", $v, "7, ", $v, "7, ", $v, "5\n"),
                concat!("vpshufb ", $v, "7, ", $v, "7, ", $v, "9\n"),
            ),
            concat!(
                concat!("vpaddd ", $v, $w0, ", ", $v, $w0, ", ", $v, "7\n"),
                concat!("vpaddd ", $v, "4, ", $v, $w0, ", "),
                concat!($v, "word ptr [rbp + ", $k, "]\n"),
                concat!("vmovdqa ", $v, "word ptr [r15 + ", $out, "], ", $v, "4\n"),
            )
        )
    };
}

/// Eight rounds that extend the schedule of both blocks by four words: the
/// instructions of [`four_rounds_and_extend`], spread twice as thin.
///
/// The rounds read the rows at `r15 + $row` and `r15 + $row + 32`, and the
/// working variables start and end in their home registers. The sum of the new
/// words with the constants at `rbp + $k` goes to `r12 + $k`.
macro_rules! eight_rounds_and_extend {
    ($row:literal, $w0:literal, $w1:literal, $w2:literal, $w3:literal, $k:literal) => {
        concat!(
            four_rounds!(
                home,
                $row,
                // Words t - 15 and t - 7.
                concat!(
                    concat!("vpalignr ymm4, ", $w1, ", ", $w0, ", 4\n"),
                    concat!("vpalignr ymm5, ", $w3, ", ", $w2, ", 4\n"),
                ),
                // sigma0 of words t - 15, added to words t - 16 and t - 7.
                concat!(
                    "vpsrld ymm6, ymm4, 7\n",
                    concat!("vpaddd ", $w0, ", ", $w0, ", ymm5\n"),
                ),
                "vpslld ymm7, ymm4, 25\n",
                concat!("vpsrld ymm5, ymm4, 3\n", "vpxor ymm6, ymm6, ymm7\n"),
                concat!("vpsrld ymm7, ymm4, 18\n", "vpxor ymm6, ymm6, ymm5\n"),
                "vpslld ymm4, ymm4, 14\n",
                "vpxor ymm6, ymm6, ymm7\n",
                // Words t - 2 and t - 1, each doubled into a quadword.
                concat!("vpshufd ymm5, ", $w3, ", 0xfa\n"),
                "vpxor ymm6, ymm6, ymm4\n",
                // sigma1 of those words.
                concat!("vpsrld ymm7, ymm5, 10\n", "vpsrlq ymm4, ymm5, 17\n"),
                concat!("vpaddd ", $w0, ", ", $w0, ", ymm6\n"),
                "vpsrlq ymm5, ymm5, 19\n"
            ),
            four_rounds!(
                swapped,
                concat!($row, " + 32"),
                "vpxor ymm7, ymm7, ymm4\n",
                "vpxor ymm7, ymm7, ymm5\n",
                "vpshufb ymm7, ymm7, ymm8\n",
                // Words t and t + 1 are complete.
                concat!("vpaddd ", $w0, ", ", $w0, ", ymm7\n"),
                concat!("vpshufd ymm5, ", $w0, ", 0x50\n"),
                concat!("vpsrld ymm7, ymm5, 10\n", "vpsrlq ymm4, ymm5, 17\n"),
                "vpsrlq ymm5, ymm5, 19\n",
                "vpxor ymm7, ymm7, ymm4\n",
                "vpxor ymm7, ymm7, ymm5\n",
                "vpshufb ymm7, ymm7, ymm9\n",
                concat!("vpaddd ", $w0, ", ", $w0, ", ymm7\n"),
                concat!(
                    concat!("vpaddd ymm4, ", $w0, ", ymmword ptr [rbp + ", $k, "]\n"),
                    concat!("vmovdqa ymmword ptr [r12 + ", $k, "], ymm4\n"),
                )
            ),
        )
    };
}

/// Rounds 0 to 47 of the first block in a table, extending the schedule by
/// 48 words with registers of width `$v`. Expects r15 and rbp at row 0 of the
/// table and of the constants, and leaves them at rows 12 and 16.
macro_rules! rounds_0_to_47_and_extend {
    ($v:literal) => {
        concat!(
            "sub rbp, -128\n",
            "mov r13d, ebx\n",
            "xor r13d, ecx\n",
            ".p2align 5\n",
            "2:\n",
            four_rounds_and_extend!($v, home, "0", "0", "1", "2", "3", "0", "128"),
            four_rounds_and_extend!($v, swapped, "32", "1", "2", "3", "0", "32", "160"),
            four_rounds_and_extend!($v, home, "64", "2", "3", "0", "1", "64", "192"),
            four_rounds_and_extend!($v, swapped, "96", "3", "0", "1", "2", "96", "224"),
            "sub r15, -128\n",
            "sub rbp, -128\n",
            "test ebp, {table} - 1\n",
            "jnz 2b\n",
        )
    };
}

/// Loads, byte-swaps and stores the first 16 schedule words of the blocks at
/// `$lo` and `$hi`, one per 128-bit lane. The sums with the constants at `rbp`
/// go to the table at `$table`.
macro_rules! load_pair {
    ($lo:literal, $hi:literal, $table:literal) => {
        concat!(
            concat!("vmovdqu xmm0, xmmword ptr [", $lo, "]\n"),
            concat!("vmovdqu xmm1, xmmword ptr [", $lo, " + 16]\n"),
            concat!("vmovdqu xmm2, xmmword ptr [", $lo, " + 32]\n"),
            concat!("vmovdqu xmm3, xmmword ptr [", $lo, " + 48]\n"),
            concat!("vinserti128 ymm0, ymm0, xmmword ptr [", $hi, "], 1\n"),
            concat!("vinserti128 ymm1, ymm1, xmmword ptr [", $hi, " + 16], 1\n"),
            concat!("vinserti128 ymm2, ymm2, xmmword ptr [", $hi, " + 32], 1\n"),
            concat!("vinserti128 ymm3, ymm3, xmmword ptr [", $hi, " + 48], 1\n"),
            "vpshufb ymm0, ymm0, ymm10\n",
            "vpshufb ymm1, ymm1, ymm10\n",
            "vpshufb ymm2, ymm2, ymm10\n",
            "vpshufb ymm3, ymm3, ymm10\n",
            "vpaddd ymm4, ymm0, ymmword ptr [rbp]\n",
            "vpaddd ymm5, ymm1, ymmword ptr [rbp + 32]\n",
            "vpaddd ymm6, ymm2, ymmword ptr [rbp + 64]\n",
            "vpaddd ymm7, ymm3, ymmword ptr [rbp + 96]\n",
            concat!("vmovdqa ymmword ptr [", $table, "], ymm4\n"),
            concat!("vmovdqa ymmword ptr [", $table, " + 32], ymm5\n"),
            concat!("vmovdqa ymmword ptr [", $table, " + 64], ymm6\n"),
            concat!("vmovdqa ymmword ptr [", $table, " + 96], ymm7\n"),
        )
    };
}

/// [`load_pair`] for the one block at `$block`, into the low lane only.
macro_rules! load_block {
    ($block:literal, $table:literal) => {
        concat!(
            concat!("vmovdqu xmm0, xmmword ptr [", $block, "]\n"),
            concat!("vmovdqu xmm1, xmmword ptr [", $block, " + 16]\n"),
            concat!("vmovdqu xmm2, xmmword ptr [", $block, " + 32]\n"),
            concat!("vmovdqu xmm3, xmmword ptr [", $block, " + 48]\n"),
            "vpshufb xmm0, xmm0, xmm10\n",
            "vpshufb xmm1, xmm1, xmm10\n",
            "vpshufb xmm2, xmm2, xmm10\n",
            "vpshufb xmm3, xmm3, xmm10\n",
            "vpaddd xmm4, xmm0, xmmword ptr [rbp]\n",
            "vpaddd xmm5, xmm1, xmmword ptr [rbp + 32]\n",
            "vpaddd xmm6, xmm2, xmmword ptr [rbp + 64]\n",
            "vpaddd xmm7, xmm3, xmmword ptr [rbp + 96]\n",
            concat!("vmovdqa xmmword ptr [", $table, "], xmm4\n"),
            concat!("vmovdqa xmmword ptr [", $table, " + 32], xmm5\n"),
            concat!("vmovdqa xmmword ptr [", $table, " + 64], xmm6\n"),
            concat!("vmovdqa xmmword ptr [", $table, " + 96], xmm7\n"),
        )
    };
}

/// Loads the hash state at `$state` into the working variables.
macro_rules! load_state {
    ($state:literal) => {
        concat!(
            concat!("mov eax, dword ptr [", $state, "]\n"),
            concat!("mov ebx, dword ptr [", $state, " + 4]\n"),
            concat!("mov ecx, dword ptr [", $state, " + 8]\n"),
            concat!("mov edx, dword ptr [", $state, " + 12]\n"),
            concat!("mov r8d, dword ptr [", $state, " + 16]\n"),
            concat!("mov r9d, dword ptr [", $state, " + 20]\n"),
            concat!("mov r10d, dword ptr [", $state, " + 24]\n"),
            concat!("mov r11d, dword ptr [", $state, " + 28]\n"),
        )
    };
}

/// Adds the working variables to the hash state. Expects r15 in the frame, and
/// leaves the new state in the working variables.
macro_rules! add_to_state {
    () => {
        concat!(
            "mov rdi, r15\n",
            "and rdi, -{frame}\n",
            "mov rdi, qword ptr [rdi + {state}]\n",
            "add eax, dword ptr [rdi]\n",
            "add ebx, dword ptr [rdi + 4]\n",
            "add ecx, dword ptr [rdi + 8]\n",
            "add edx, dword ptr [rdi + 12]\n",
            "add r8d, dword ptr [rdi + 16]\n",
            "add r9d, dword ptr [rdi + 20]\n",
            "add r10d, dword ptr [rdi + 24]\n",
            "add r11d, dword ptr [rdi + 28]\n",
            "mov dword ptr [rdi], eax\n",
            "mov dword ptr [rdi + 4], ebx\n",
            "mov dword ptr [rdi + 8], ecx\n",
            "mov dword ptr [rdi + 12], edx\n",
            "mov dword ptr [rdi + 16], r8d\n",
            "mov dword ptr [rdi + 20], r9d\n",
            "mov dword ptr [rdi + 24], r10d\n",
            "mov dword ptr [rdi + 28], r11d\n",
        )
    };
}

/// Pushes a callee-saved register and tells the unwinder where to find it.
#[cfg(windows)]
macro_rules! push {
    ($register:literal) => {
        concat!(
            concat!("push ", $register, "\n"),
            concat!(".seh_pushreg ", $register, "\n"),
        )
    };
}

/// Pushes a callee-saved register and tells the unwinder where to find it.
#[cfg(not(windows))]
macro_rules! push {
    ($register:literal) => {
        concat!(
            concat!("push ", $register, "\n"),
            ".cfi_adjust_cfa_offset 8\n",
            concat!(".cfi_rel_offset ", $register, ", 0\n"),
        )
    };
}

/// Undoes [`push`]. This needs no directives, because the Windows unwinder
/// decodes the instructions of an epilogue.
#[cfg(windows)]
macro_rules! pop {
    ($register:literal) => {
        concat!("pop ", $register, "\n")
    };
}

/// Undoes [`push`].
#[cfg(not(windows))]
macro_rules! pop {
    ($register:literal) => {
        concat!(
            concat!("pop ", $register, "\n"),
            ".cfi_adjust_cfa_offset -8\n",
            concat!(".cfi_restore ", $register, "\n"),
        )
    };
}

/// Compresses the blocks from `next` up to `end`.
///
/// The compiler writes no unwind information for a naked function, so the
/// kernel describes the registers that it saves. Windows requires that of a
/// function that changes them, and debuggers and profilers need it to find the
/// caller. The kernel stores nothing below the stack pointer, because Windows
/// has no red zone, and calls nothing, so it may leave the stack pointer
/// unaligned. Every vector register is volatile in the System V ABI, which the
/// compiler accounts for in callers on Windows.
///
/// # Safety
///
/// The host must support AVX2 and BMI2. `state` must be valid for reading
/// and writing eight words. `next..end` must be a readable range of one or more
/// whole blocks. `frame` must be valid for writing and aligned, and must not
/// overlap the other arguments. `constants` must point to [`CONSTANTS`].
#[unsafe(naked)]
unsafe extern "sysv64" fn compress_avx2(
    state: *mut u32,
    next: *const u8,
    end: *const u8,
    frame: *mut Frame,
    constants: *const Constants,
) {
    naked_asm!(
        #[cfg(windows)]
        ".seh_proc {kernel}",
        #[cfg(not(windows))]
        ".cfi_startproc",
        push!("rbx"),
        push!("rbp"),
        push!("r12"),
        push!("r13"),
        push!("r14"),
        push!("r15"),
        #[cfg(windows)]
        ".seh_endprologue",
        "mov qword ptr [rcx + {state}], rdi",
        "mov qword ptr [rcx + {next}], rsi",
        "mov qword ptr [rcx + {end}], rdx",
        "mov qword ptr [rcx + {constants}], r8",
        "mov r15, rcx",
        "mov rbp, r8",
        "vbroadcasti128 ymm8, xmmword ptr [rbp + {to_low}]",
        "vbroadcasti128 ymm9, xmmword ptr [rbp + {to_high}]",
        "vbroadcasti128 ymm10, xmmword ptr [rbp + {big_endian}]",
        "lea r14, [rsi + 64]",
        "cmp r14, rdx",
        load_state!("rdi"),
        "je 3f",
        // The first pair: rounds 0 to 47 of its first block extend both
        // schedules, then rounds 48 to 63 follow.
        load_pair!("rsi", "r14", "r15"),
        rounds_0_to_47_and_extend!("ymm"),
        // The remaining rounds of a first block, from the low half of each
        // row, until r15 reaches the end of the table.
        ".p2align 5",
        "4:",
        eight_rounds!("0"),
        "add r15, 64",
        "test r15d, {table} - 1",
        "jnz 4b",
        "sub r15, {table}",
        add_to_state!(),
        // The second block of the pair, if any.
        "mov rsi, r15",
        "and rsi, -{frame}",
        "mov rdi, qword ptr [rsi + {next}]",
        "add rdi, 64",
        "cmp rdi, qword ptr [rsi + {end}]",
        "je 9f",
        "mov qword ptr [rsi + {next}], rdi",
        "lea r14, [rdi + 64]",
        "cmp r14, qword ptr [rsi + {end}]",
        "je 8f",
        // Another pair follows. The last block of an odd count is its own
        // partner, and the copy goes unused. Its first 16 words go to the
        // other table, and the second block extends its schedules by 32 words.
        "lea r12, [rdi + 128]",
        "cmp r12, qword ptr [rsi + {end}]",
        "cmove r12, r14",
        "mov rdi, r15",
        "xor rdi, {table}",
        "mov rbp, qword ptr [rsi + {constants}]",
        load_pair!("r14", "r12", "rdi"),
        "lea r12, [rdi + 128]",
        "sub rbp, -128",
        "add r15, 16",
        "mov r13d, ebx",
        "xor r13d, ecx",
        // Thirty-two rounds that extend the schedules by 16 words. The second
        // block of a pair runs this twice from the high half of rows 0 to 15,
        // and fills rows 4 to 11 of the other table. The first block of the
        // next pair runs it once from the low half of rows 0 to 7, and fills
        // rows 12 to 15 of its own table.
        ".p2align 5",
        "6:",
        eight_rounds_and_extend!("0", "ymm0", "ymm1", "ymm2", "ymm3", "0"),
        eight_rounds_and_extend!("64", "ymm1", "ymm2", "ymm3", "ymm0", "32"),
        eight_rounds_and_extend!("128", "ymm2", "ymm3", "ymm0", "ymm1", "64"),
        eight_rounds_and_extend!("192", "ymm3", "ymm0", "ymm1", "ymm2", "96"),
        "add r15, 256",
        "sub rbp, -128",
        "sub r12, -128",
        // rbp now points 384 bytes into the constants after the second run for
        // a second block, 256 after the first, and 512 after a first block.
        "test ebp, 128",
        "jnz 5f",
        "test ebp, 256",
        "jnz 6b",
        "jmp 4b",
        "5:",
        "sub r15, {table} + 16",
        add_to_state!(),
        // The first block of the next pair, from the other table.
        "mov rsi, r15",
        "and rsi, -{frame}",
        "mov rdi, qword ptr [rsi + {next}]",
        "add rdi, 64",
        "mov qword ptr [rsi + {next}], rdi",
        "xor r15, {table}",
        "lea r12, [r15 + 384]",
        "mov rbp, qword ptr [rsi + {constants}]",
        "add rbp, 384",
        "mov r13d, ebx",
        "xor r13d, ecx",
        "jmp 6b",
        // A call with one block: rounds 0 to 47 extend its schedule alone,
        // then rounds 48 to 63 and the return follow the path of a pair.
        "3:",
        load_block!("rsi", "r15"),
        rounds_0_to_47_and_extend!("xmm"),
        "jmp 4b",
        // The second block of the last pair, from the high half of each row.
        "8:",
        "mov r13d, ebx",
        "xor r13d, ecx",
        ".p2align 5",
        "7:",
        eight_rounds!("16"),
        "add r15, 64",
        "test r15d, {table} - 1",
        "jnz 7b",
        "sub r15, {table}",
        add_to_state!(),
        // The Windows unwinder recognizes an epilogue that consists of pops and
        // a return, so VZEROUPPER comes before it. The epilogue stands at the
        // end because the directives of the pops apply to all code after them.
        "9:",
        "vzeroupper",
        pop!("r15"),
        pop!("r14"),
        pop!("r13"),
        pop!("r12"),
        pop!("rbp"),
        pop!("rbx"),
        "ret",
        #[cfg(windows)]
        ".seh_endproc",
        #[cfg(not(windows))]
        ".cfi_endproc",
        #[cfg(windows)]
        kernel = sym compress_avx2,
        table = const TABLE,
        frame = const FRAME,
        state = const offset_of!(Frame, state),
        next = const offset_of!(Frame, next),
        end = const offset_of!(Frame, end),
        constants = const offset_of!(Frame, constants),
        big_endian = const offset_of!(Constants, big_endian),
        to_low = const offset_of!(Constants, to_low),
        to_high = const offset_of!(Constants, to_high),
    )
}
