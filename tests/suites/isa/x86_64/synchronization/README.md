# Synchronization Primitives Test Suite

This directory contains tests for the x86-64 instructions that lock-free and concurrent code uses: compare-and-exchange, exchange, exchange-and-add, the LOCK prefix and the fences.

## Overview

Each test runs a short instruction sequence on one emulated CPU and checks registers, memory and flags. The tests do not check atomicity or ordering between several CPUs.

## Test Files

| File | Tests |
| --- | --- |
| `cmpxchg.rs` | CMPXCHG with register operands, described below |
| `cmpxchg_extended.rs` | CMPXCHG with memory operands and LOCK, addressing forms, flags, retry and ABA patterns |
| `cmpxchg8b_cmpxchg16b.rs` | CMPXCHG8B and CMPXCHG16B: success, partial matches, LOCK, counters and lock-free updates |
| `cmpxchg8b_extended.rs` | More CMPXCHG8B cases: addressing forms, a pointer with a counter, the ABA case and retries |
| `cmpxchg16b_extended.rs` | More CMPXCHG16B cases: LOCK, sequential updates and a pointer with a counter |
| `lock_prefix.rs` | LOCK with arithmetic, logical, bit-test, XADD and CMPXCHG instructions, and #UD for illegal uses |
| `xadd.rs` | XADD with register and memory operands, and its flags |
| `xadd_extended.rs` | More XADD cases: LOCK, addressing forms, boundary values and counter patterns |
| `xchg_extended.rs` | XCHG with register and memory operands, short encodings and addressing forms |
| `lfence_ordering.rs` | LFENCE between loads, branches and stores |
| `mfence_ordering.rs` | MFENCE, SFENCE and PAUSE |

### cmpxchg.rs - CMPXCHG (Compare and Exchange)

Tests for the register forms of the CMPXCHG instruction, which implements a compare-and-swap operation.

**Opcodes:**
- `0F B0`: 8-bit CMPXCHG (CMPXCHG r/m8, r8)
- `0F B1`: 16/32/64-bit CMPXCHG (CMPXCHG r/m16/32/64, r16/32/64)

**Semantics:**
```
if (destination == RAX/EAX/AX/AL) {
    ZF = 1
    destination = source
} else {
    ZF = 0
    RAX/EAX/AX/AL = destination
}
```

**Test Categories:**

1. **Basic 8-bit Register Tests (4 tests)**
   - `test_cmpxchg_8bit_equal_success`: BL == AL, exchange occurs, ZF set
   - `test_cmpxchg_8bit_not_equal_failure`: BL != AL, no exchange, ZF clear
   - `test_cmpxchg_8bit_with_zero`: Both values are zero
   - `test_cmpxchg_8bit_max_values`: BL == AL == 0xFF

2. **16-bit Register Tests (3 tests)**
   - `test_cmpxchg_16bit_equal_success`: BX == AX, exchange occurs
   - `test_cmpxchg_16bit_not_equal_failure`: BX != AX, no exchange
   - `test_cmpxchg_16bit_max_values`: BX == AX == 0xFFFF

3. **32-bit Register Tests (4 tests)**
   - `test_cmpxchg_32bit_equal_success`: EBX == EAX, exchange occurs
   - `test_cmpxchg_32bit_not_equal_failure`: EBX != EAX, no exchange
   - `test_cmpxchg_32bit_max_values`: EBX == EAX == 0xFFFFFFFF
   - `test_cmpxchg_32bit_zeros_upper`: 32-bit operation zeros upper 32 bits of RAX

4. **64-bit Register Tests (3 tests)**
   - `test_cmpxchg_64bit_equal_success`: RBX == RAX, exchange occurs
   - `test_cmpxchg_64bit_not_equal_failure`: RBX != RAX, no exchange
   - `test_cmpxchg_64bit_max_values`: RBX == RAX == 0xFFFFFFFFFFFFFFFF

5. **Different Register Combinations (1 test)**
   - `test_cmpxchg_edx_esi`: Tests CMPXCHG with registers other than RAX

6. **Flag Behavior Tests (5 tests)**
   - `test_cmpxchg_zf_set_on_success`: ZF set when values match
   - `test_cmpxchg_zf_clear_on_failure`: ZF clear when values don't match
   - `test_cmpxchg_sets_arithmetic_flags`: CF, SF set from comparison
   - `test_cmpxchg_cf_set_on_borrow`: CF set on unsigned underflow
   - `test_cmpxchg_parity_flag`: PF set for even number of 1-bits

7. **Signed Value Tests (1 test)**
   - `test_cmpxchg_signed_negative_values`: Tests with negative signed values

8. **Register Property Tests (3 tests)**
   - `test_cmpxchg_src_unchanged`: Source register unchanged by CMPXCHG
   - `test_cmpxchg_with_rax_as_source`: Using RAX as source operand
   - `test_cmpxchg_8bit_preserves_upper_rax`: 8-bit operation preserves AH

9. **Practical Patterns (5 tests)**
   - `test_cmpxchg_practical_cas_pattern`: Basic CAS success pattern
   - `test_cmpxchg_cas_failure_pattern`: CAS failure when values differ
   - `test_cmpxchg_chained_operations`: Multiple sequential CAS operations
   - `test_cmpxchg_counter_increment_pattern`: Atomic counter increment
   - `test_cmpxchg_boundary_transition`: Signed value boundary testing

**Total: 29 tests**

## CMPXCHG8B and CMPXCHG16B

CMPXCHG8B compares EDX:EAX with a 64-bit memory operand and stores ECX:EBX. CMPXCHG16B compares RDX:RAX with a 128-bit memory operand and stores RCX:RBX. The emulator implements both. `cmpxchg8b_cmpxchg16b.rs`, `cmpxchg8b_extended.rs` and `cmpxchg16b_extended.rs` test them:
- 64-bit and 128-bit success, failure and partial matches
- Use with the LOCK prefix
- A pointer or value with a version counter, including the ABA case
- Lock-free updates and retries

## Test Methodology

The tests in `cmpxchg.rs` follow the same pattern:
1. Set up initial register values using MOV instructions
2. Execute CMPXCHG instruction
3. Execute HLT to stop the emulator
4. Verify register states and RFLAGS conditions

Tests use raw x86-64 machine code bytes for precise control over instruction encoding. The memory tests also set up and check guest memory.

## Patterns Covered

`cmpxchg.rs` tests these patterns with registers:
- A successful and a failed compare-and-swap
- Several compare-and-swap operations in sequence
- A counter increment
- A change across the signed boundary

`cmpxchg_extended.rs` and `cmpxchg8b_extended.rs` contain the ABA cases.

## Key Features Tested

- **Success indication**: ZF shows success or failure
- **Value preservation**: Source registers unchanged
- **Flag behavior**: `cmpxchg.rs` checks ZF, CF, SF and PF. `cmpxchg_extended.rs` also checks AF, and the XADD tests check OF
- **Operand sizes**: 8-bit, 16-bit, 32-bit, 64-bit variants
- **Signed values**: Negative operands
- **Register effects**: Upper bits zeroed for 32-bit operations
- **Sequential operations**: Chaining multiple CAS operations
- **Edge cases**: Zero values, max values, boundary transitions

## Running the Tests

To run all synchronization tests:
```bash
cargo test --test x86_64 --features x86_64-suite x86_64_sync_
```

To run only `cmpxchg.rs`, or one of its test categories:
```bash
# cmpxchg.rs
cargo test --test x86_64 --features x86_64-suite x86_64_sync_cmpxchg::

# All 8-bit tests
cargo test --test x86_64 --features x86_64-suite x86_64_sync_cmpxchg::test_cmpxchg_8bit

# All flag behavior tests
cargo test --test x86_64 --features x86_64-suite -- \
  x86_64_sync_cmpxchg::test_cmpxchg_zf x86_64_sync_cmpxchg::test_cmpxchg_cf \
  x86_64_sync_cmpxchg::test_cmpxchg_sets_arithmetic_flags \
  x86_64_sync_cmpxchg::test_cmpxchg_parity_flag

# All practical pattern tests
cargo test --test x86_64 --features x86_64-suite -- \
  test_cmpxchg_practical_cas_pattern test_cmpxchg_cas_failure_pattern \
  test_cmpxchg_chained_operations test_cmpxchg_counter_increment_pattern \
  test_cmpxchg_boundary_transition
```

The filters are plain substrings, not regular expressions. Check the number of tests that ran, because a filter that matches nothing also succeeds.

## Implementation Notes

- CMPXCHG supports register and memory operands
- LOCK is supported on the instructions that allow it with a memory destination, and other uses raise #UD
- `cmpxchg.rs` tests the register forms. The other files test the memory and LOCK forms
