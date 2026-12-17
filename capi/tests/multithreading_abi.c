/* Compile-time downstream C11 contract for ABI 1.20 multithreading surfaces. */
#include "rax.h"
#include <stddef.h>

_Static_assert(RAX_API_MAJOR == 1u && RAX_API_MINOR >= 20u, "multithreading ABI version");
_Static_assert(RAX_THREADING_AUTO == 0u && RAX_THREADING_PARALLEL == 1u &&
                   RAX_THREADING_DETERMINISTIC == 2u,
               "threading mode constants");
_Static_assert(RAX_VM_MAX_VCPUS == 64u, "max vcpu count");

_Static_assert(sizeof(rax_vm_config) == 56u, "rax_vm_config size");
_Static_assert(offsetof(rax_vm_config, size) == 0u, "size offset");
_Static_assert(offsetof(rax_vm_config, arch) == 4u, "arch offset");
_Static_assert(offsetof(rax_vm_config, mode) == 8u, "mode offset");
_Static_assert(offsetof(rax_vm_config, vcpu_count) == 12u, "vcpu_count offset");
_Static_assert(offsetof(rax_vm_config, mem_base) == 16u, "mem_base offset");
_Static_assert(offsetof(rax_vm_config, mem_size) == 24u, "mem_size offset");
_Static_assert(offsetof(rax_vm_config, mem_perms) == 32u, "mem_perms offset");
_Static_assert(offsetof(rax_vm_config, flags) == 36u, "flags offset");
_Static_assert(offsetof(rax_vm_config, threading_mode) == 40u, "threading_mode offset");
_Static_assert(offsetof(rax_vm_config, _reserved) == 44u, "_reserved offset");
_Static_assert(offsetof(rax_vm_config, riscv_ext) == 48u, "riscv_ext offset");

_Static_assert(sizeof(rax_batch_item) == sizeof(const void *) + sizeof(size_t) + 16u,
               "rax_batch_item size");

void rax_multithreading_abi_signatures(void) {
    rax_status (*open_fn)(const rax_vm_config *, rax_vm **) = rax_vm_open;
    void (*close_fn)(rax_vm *) = rax_vm_close;
    uint32_t (*count_fn)(const rax_vm *) = rax_vm_vcpu_count;
    rax_status (*map_fn)(rax_vm *, uint64_t, uint64_t, uint32_t) = rax_vm_mem_map;
    rax_status (*read_fn)(const rax_vm *, uint64_t, void *, size_t) = rax_vm_mem_read;
    rax_status (*write_fn)(rax_vm *, uint64_t, const void *, size_t) = rax_vm_mem_write;
    rax_status (*reg_r_fn)(rax_vm *, uint32_t, int, void *, size_t *) = rax_vm_vcpu_reg_read;
    rax_status (*reg_w_fn)(rax_vm *, uint32_t, int, const void *) = rax_vm_vcpu_reg_write;
    rax_status (*reg_r64_fn)(rax_vm *, uint32_t, int, uint64_t *) = rax_vm_vcpu_reg_read_u64;
    rax_status (*reg_w64_fn)(rax_vm *, uint32_t, int, uint64_t) = rax_vm_vcpu_reg_write_u64;
    rax_status (*run_fn)(rax_vm *, uint64_t, uint64_t) = rax_vm_run;
    rax_status (*stop_fn)(rax_vm *) = rax_vm_stop;
    rax_status (*kick_fn)(rax_vm *, uint32_t) = rax_vm_vcpu_kick;
    rax_status (*exit_fn)(const rax_vm *, uint32_t, rax_exit *) = rax_vm_vcpu_last_exit;
    rax_status (*dec_batch_fn)(const rax_batch_item *, size_t, uint32_t, rax_decoded *,
                               rax_status *) = rax_decode_batch;
    rax_status (*ana_batch_fn)(const rax_batch_item *, size_t, uint32_t, rax_analysis *,
                               rax_status *) = rax_analyze_batch;
    (void)open_fn;
    (void)close_fn;
    (void)count_fn;
    (void)map_fn;
    (void)read_fn;
    (void)write_fn;
    (void)reg_r_fn;
    (void)reg_w_fn;
    (void)reg_r64_fn;
    (void)reg_w64_fn;
    (void)run_fn;
    (void)stop_fn;
    (void)kick_fn;
    (void)exit_fn;
    (void)dec_batch_fn;
    (void)ana_batch_fn;
}
