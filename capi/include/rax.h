/*
 * rax.h — Stable C API/ABI for the RAX emulation engine.
 *
 * RAX is a cross-platform CPU emulator. This header is its embeddable C
 * interface: open an engine for an architecture, map guest memory at arbitrary
 * addresses, load code and data, read/write the full register file, then run,
 * single-step, or step a bounded number of instructions with complete control
 * over stop conditions and a rich set of execution hooks.
 *
 * Link with -lrax (librax.a / librax.so / librax.dylib).
 *
 * ----------------------------------------------------------------------------
 * ABI & threading contract
 * ----------------------------------------------------------------------------
 *  - Most functions return a `rax_status` (RAX_OK == 0). rax_engine_close and
 *    rax_vm_close return nothing and do nothing while a run is active. Query
 *    functions that return a value report an error as 0 or a negative number.
 *  - Arguments are validated; NULL handles / bad arguments are reported, never
 *    dereferenced. A Rust panic can never cross this boundary (it becomes
 *    RAX_ERR_INTERNAL).
 *  - An `rax_engine` handle is NOT generally thread-safe: drive a single handle
 *    from one thread at a time. The exception is `rax_emu_stop`, which is safe
 *    to invoke asynchronously from any thread while `rax_emu_start` or
 *    `rax_emu_step` is running. Distinct handles are independent and may run
 *    concurrently. Multi-vCPU execution is exposed through `rax_vm_*` (ABI
 *    1.20), whose `rax_vm_stop` and `rax_vm_vcpu_kick` are thread-safe.
 *  - The library never takes ownership of caller buffers; data is copied in/out.
 *  - This ABI is stable: enum values are frozen and only ever appended to.
 *    Most structs carry a leading size or trailing reserved fields for
 *    extension. rax_process_image, rax_batch_item and the SMIR operand and
 *    address records have a fixed layout.
 *
 * Numeric values here are the single source of truth, mirrored exactly by the
 * Rust implementation.
 */
#ifndef RAX_H
#define RAX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(RAX_DLL)
#  ifdef RAX_BUILDING
#    define RAX_API __declspec(dllexport)
#  else
#    define RAX_API __declspec(dllimport)
#  endif
#else
#  define RAX_API
#endif

/* ===========================================================================
 * Versioning
 * ======================================================================== */
#define RAX_API_MAJOR 1u
#define RAX_API_MINOR 20u
#define RAX_API_PATCH 0u

/* ===========================================================================
 * Status codes
 * ======================================================================== */
typedef enum rax_status {
    RAX_OK              = 0,  /* success */
    RAX_ERR_NOMEM       = 1,  /* host allocation failed */
    RAX_ERR_ARG         = 2,  /* invalid argument (NULL, bad value, ...) */
    RAX_ERR_HANDLE      = 3,  /* NULL or invalid engine handle */
    RAX_ERR_ARCH        = 4,  /* unsupported architecture */
    RAX_ERR_BACKEND     = 5,  /* unavailable/incompatible backend */
    RAX_ERR_MODE        = 6,  /* invalid CPU mode flags */
    RAX_ERR_MAP         = 7,  /* mapping error / unmapped access */
    RAX_ERR_PERM        = 8,  /* permission violation */
    RAX_ERR_BOUNDS      = 9,  /* address/length out of range */
    RAX_ERR_REG         = 10, /* invalid register id for architecture */
    RAX_ERR_STATE       = 11, /* invalid in current state */
    RAX_ERR_FAULT       = 12, /* unrecoverable guest fault */
    RAX_ERR_IO          = 13, /* host I/O error */
    RAX_ERR_FORMAT      = 14, /* malformed/incompatible serialized data */
    RAX_ERR_HOOK        = 15, /* hook registration error */
    RAX_ERR_UNSUPPORTED = 16, /* Includes guest or OS excluded at build time. */
    RAX_ERR_INTERNAL    = 17  /* internal error (recovered panic) */
} rax_status;

/* ===========================================================================
 * Architectures, backends, modes
 * ======================================================================== */
typedef enum rax_arch {
    RAX_ARCH_X86     = 1, /* x86 / x86-64 (bitness via RAX_MODE_16/32/64) */
    RAX_ARCH_ARM64   = 2, /* AArch64 (ARMv8-A 64-bit) */
    RAX_ARCH_ARM     = 3, /* AArch32 / ARMv7-A (ARM or Thumb) */
    RAX_ARCH_RISCV64 = 4, /* RV64GC, V and more; see RAX_RISCV_EXT_* below */
    RAX_ARCH_HEXAGON = 5, /* Qualcomm Hexagon */
    RAX_ARCH_CORTEXM = 6  /* ARM Cortex-M4 (Thumb-only, no FPU; since API 1.5) */
} rax_arch;

/* Backend selector (only the portable software emulator is exposed via C). */
#define RAX_BACKEND_DEFAULT  0
#define RAX_BACKEND_EMULATOR 1

/* CPU mode flags (bitmask) passed to rax_engine_open / rax_engine_config.
 * Big-endian data applies to system-mode AArch32 and to Hexagon. ARM64 accepts
 * RAX_MODE_BIG_ENDIAN but stays little-endian. x86 and RISC-V ignore it.
 * Cortex-M and user-mode AArch32 reject it with RAX_ERR_MODE. */
#define RAX_MODE_16            (1u << 0) /* x86 16-bit real mode */
#define RAX_MODE_32            (1u << 1) /* x86 32-bit protected mode */
#define RAX_MODE_64            (1u << 2) /* x86 64-bit long mode (default) */
#define RAX_MODE_ARM           (1u << 3) /* AArch32 ARM state (default) */
#define RAX_MODE_THUMB         (1u << 4) /* AArch32 Thumb state */
#define RAX_MODE_BIG_ENDIAN    (1u << 5) /* big-endian (see above) */
#define RAX_MODE_LITTLE_ENDIAN (1u << 6) /* little-endian (default) */
/* User-mode (process-level) execution, since API 1.5: x86 with RAX_MODE_64
 * (64-bit) or RAX_MODE_32 (32-bit compatibility mode), ARM64, or RISCV64.
 * Since API 1.7, ARM in ARM or Thumb state is supported (little-endian only).
 * See "User-mode execution" below. Hexagon and Cortex-M have no user mode and
 * return RAX_ERR_MODE, as do x86 with RAX_MODE_16 and big-endian AArch32.
 * RISC-V and ARM64 ignore the x86 and AArch32 mode bits. */
#define RAX_MODE_USER          (1u << 7)

/* Open flags. RAX_OPEN_NO_DEFAULT_STATE applies to open only:
 * rax_engine_reset always installs the default state. */
#define RAX_OPEN_NO_DEFAULT_STATE (1u << 0) /* do not install a default state */

/* RISC-V extension flags for rax_engine_config.riscv_ext.
 * The default profile is RV64GC plus V, H, Zfh, Zcb, scalar Zb and Zk
 * extensions and other ratified extensions. These flags add extensions that the
 * default profile leaves out.
 */
#define RAX_RISCV_EXT_ZCMP      (1ull << 0) /* Zcmp compressed push/pop/move */
#define RAX_RISCV_EXT_ZCMT      (1ull << 1) /* Zcmt compressed table jumps */
#define RAX_RISCV_EXT_ZCLSD     (1ull << 2) /* Zclsd compressed load/store pairs */
#define RAX_RISCV_EXT_ZILSD     (1ull << 3) /* Zilsd load/store pairs */
#define RAX_RISCV_EXT_XHAZARD3  (1ull << 4) /* Hazard3/RP2350 custom hints/ops */
#define RAX_RISCV_EXT_XANDES    (1ull << 5) /* Andes custom instructions */
#define RAX_RISCV_EXT_XTHEAD    (1ull << 6) /* T-Head/Xuantie custom instructions */
#define RAX_RISCV_EXT_XIDA_SLTW (1ull << 7) /* IDA-compatible non-standard sltw */
#define RAX_RISCV_EXT_SUPPORTED \
    (RAX_RISCV_EXT_ZCMP | RAX_RISCV_EXT_ZCMT | RAX_RISCV_EXT_ZCLSD | \
     RAX_RISCV_EXT_ZILSD | RAX_RISCV_EXT_XHAZARD3 | RAX_RISCV_EXT_XANDES | \
     RAX_RISCV_EXT_XTHEAD | RAX_RISCV_EXT_XIDA_SLTW)

/* AArch64 PAuth model configuration (ABI 1.15). Features remain disabled
 * until configured. Selecting features does not set SCTLR key-enable bits.
 * All keys/enables reset to zero; feature/algorithm/profile selection survives
 * rax_engine_reset. Context format 8 preserves the entire configured state;
 * format 4 contexts from earlier versions still restore.
 * DEFAULT algorithm/profile select QARMA5 and FPACCOMBINE respectively. */
#define RAX_ARM64_PAUTH_PACA             (1u << 0)
#define RAX_ARM64_PAUTH_PACG             (1u << 1)
#define RAX_ARM64_PAUTH_ALGORITHM_DEFAULT 0u
#define RAX_ARM64_PAUTH_QARMA3            1u
#define RAX_ARM64_PAUTH_QARMA5            2u
#define RAX_ARM64_PAUTH_PROFILE_DEFAULT   0u
#define RAX_ARM64_PAUTH_BASE              1u
#define RAX_ARM64_PAUTH_PAUTH2            2u
#define RAX_ARM64_PAUTH_FPAC              3u
#define RAX_ARM64_PAUTH_FPACCOMBINE       4u

typedef struct rax_arm64_pauth_config {
    uint32_t size;       /* >= sizeof(rax_arm64_pauth_config) */
    uint32_t features;   /* RAX_ARM64_PAUTH_PACA | RAX_ARM64_PAUTH_PACG */
    uint32_t algorithm;  /* RAX_ARM64_PAUTH_ALGORITHM_DEFAULT/QARMA3/QARMA5 */
    uint32_t profile;    /* RAX_ARM64_PAUTH_PROFILE_DEFAULT/BASE/... */
    uint32_t reserved[4]; /* must be zero */
} rax_arm64_pauth_config;

/* Optional AArch64 FP/AdvSIMD profile (ABI 1.16). Flags are independent of
 * CPACR/CPTR access controls. FHM requires FP16. Defaults select none.
 * Selection survives reset, context restore and memory-map reconstruction.
 * Configure/query require an idle engine. Configure rejects unknown flags and
 * nonzero reserved words. Only the 32-byte prefix is read/written. */
#define RAX_ARM64_FEATURE_FP16    (1u << 0)
#define RAX_ARM64_FEATURE_FHM     (1u << 1)
#define RAX_ARM64_FEATURE_JSCVT   (1u << 2)
#define RAX_ARM64_FEATURE_FCMA    (1u << 3)
#define RAX_ARM64_FEATURE_FRINTTS (1u << 4)
#define RAX_ARM64_FEATURE_BF16    (1u << 5)
#define RAX_ARM64_FEATURE_I8MM    (1u << 6)
#define RAX_ARM64_FEATURE_DOTPROD (1u << 7)
#define RAX_ARM64_FP_FEATURES_SUPPORTED 0xffu

typedef struct rax_arm64_fp_config {
    uint32_t size;        /* >= sizeof(rax_arm64_fp_config) */
    uint32_t features;    /* RAX_ARM64_FEATURE_* */
    uint32_t reserved[6]; /* must be zero */
} rax_arm64_fp_config;

/* Optional 32-bit ARM core/ISA profile and ARM926EJ-S board selector (ABI 1.19).
 * Defaults select RAX_ARM32_PROFILE_DEFAULT (ARMv8-A AArch32) and
 * RAX_ARM32_BOARD_NONE. RAX_ARM32_FEATURE_VFP9_S attaches the VFP9-S VFPv2 D16
 * coprocessor on RAX_ARM32_PROFILE_V5TEJ and is rejected on other profiles.
 * Selecting RAX_ARM32_PROFILE_V4 on an engine opened in RAX_MODE_THUMB returns
 * RAX_ERR_MODE. Selection survives reset and memory-map reconstruction.
 * A board value requires the ARM926EJ-S core: with RAX_ARM32_PROFILE_DEFAULT it
 * selects that core with VFP9-S, and any other profile except V5TEJ is
 * rejected. The engine records the board but adds no board memory or devices;
 * supply them through mappings and exits.
 * Configure/query require an idle RAX_ARCH_ARM engine and a 32-byte prefix. */
#define RAX_ARM32_PROFILE_DEFAULT 0u
#define RAX_ARM32_PROFILE_V4      1u
#define RAX_ARM32_PROFILE_V4T     2u
#define RAX_ARM32_PROFILE_V5T     3u
#define RAX_ARM32_PROFILE_V5TE    4u
#define RAX_ARM32_PROFILE_V5TEJ   5u /* ARM926EJ-S */
#define RAX_ARM32_PROFILE_XSCALE  6u /* Intel XScale PXA255 */
#define RAX_ARM32_PROFILE_IWMMXT  7u /* Intel Wireless MMX v1 PXA270 */
#define RAX_ARM32_PROFILE_IWMMXT2 8u /* Intel/Marvell Wireless MMX v2 */
#define RAX_ARM32_PROFILE_V6      9u
#define RAX_ARM32_PROFILE_V6T2    10u
#define RAX_ARM32_PROFILE_V6K     11u
#define RAX_ARM32_PROFILE_V7A     12u
#define RAX_ARM32_PROFILE_V8A32   13u

#define RAX_ARM32_FEATURE_VFP9_S     (1u << 0)
#define RAX_ARM32_FEATURES_SUPPORTED 0x1u

#define RAX_ARM32_BOARD_NONE         0u
#define RAX_ARM32_BOARD_VERSATILEPB  1u
#define RAX_ARM32_BOARD_INTEGRATORCP 2u

typedef struct rax_arm32_config {
    uint32_t size;        /* >= sizeof(rax_arm32_config) */
    uint32_t profile;     /* RAX_ARM32_PROFILE_* */
    uint32_t features;    /* RAX_ARM32_FEATURE_* */
    uint32_t board;       /* RAX_ARM32_BOARD_* */
    uint32_t reserved[4]; /* must be zero */
} rax_arm32_config;


/* Memory protection flags (bitmask). */
#define RAX_PROT_NONE  0u
#define RAX_PROT_READ  (1u << 0)
#define RAX_PROT_WRITE (1u << 1)
#define RAX_PROT_EXEC  (1u << 2)
#define RAX_PROT_ALL   (RAX_PROT_READ | RAX_PROT_WRITE | RAX_PROT_EXEC)

/* Translation access intent for rax_mem_translate. */
#define RAX_ACCESS_READ  0
#define RAX_ACCESS_WRITE 1
#define RAX_ACCESS_EXEC  2

/* Hook type bits (informational; typed registration functions below). */
#define RAX_HOOK_CODE       (1u << 0)
#define RAX_HOOK_BLOCK      (1u << 1)
#define RAX_HOOK_INTR       (1u << 2)
#define RAX_HOOK_IO_IN      (1u << 3)
#define RAX_HOOK_IO_OUT     (1u << 4)
#define RAX_HOOK_MMIO_READ  (1u << 5)
#define RAX_HOOK_MMIO_WRITE (1u << 6)
#define RAX_HOOK_INVALID    (1u << 7)
#define RAX_HOOK_MEM_READ   (1u << 8)  /* per-access data read  */
#define RAX_HOOK_MEM_WRITE  (1u << 9)  /* per-access data write */
#define RAX_HOOK_MEM_FETCH  (1u << 10) /* per-access instruction fetch */
#define RAX_HOOK_SYSCALL    (1u << 11) /* user-mode system call (API 1.5) */

/* `kind` value passed to a memory hook callback (rax_mem_cb). */
#define RAX_MEM_READ  0
#define RAX_MEM_WRITE 1
#define RAX_MEM_FETCH 2

/* Stop reasons reported in rax_exit.reason. */
#define RAX_STOP_NONE        0
#define RAX_STOP_COUNT       1  /* instruction count limit reached */
#define RAX_STOP_UNTIL       2  /* PC reached the `until` address */
#define RAX_STOP_TIMEOUT     3  /* wall-clock timeout */
#define RAX_STOP_STOPPED     4  /* rax_emu_stop() was called */
#define RAX_STOP_HLT         5  /* guest halted */
#define RAX_STOP_IO_IN       6  /* unserviced port input */
#define RAX_STOP_IO_OUT      7  /* unserviced port output */
#define RAX_STOP_MMIO_READ   8  /* unserviced MMIO read */
#define RAX_STOP_MMIO_WRITE  9  /* unserviced MMIO write */
#define RAX_STOP_EXCEPTION   10 /* unhandled CPU exception / software interrupt */
#define RAX_STOP_INTERRUPT   11 /* (reserved) external interrupt */
#define RAX_STOP_SHUTDOWN    12 /* guest requested shutdown */
#define RAX_STOP_DEBUG       13 /* debug/breakpoint event */
#define RAX_STOP_ERROR       14 /* unrecoverable error (see rax_exit.status) */
#define RAX_STOP_SYSCALL     15 /* user-mode system call, no syscall hook (API 1.5) */

/* Sentinel "no until-address" value for rax_emu_start(). */
#define RAX_NO_ADDR ((uint64_t)0xFFFFFFFFFFFFFFFFULL)

/* ===========================================================================
 * Opaque engine handle
 * ======================================================================== */
typedef struct rax_engine rax_engine;

/* ===========================================================================
 * Structures (ABI-stable)
 * ======================================================================== */

/* Full open configuration. Set `size = sizeof(rax_engine_config)`. */
typedef struct rax_engine_config {
    uint32_t size;      /* sizeof(rax_engine_config), for forward-compat */
    int32_t  arch;      /* rax_arch */
    uint32_t mode;      /* RAX_MODE_* */
    int32_t  backend;   /* RAX_BACKEND_* (0 = default) */
    uint64_t mem_base;  /* initial region base (page-aligned) */
    uint64_t mem_size;  /* initial region size (page-aligned; 0 = default) */
    uint32_t mem_perms; /* RAX_PROT_* for the initial region */
    uint32_t flags;     /* RAX_OPEN_* */
    uint64_t riscv_ext; /* RAX_RISCV_EXT_* for RAX_ARCH_RISCV64 */
} rax_engine_config;

/* A mapped memory region (rax_mem_regions). */
typedef struct rax_mem_region {
    uint64_t base;
    uint64_t size;
    uint32_t perms;     /* RAX_PROT_* */
    uint32_t _reserved;
} rax_mem_region;

/* Description of why execution stopped (rax_emu_last_exit).
 * For RAX_STOP_SYSCALL: `address` is the system-call instruction, `size` its
 * length, `port` its RAX_SYSCALL_INSN_* class, and `intno` its immediate
 * (every SVC form: 16 bits on AArch64, 24 in ARM state, 8 in Thumb state; 0
 * for the other system-call instructions). For RAX_STOP_EXCEPTION: `address`
 * is the raising instruction and `intno` the vector. For RAX_STOP_ERROR:
 * `address` is the PC of the faulting instruction; rax_emu_last_fault reports
 * the inaccessible address. */
typedef struct rax_exit {
    int32_t  reason;    /* RAX_STOP_* */
    int32_t  status;    /* rax_status if reason == RAX_STOP_ERROR */
    uint64_t address;   /* PC at stop, or MMIO address */
    uint64_t value;     /* I/O/MMIO value; retired steps for control stops */
    uint32_t size;      /* access size in bytes (I/O / MMIO); insn length (SYSCALL) */
    uint32_t port;      /* I/O port (IO_IN / IO_OUT); RAX_SYSCALL_INSN_* (SYSCALL) */
    uint32_t intno;     /* interrupt/exception vector; syscall immediate (SYSCALL) */
    uint32_t _reserved;
} rax_exit;

/* Typed execution-fault query, added in ABI 1.4. Existing structs are unchanged. */
#define RAX_FAULT_INFO_VERSION 1u
#define RAX_FAULT_NONE 0u
#define RAX_FAULT_UNMAPPED 1u
#define RAX_FAULT_PERMISSION 2u
#define RAX_FAULT_INVALID_INSTRUCTION 3u
#define RAX_FAULT_OTHER 4u
#define RAX_FAULT_ACCESS_NONE 0u
#define RAX_FAULT_ACCESS_READ 1u
#define RAX_FAULT_ACCESS_WRITE 2u
#define RAX_FAULT_ACCESS_FETCH 3u
#define RAX_FAULT_ADDRESS_VALID 1u

typedef struct rax_fault_info {
    uint32_t struct_size; /* caller: sizeof(rax_fault_info); output: v1 size */
    uint32_t version;     /* caller: RAX_FAULT_INFO_VERSION */
    uint32_t kind;        /* RAX_FAULT_* */
    uint32_t access;      /* RAX_FAULT_ACCESS_* */
    uint64_t pc;          /* instruction start */
    uint64_t address;     /* first inaccessible byte, valid only with flag */
    uint32_t size;        /* inaccessible access width in bytes; 0 = unknown */
    uint32_t flags;       /* RAX_FAULT_ADDRESS_VALID; other bits zero */
    uint64_t retired_instructions; /* successful steps in the last run/step */
} rax_fault_info;

/* Retained across host memory/register queries; reset by the next run/step or
 * engine reset. Callable from the invalid hook. Does not clear error text.
 * Initialize struct_size and version. NULL/short output returns ARG, unknown
 * version returns UNSUPPORTED; output remains unchanged on failure. Writes
 * exactly the v1 size, preserving any caller-owned extension tail.
 * Only UNMAPPED names missing physical backing eligible for external fault-in.
 * Guest translation/decoder/internal faults must not trigger guessed mappings. */
RAX_API rax_status rax_emu_last_fault(const rax_engine *engine, rax_fault_info *out);

/* Typed exception query, added in ABI 1.5 (see "User-mode execution"). */
#define RAX_EXCEPTION_INFO_VERSION 1u
#define RAX_EXCEPTION_VALID    (1u << 0) /* the last run/step reported an exception */
#define RAX_EXCEPTION_SYNDROME (1u << 1) /* `syndrome` holds architectural detail */
#define RAX_EXCEPTION_SOFTWARE (1u << 2) /* INT n/INT3/INTO, BRK, or EBREAK */

typedef struct rax_exception_info {
    uint32_t struct_size; /* caller: sizeof(rax_exception_info); output: v1 size */
    uint32_t version;     /* caller: RAX_EXCEPTION_INFO_VERSION */
    uint32_t vector;      /* x86 IDT vector; AArch64 ESR_EL1.EC; RISC-V mcause */
    uint32_t flags;       /* RAX_EXCEPTION_* */
    uint64_t pc;          /* instruction that raised the exception */
    uint64_t return_pc;   /* architectural return address; the PC after the report */
    uint64_t syndrome;    /* x86 error code; AArch64 ESR_EL1.ISS; RISC-V mtval */
} rax_exception_info;

/* The exception the last run or step reported, callable from the interrupt
 * hook. Reset by the next run/step, reset, or context restore; retained across
 * host memory/register queries. Header validation matches rax_emu_last_fault:
 * NULL/short output returns RAX_ERR_ARG, an unknown version
 * RAX_ERR_UNSUPPORTED, and the output is unchanged on failure. A record without
 * RAX_EXCEPTION_VALID means no exception was reported. */
RAX_API rax_status rax_emu_last_exception(const rax_engine *engine, rax_exception_info *out);

/* Typed syscall query (ABI 1.6). Captured before the syscall hook can modify
 * registers. Contains the most recent call in the current/last run or step,
 * including hook-serviced calls. Cleared on run/step entry, reset, and context
 * restore; not persisted in contexts. No host system call is performed.
 * Initialize struct_size/version. NULL or short output returns RAX_ERR_ARG;
 * unknown version returns RAX_ERR_UNSUPPORTED. Errors leave output unchanged;
 * success writes only the v1 bytes (larger caller tails are preserved).
 * The usual engine single-thread and hook re-entry rules apply. */
#define RAX_SYSCALL_INFO_VERSION 1u
#define RAX_SYSCALL_VALID 1u

typedef struct rax_syscall_info {
    uint32_t struct_size;
    uint32_t version;
    uint32_t flags;       /* RAX_SYSCALL_VALID, or zero if none */
    uint32_t instruction; /* RAX_SYSCALL_INSN_* */
    uint64_t pc;          /* address of the syscall instruction */
    uint64_t resume_pc;   /* architectural PC before the hook */
    uint32_t size;        /* encoded instruction length in bytes */
    uint32_t immediate;   /* instruction immediate; zero if absent */
} rax_syscall_info;

RAX_API rax_status rax_emu_last_syscall(const rax_engine *engine, rax_syscall_info *out);

/* ===========================================================================
 * Hook callback types
 *
 * Callbacks receive the engine handle and may call back into the API freely
 * (read/write registers and memory, request a stop via rax_emu_stop).
 * ======================================================================== */
/* Code and block hook. `size` is always 0; use rax_decode for the length. A
 * block hook is called at the first instruction of a run and after the PC moves
 * backward or forward by more than 15 bytes. A shorter forward branch or a jump
 * to the same address does not start a new block. */
typedef void     (*rax_code_cb)(rax_engine *e, uint64_t address, uint32_t size, void *user);
typedef void     (*rax_intr_cb)(rax_engine *e, uint32_t intno, void *user);
typedef uint64_t (*rax_io_in_cb)(rax_engine *e, uint32_t port, uint32_t size, void *user);
typedef void     (*rax_io_out_cb)(rax_engine *e, uint32_t port, uint32_t size, uint64_t value, void *user);
typedef uint64_t (*rax_mmio_read_cb)(rax_engine *e, uint64_t addr, uint32_t size, void *user);
typedef void     (*rax_mmio_write_cb)(rax_engine *e, uint64_t addr, uint32_t size, uint64_t value, void *user);
/* Return non-zero if handled (continue), zero to stop. */
typedef int      (*rax_invalid_cb)(rax_engine *e, uint64_t address, void *user);
/* Per-access memory hook: `kind` is RAX_MEM_READ/WRITE/FETCH; `value` is the
 * data read/written (low 8 bytes, little-endian; 0 for fetch). Fires once per
 * access after the step attempt, including completed REP elements before a
 * later fault. A callback does not prove instruction retirement. */
typedef void     (*rax_mem_cb)(rax_engine *e, int kind, uint64_t addr, uint32_t size, uint64_t value, void *user);
/* User-mode system-call hook (API 1.5): `pc` is the system-call instruction,
 * `insn` its RAX_SYSCALL_INSN_* class, `imm` its immediate (every SVC form; 0
 * otherwise). The PC already holds the resume address, so returning continues
 * after the call; read the call number/arguments and write results with the
 * register API, or call rax_emu_stop. */
typedef void     (*rax_syscall_cb)(rax_engine *e, uint64_t pc, uint32_t insn, uint32_t imm, void *user);

/* ===========================================================================
 * Library globals
 * ======================================================================== */

/* Packed version (major<<16 | minor<<8 | patch); fills out-params if non-NULL. */
RAX_API uint32_t    rax_version(uint32_t *major, uint32_t *minor, uint32_t *patch);
RAX_API const char *rax_version_string(void);
/* Static description for a status code (never NULL). */
RAX_API const char *rax_strerror(int status);

/* ===========================================================================
 * Engine lifecycle
 * ======================================================================== */

/* Trusted host configuration; does not change keys, controls, or counters.
 * Configure is rejected while running. Getter writes only the 32-byte prefix,
 * preserving the supplied size and any larger caller-owned tail. */
RAX_API rax_status rax_arm64_pauth_configure(rax_engine *e, const rax_arm64_pauth_config *config);
RAX_API rax_status rax_arm64_pauth_get_config(const rax_engine *e, rax_arm64_pauth_config *config);
RAX_API rax_status rax_arm64_fp_configure(rax_engine *e, const rax_arm64_fp_config *config);
RAX_API rax_status rax_arm64_fp_get_config(const rax_engine *e, rax_arm64_fp_config *config);
RAX_API rax_status rax_arm32_configure(rax_engine *e, const rax_arm32_config *config);
RAX_API rax_status rax_arm32_get_config(const rax_engine *e, rax_arm32_config *config);

/* Open an engine for `arch` in `mode`, pre-mapping a default RAM region.
 * Writes a non-NULL handle to *out on success. */
RAX_API rax_status rax_engine_open(int arch, uint32_t mode, rax_engine **out);
/* Open from a full configuration struct. */
RAX_API rax_status rax_engine_open_config(const rax_engine_config *cfg, rax_engine **out);
/* Close an engine and release all resources. NULL is a no-op. */
RAX_API void       rax_engine_close(rax_engine *engine);
/* Reset to power-on architectural state; memory mappings/contents preserved. */
RAX_API rax_status rax_engine_reset(rax_engine *engine);

/* Queries. */
RAX_API int      rax_engine_arch(const rax_engine *engine);             /* rax_arch, or <0 */
RAX_API uint32_t rax_engine_mode(const rax_engine *engine);             /* normalized mode */
RAX_API int      rax_engine_supports_stepping(const rax_engine *engine);/* 1/0 */
/* Copies the latest detailed error message (NUL-terminated, truncated to cap).
 * Returns full length excluding NUL, or <0 on bad handle. */
RAX_API int      rax_engine_errmsg(const rax_engine *engine, char *buf, size_t cap);

/* ===========================================================================
 * Memory
 * ======================================================================== */

/* Map / unmap / change permissions. Addresses and sizes are page-aligned
 * (4096). At least one region must remain mapped at all times. */
RAX_API rax_status rax_mem_map(rax_engine *engine, uint64_t addr, uint64_t size, uint32_t perms);
RAX_API rax_status rax_mem_unmap(rax_engine *engine, uint64_t addr, uint64_t size);
RAX_API rax_status rax_mem_protect(rax_engine *engine, uint64_t addr, uint64_t size, uint32_t perms);

/* Physical (host/debugger) access: succeeds for any mapped range regardless of
 * permissions. */
RAX_API rax_status rax_mem_write(rax_engine *engine, uint64_t addr, const void *bytes, size_t len);
RAX_API rax_status rax_mem_read(rax_engine *engine, uint64_t addr, void *bytes, size_t len);

/* Virtual access, page by page. x86 and AArch32 engines translate through the
 * current guest page tables. System-mode AArch64 engines use the virtual address
 * as the physical address, even when the guest MMU is on. RV64, Hexagon and
 * Cortex-M engines have no address translation. */
RAX_API rax_status rax_mem_write_virt(rax_engine *engine, uint64_t vaddr, const void *bytes, size_t len);
RAX_API rax_status rax_mem_read_virt(rax_engine *engine, uint64_t vaddr, void *bytes, size_t len);

/* Translate a virtual address (access: RAX_ACCESS_*) to physical, into *paddr.
 * Only x86 and AArch32 engines walk the guest page tables. The others return the
 * same address, as described for the virtual accessors. User-mode engines also
 * check the region permissions (see "User-mode execution"). */
RAX_API rax_status rax_mem_translate(rax_engine *engine, uint64_t vaddr, int access, uint64_t *paddr);

/* Enumerate regions: if `out` is non-NULL, up to *count are written; *count is
 * always set to the total. */
RAX_API rax_status rax_mem_regions(const rax_engine *engine, rax_mem_region *out, size_t *count);

/* ===========================================================================
 * Registers (see register id macros at the end of this header)
 * ======================================================================== */

/* Natural byte width of a register id for `arch`, or 0 for an id outside the
 * register families. A nonzero width does not mean that the register exists:
 * reading a missing one, such as CR1, returns RAX_ERR_REG. */
RAX_API size_t     rax_reg_size(int arch, int regid);
/* Read into `value` (>= rax_reg_size bytes); writes the count to *out_size. */
RAX_API rax_status rax_reg_read(rax_engine *engine, int regid, void *value, size_t *out_size);
/* Write from `value` (>= rax_reg_size bytes). */
RAX_API rax_status rax_reg_write(rax_engine *engine, int regid, const void *value);
/* Convenience for integer registers of width <= 8. */
RAX_API rax_status rax_reg_read_u64(rax_engine *engine, int regid, uint64_t *value);
RAX_API rax_status rax_reg_write_u64(rax_engine *engine, int regid, uint64_t value);

/* ===========================================================================
 * Execution control
 * ======================================================================== */

/* Run from `begin` until a stop condition:
 *   - `count` instructions retired (0 = unlimited),
 *   - PC reaches `until` (RAX_NO_ADDR = none),
 *   - `timeout_us` microseconds elapse (0 = none),
 *   - rax_emu_stop() called from a hook or from another thread,
 *   - the guest halts / an unhandled exit or fault occurs.
 * Returns RAX_OK for any clean stop (inspect rax_emu_last_exit), or an error
 * status for an unrecoverable fault.
 *
 * Starting at `begin` also wakes a vCPU that stopped in HLT, WFI, or WFE
 * (since API 1.5); rax_emu_step from the current PC does not.
 *
 * Instruction-granular control (count/until/timeout and code/block hooks)
 * requires a stepping-capable backend (rax_engine_supports_stepping); every
 * architecture supports it since API 1.5. */
RAX_API rax_status rax_emu_start(rax_engine *engine, uint64_t begin, uint64_t until,
                                 uint64_t timeout_us, uint64_t count);
/* Step `count` instructions from the current PC (0 treated as 1); writes the
 * number executed to *executed if non-NULL. */
RAX_API rax_status rax_emu_step(rax_engine *engine, uint64_t count, uint64_t *executed);
/* Request a stop at the next safe point (from a hook or from another thread). */
RAX_API rax_status rax_emu_stop(rax_engine *engine);
/* Copy the most recent stop/exit descriptor into *out. */
RAX_API rax_status rax_emu_last_exit(const rax_engine *engine, rax_exit *out);
/* Instructions retired since creation, reset or context restore.
 * Cumulative across emulation calls and mapping changes. */
RAX_API uint64_t   rax_emu_icount(const rax_engine *engine);

/* Interrupts. Only system-mode x86 engines accept them. On the other
 * system-mode engines rax_interrupt always returns RAX_ERR_STATE,
 * rax_can_interrupt returns 0, and rax_nmi returns RAX_OK but delivers nothing.
 * User mode has no asynchronous interrupts: rax_interrupt and rax_nmi return
 * RAX_ERR_UNSUPPORTED and rax_can_interrupt returns 0. */
RAX_API rax_status rax_interrupt(rax_engine *engine, uint32_t vector); /* RAX_ERR_STATE if masked */
RAX_API rax_status rax_nmi(rax_engine *engine);
RAX_API int        rax_can_interrupt(const rax_engine *engine);       /* 1/0 */

/* ===========================================================================
 * Hooks
 * ======================================================================== */

/* For range hooks, begin > end means "all addresses". out_id (if non-NULL)
 * receives a handle for rax_hook_del. */
RAX_API rax_status rax_hook_add_code(rax_engine *engine, uint64_t begin, uint64_t end,
                                     rax_code_cb cb, void *user, uint32_t *out_id);
RAX_API rax_status rax_hook_add_block(rax_engine *engine, uint64_t begin, uint64_t end,
                                      rax_code_cb cb, void *user, uint32_t *out_id);
RAX_API rax_status rax_hook_add_intr(rax_engine *engine, rax_intr_cb cb, void *user, uint32_t *out_id);
RAX_API rax_status rax_hook_add_io_in(rax_engine *engine, rax_io_in_cb cb, void *user, uint32_t *out_id);
RAX_API rax_status rax_hook_add_io_out(rax_engine *engine, rax_io_out_cb cb, void *user, uint32_t *out_id);
RAX_API rax_status rax_hook_add_mmio_read(rax_engine *engine, rax_mmio_read_cb cb, void *user, uint32_t *out_id);
RAX_API rax_status rax_hook_add_mmio_write(rax_engine *engine, rax_mmio_write_cb cb, void *user, uint32_t *out_id);
RAX_API rax_status rax_hook_add_invalid(rax_engine *engine, rax_invalid_cb cb, void *user, uint32_t *out_id);
/* Per-access memory hook. `types` is a mask of RAX_HOOK_MEM_READ/WRITE/FETCH;
 * `[begin, end]` filters by address (begin > end ⇒ all). Supported on x86,
 * AArch64 and user-mode AArch32 engines. System-mode AArch32, Cortex-M, RV64
 * and Hexagon engines return RAX_ERR_UNSUPPORTED. */
RAX_API rax_status rax_hook_add_mem(rax_engine *engine, uint32_t types, uint64_t begin, uint64_t end,
                                    rax_mem_cb cb, void *user, uint32_t *out_id);
/* User-mode system-call hook (API 1.5). The first registered hook services
 * each call; without one the run stops with RAX_STOP_SYSCALL. Returns
 * RAX_ERR_UNSUPPORTED unless the engine was opened with RAX_MODE_USER. */
RAX_API rax_status rax_hook_add_syscall(rax_engine *engine, rax_syscall_cb cb, void *user,
                                        uint32_t *out_id);
RAX_API rax_status rax_hook_del(rax_engine *engine, uint32_t hook_id);

/* ===========================================================================
 * Context (snapshot) save / restore
 * ======================================================================== */

/* Save a complete context (CPU + extended state + all memory) to a caller
 * buffer. Two-call: pass buf == NULL to learn *out_len, then call again with a
 * sufficiently large buffer. Returns RAX_ERR_BOUNDS if buf != NULL but cap is
 * too small. */
RAX_API rax_status rax_context_save(const rax_engine *engine, void *buf, size_t cap, size_t *out_len);
/* Restore a context previously produced by rax_context_save. The engine
 * adopts the context's mode (including RAX_MODE_USER) and memory map. Formats
 * 1 and 2 (exact 80-bit x87 registers, API 1.5) and AArch64 format 4 are no
 * longer written but still restore; older libraries cannot read newer formats.
 * Format 3 is used only for AArch32 user-mode contexts and adds TLS
 * and the local exclusive monitor. Unconfigured system AArch32 uses format 5.
 * Configured ARM32 engines use format 11 to retain the profile, features,
 * board and implemented coprocessor banks across restore. Legacy records
 * with active Jazelle state are incompatible. Other current formats include
 * 6 for RISC-V, 7 for x86, 8 for AArch64, 9 for Cortex-M, and
 * 10 for Hexagon. Format 10 retains represented packet/core state, pending
 * input, deferred RAM/output, forwarding values, counters and local rights.
 * Legacy Hexagon formats 1/2 retain public-register projection semantics.
 * Hexagon PC/register edits preserve private state at a packet boundary;
 * destructive edits during a pending packet return an error before mutation.
 * Format 9 retains represented core/controller state, counters, sleep/events
 * and local reservation rights. Legacy Cortex-M formats 1/2 are projection-only.
 * Address-map reconstruction preserves core phase and invalidates local rights.
 * Malformed data returns RAX_ERR_FORMAT and leaves the engine unchanged. */
RAX_API rax_status rax_context_restore(rax_engine *engine, const void *data, size_t len);

/* ===========================================================================
 * User-mode execution (since API 1.5)
 *
 * Opening with RAX_MODE_USER runs guest code unprivileged -- x86 CPL 3 in
 * 64-bit mode (RAX_MODE_64) or 32-bit compatibility mode (RAX_MODE_32),
 * AArch64 EL0, RV64 U-mode, or AArch32 EL0 (API 1.7) -- with the embedder acting as the operating
 * system. librax traps system calls; it does not implement any OS.
 *
 *  - Mapped regions are the process address space. Every guest load, store,
 *    and instruction fetch is checked against its region's RAX_PROT_* bits
 *    (including the initial region's rax_engine_config.mem_perms). A
 *    violation or unmapped access fails the run with RAX_ERR_FAULT and a
 *    rax_fault_info of kind PERMISSION or UNMAPPED with the exact first
 *    inaccessible byte (`size` 0). The instruction does not retire, so a
 *    rax_mem_map/rax_mem_protect and a retry resume it. rax_mem_translate and
 *    the *_virt accessors apply the same checks; physical host access
 *    (rax_mem_read/rax_mem_write) ignores permissions.
 *  - A system-call instruction (x86 SYSCALL or SYSENTER, ARM/AArch64 SVC, RISC-V
 *    ECALL) completes and counts as one executed instruction, leaving the PC
 *    at its resume address. The first syscall hook services it, or the run
 *    stops with RAX_STOP_SYSCALL. x86 SYSCALL sets RCX (return RIP) and R11
 *    (RFLAGS) architecturally; the other instructions modify no register.
 *  - Other exceptions (x86 #UD, #GP, #DE, INT n, INT3, ...; AArch64 BRK and
 *    UNDEFINED; RISC-V EBREAK, illegal instruction, misaligned fetch or AMO) are
 *    not delivered through guest vector tables. The PC moves to the
 *    architectural return address -- the next instruction for x86 software
 *    interrupts and trap-class exceptions, the raising instruction otherwise
 *    -- and the first interrupt hook is called with the vector, continuing at
 *    whatever PC the hook leaves (a hook that neither moves the PC nor stops
 *    re-executes a faulting instruction). Without a hook the run stops with
 *    RAX_STOP_EXCEPTION. rax_emu_last_exception describes the exception; an
 *    undefined instruction that stops the run is also reported as
 *    RAX_FAULT_INVALID_INSTRUCTION. An exception-raising instruction,
 *    including INT n, INT3, BRK, and EBREAK, does not count as executed. The
 *    invalid-instruction hook sees only memory faults in user mode.
 *  - Open and reset install the unprivileged environment (x86: the Linux
 *    execve state with CS 0x33, or 0x23 in compatibility mode, SS/DS/ES 0x2B,
 *    EFER.SCE, and SSE/AVX/AVX-512 enabled; AArch64: EL0t; RV64: U-mode) with
 *    zeroed general registers; RAX_OPEN_NO_DEFAULT_STATE has no further
 *    effect. There are no asynchronous interrupts. x86 HLT and other
 *    privileged instructions raise #GP; AArch64 EL1 system registers and RV64
 *    CSRs above U-mode are UNDEFINED/illegal, as are the RV64 cycle, time,
 *    and instret counters. Register writes are not privilege-checked.
 *  - AArch32 uses the shared ARMv8-A AArch32 EL0 executor: ARM and Thumb,
 *    FP/SIMD enabled, little-endian data. CPSR writes retain user flags, IT
 *    state and Thumb state; mode, endian and interrupt masks stay at their
 *    user defaults. BKPT reports ESR_EL1.EC 0x38 with its comment in syndrome;
 *    UNDEFINED reports EC 0. TPIDRURW and TPIDRURO can be seeded by the host.
 *    WFI/WFE complete without halting. Observation/step boundaries preserve
 *    the local exclusive monitor; syscalls and exceptions clear it.
 * ======================================================================== */

/* System-call instruction classes (rax_syscall_cb `insn`; rax_exit.port). */
#define RAX_SYSCALL_INSN_SYSCALL  1u /* x86 SYSCALL */
#define RAX_SYSCALL_INSN_SYSENTER 2u /* x86 SYSENTER */
#define RAX_SYSCALL_INSN_SVC      3u /* SVC: AArch64 imm16, A32 imm24, T32 imm8 */
#define RAX_SYSCALL_INSN_ECALL    4u /* RISC-V ECALL */

/* ===========================================================================
 * Register ids
 *
 * Each architecture has its own id space. Family macros give complete coverage;
 * named aliases below are conveniences that evaluate to the same numbers.
 * Values are transferred little-endian, sized to the register's natural width
 * (rax_reg_size). Vector registers are raw byte arrays.
 * ======================================================================== */

/* ---- x86 / x86-64 -------------------------------------------------------- */
/* GPR index order: AX,CX,DX,BX,SP,BP,SI,DI, R8..R15, R16..R31 (0..31). */
#define RAX_X86_GPR64(i)     (0x0100 + (i)) /* RAX..R31  (8 bytes) */
#define RAX_X86_GPR32(i)     (0x0200 + (i)) /* EAX..R31D (4 bytes) */
#define RAX_X86_GPR16(i)     (0x0300 + (i)) /* AX..R31W  (2 bytes) */
#define RAX_X86_GPR8L(i)     (0x0400 + (i)) /* AL..R31B  (1 byte)  */
#define RAX_X86_GPR8H(i)     (0x0500 + (i)) /* AH,CH,DH,BH (i in 0..3) */
#define RAX_X86_SEG_SEL(i)   (0x0600 + (i)) /* ES,CS,SS,DS,FS,GS selector (2) */
#define RAX_X86_SEG_BASE(i)  (0x0700 + (i)) /* segment base (8) */
#define RAX_X86_SEG_LIMIT(i) (0x0800 + (i)) /* segment limit (4) */
#define RAX_X86_CR(i)        (0x0900 + (i)) /* CR0,CR2,CR3,CR4,CR8 (8) */
#define RAX_X86_DR(i)        (0x0A00 + (i)) /* DR0..DR3,DR6,DR7 (8) */
#define RAX_X86_XMM(i)       (0x0B00 + (i)) /* XMM0..31 (16 bytes) */
#define RAX_X86_YMM(i)       (0x0C00 + (i)) /* YMM0..31 (32 bytes) */
#define RAX_X86_ZMM(i)       (0x0D00 + (i)) /* ZMM0..31 (64 bytes) */
#define RAX_X86_K(i)         (0x0E00 + (i)) /* K0..7 mask regs (8 bytes) */
#define RAX_X86_MM(i)        (0x0F00 + (i)) /* MM0..7 MMX (8 bytes) */

#define RAX_X86_REG_RIP      0x0010
#define RAX_X86_REG_EIP      0x0011
#define RAX_X86_REG_RFLAGS   0x0012
#define RAX_X86_REG_EFLAGS   0x0013
#define RAX_X86_REG_FLAGS    0x0014

#define RAX_X86_REG_EFER         0x1000
#define RAX_X86_REG_STAR         0x1001
#define RAX_X86_REG_LSTAR        0x1002
#define RAX_X86_REG_CSTAR        0x1003
#define RAX_X86_REG_FMASK        0x1004
#define RAX_X86_REG_SYSENTER_CS  0x1006
#define RAX_X86_REG_SYSENTER_ESP 0x1007
#define RAX_X86_REG_SYSENTER_EIP 0x1008
#define RAX_X86_REG_FS_BASE      0x1009
#define RAX_X86_REG_GS_BASE      0x100A
#define RAX_X86_REG_GDT_BASE     0x1100
#define RAX_X86_REG_GDT_LIMIT    0x1101
#define RAX_X86_REG_IDT_BASE     0x1102
#define RAX_X86_REG_IDT_LIMIT    0x1103
#define RAX_X86_REG_LDTR_SEL     0x1104
#define RAX_X86_REG_LDTR_BASE    0x1105
#define RAX_X86_REG_LDTR_LIMIT   0x1106
#define RAX_X86_REG_TR_SEL       0x1107
#define RAX_X86_REG_TR_BASE      0x1108
#define RAX_X86_REG_TR_LIMIT     0x1109
/* Since API 1.5. */
#define RAX_X86_REG_TR_ATTR      0x110A /* TR access rights (4), RAX_X86_SEG_ATTR layout */
#define RAX_X86_REG_LDTR_ATTR    0x110B /* LDTR access rights (4) */
#define RAX_X86_REG_KERNEL_GS_BASE 0x100B /* IA32_KERNEL_GS_BASE (8) */
#define RAX_X86_REG_TSC_AUX      0x100C /* IA32_TSC_AUX, read by RDTSCP/RDPID (4) */
#define RAX_X86_REG_PKRU         0x100D /* protection-key rights, RDPKRU (4) */

/* x87 and SSE state (since API 1.5). ST(i) is stack-relative: physical
 * register (TOP + i) mod 8, in the exact 80-bit memory format (10 bytes:
 * 64-bit significand with explicit integer bit, then sign and 15-bit biased
 * exponent). Writing ST(i) tags that register valid, zero, or special by its
 * encoding. FPSW includes TOP (bits 13:11); writing it moves TOP. FPTAG is the
 * full two-bit-per-register tag word (11 = empty). FOP is the 11-bit last
 * opcode. MXCSR writes with reserved bits return RAX_ERR_ARG. */
#define RAX_X86_ST(i)            (0x1200 + (i)) /* ST(0)..ST(7) (10 bytes) */
#define RAX_X86_REG_FPCW         0x1210 /* x87 control word (2) */
#define RAX_X86_REG_FPSW         0x1211 /* x87 status word (2) */
#define RAX_X86_REG_FPTAG        0x1212 /* x87 tag word (2) */
#define RAX_X86_REG_FOP          0x1213 /* x87 last opcode (2) */
#define RAX_X86_REG_FIP          0x1214 /* x87 last instruction pointer (8) */
#define RAX_X86_REG_FDP          0x1215 /* x87 last data pointer (8) */
#define RAX_X86_REG_MXCSR        0x1216 /* SSE control/status (4) */

/* Segment access rights (since API 1.5), 4 bytes in the VMX guest-segment
 * layout (Intel SDM Vol. 3C, Table 26-2): type 3:0, S 4, DPL 6:5, P 7,
 * AVL 12, L 13 (CS only), D/B 14, G 15, unusable 16. Other bits are ignored
 * on write and read as zero. Writing CS can switch between 64-bit,
 * compatibility, and legacy modes. */
#define RAX_X86_SEG_ATTR(i)      (0x1300 + (i)) /* ES,CS,SS,DS,FS,GS (i in 0..5) */

/* 64-bit GPR named aliases. */
#define RAX_X86_REG_RAX RAX_X86_GPR64(0)
#define RAX_X86_REG_RCX RAX_X86_GPR64(1)
#define RAX_X86_REG_RDX RAX_X86_GPR64(2)
#define RAX_X86_REG_RBX RAX_X86_GPR64(3)
#define RAX_X86_REG_RSP RAX_X86_GPR64(4)
#define RAX_X86_REG_RBP RAX_X86_GPR64(5)
#define RAX_X86_REG_RSI RAX_X86_GPR64(6)
#define RAX_X86_REG_RDI RAX_X86_GPR64(7)
#define RAX_X86_REG_R8  RAX_X86_GPR64(8)
#define RAX_X86_REG_R9  RAX_X86_GPR64(9)
#define RAX_X86_REG_R10 RAX_X86_GPR64(10)
#define RAX_X86_REG_R11 RAX_X86_GPR64(11)
#define RAX_X86_REG_R12 RAX_X86_GPR64(12)
#define RAX_X86_REG_R13 RAX_X86_GPR64(13)
#define RAX_X86_REG_R14 RAX_X86_GPR64(14)
#define RAX_X86_REG_R15 RAX_X86_GPR64(15)
/* 32-bit GPR aliases (common ones). */
#define RAX_X86_REG_EAX RAX_X86_GPR32(0)
#define RAX_X86_REG_ECX RAX_X86_GPR32(1)
#define RAX_X86_REG_EDX RAX_X86_GPR32(2)
#define RAX_X86_REG_EBX RAX_X86_GPR32(3)
#define RAX_X86_REG_ESP RAX_X86_GPR32(4)
#define RAX_X86_REG_EBP RAX_X86_GPR32(5)
#define RAX_X86_REG_ESI RAX_X86_GPR32(6)
#define RAX_X86_REG_EDI RAX_X86_GPR32(7)
/* 16-bit and 8-bit aliases. */
#define RAX_X86_REG_AX  RAX_X86_GPR16(0)
#define RAX_X86_REG_CX  RAX_X86_GPR16(1)
#define RAX_X86_REG_DX  RAX_X86_GPR16(2)
#define RAX_X86_REG_BX  RAX_X86_GPR16(3)
#define RAX_X86_REG_AL  RAX_X86_GPR8L(0)
#define RAX_X86_REG_CL  RAX_X86_GPR8L(1)
#define RAX_X86_REG_DL  RAX_X86_GPR8L(2)
#define RAX_X86_REG_BL  RAX_X86_GPR8L(3)
#define RAX_X86_REG_AH  RAX_X86_GPR8H(0)
#define RAX_X86_REG_CH  RAX_X86_GPR8H(1)
#define RAX_X86_REG_DH  RAX_X86_GPR8H(2)
#define RAX_X86_REG_BH  RAX_X86_GPR8H(3)
/* Segment selector aliases. */
#define RAX_X86_REG_ES  RAX_X86_SEG_SEL(0)
#define RAX_X86_REG_CS  RAX_X86_SEG_SEL(1)
#define RAX_X86_REG_SS  RAX_X86_SEG_SEL(2)
#define RAX_X86_REG_DS  RAX_X86_SEG_SEL(3)
#define RAX_X86_REG_FS  RAX_X86_SEG_SEL(4)
#define RAX_X86_REG_GS  RAX_X86_SEG_SEL(5)
/* Control register aliases. */
#define RAX_X86_REG_CR0 RAX_X86_CR(0)
#define RAX_X86_REG_CR2 RAX_X86_CR(2)
#define RAX_X86_REG_CR3 RAX_X86_CR(3)
#define RAX_X86_REG_CR4 RAX_X86_CR(4)
#define RAX_X86_REG_CR8 RAX_X86_CR(8)

/* ---- common scalar ids (shared encoding; per-arch validity differs) ------ */
#define RAX_REG_SP      0x0010
#define RAX_REG_PC      0x0011
#define RAX_REG_PSTATE  0x0012 /* AArch64 PSTATE / AArch32 CPSR / Cortex-M xPSR */
#define RAX_REG_LR      0x0013
#define RAX_REG_SPSR    0x0014
#define RAX_REG_FPCR    0x0020
#define RAX_REG_FPSR    0x0021
#define RAX_REG_FPSCR   0x0022
#define RAX_REG_FCSR    0x0023
#define RAX_CM_REG_MSP       0x0030
#define RAX_CM_REG_PSP       0x0031
#define RAX_CM_REG_CONTROL   0x0032
#define RAX_CM_REG_PRIMASK   0x0033
#define RAX_CM_REG_FAULTMASK 0x0034
#define RAX_CM_REG_BASEPRI   0x0035
/* Cortex-M System Control Block registers (4 bytes, since API 1.5). The
 * System Control Space is not memory-mapped by the engine: these ids are
 * its only access. */
#define RAX_CM_REG_VTOR      0x0036 /* bits [6:0] read as zero */
#define RAX_CM_REG_CCR       0x0037 /* STKALIGN (1 at reset), UNALIGN_TRP, DIV_0_TRP, NONBASETHRDENA */
#define RAX_CM_REG_SHCSR     0x0038 /* fault enables; active bits of the system handlers */
#define RAX_CM_REG_CFSR      0x0039
#define RAX_CM_REG_HFSR      0x003A
#define RAX_CM_REG_BFAR      0x003B
#define RAX_CM_REG_AIRCR     0x003C /* PRIGROUP; reads VECTKEYSTAT (0xFA05 << 16) */
#define RAX_CM_REG_SHPR1     0x003D /* system handler priorities 4..7 */
#define RAX_CM_REG_SHPR2     0x003E /* 8..11 (SVCall) */
#define RAX_CM_REG_SHPR3     0x003F /* 12..15 (PendSV, SysTick) */

/* ---- AArch64 ------------------------------------------------------------- */
#define RAX_ARM64_X(i)  (0x0100 + (i)) /* X0..X30 (8 bytes) */
#define RAX_ARM64_V(i)  (0x0200 + (i)) /* V0..V31 (16 bytes) */
#define RAX_ARM64_REG_SP     RAX_REG_SP
#define RAX_ARM64_REG_PC     RAX_REG_PC
#define RAX_ARM64_REG_PSTATE RAX_REG_PSTATE
#define RAX_ARM64_REG_FPCR   RAX_REG_FPCR
#define RAX_ARM64_REG_FPSR   RAX_REG_FPSR
/* System registers (8 bytes, since API 1.5). SP_EL0/SP_EL1 are the banked
 * stack pointers; RAX_REG_SP is whichever PSTATE selects (EL0 and EL1t:
 * SP_EL0; EL1h: SP_EL1), and writing PSTATE keeps each bank's value. */
#define RAX_ARM64_REG_TPIDR_EL0     0x0400
#define RAX_ARM64_REG_TPIDRRO_EL0   0x0401
#define RAX_ARM64_REG_TPIDR_EL1     0x0402
#define RAX_ARM64_REG_SP_EL0        0x0403
#define RAX_ARM64_REG_SP_EL1        0x0404
#define RAX_ARM64_REG_ELR_EL1       0x0405
#define RAX_ARM64_REG_SPSR_EL1      0x0406
#define RAX_ARM64_REG_ESR_EL1       0x0407
#define RAX_ARM64_REG_FAR_EL1       0x0408
#define RAX_ARM64_REG_VBAR_EL1      0x0409
#define RAX_ARM64_REG_SCTLR_EL1     0x040A
#define RAX_ARM64_REG_TCR_EL1       0x040B
#define RAX_ARM64_REG_TTBR0_EL1     0x040C
#define RAX_ARM64_REG_TTBR1_EL1     0x040D
#define RAX_ARM64_REG_MAIR_EL1      0x040E
#define RAX_ARM64_REG_CNTP_CTL_EL0  0x040F /* ENABLE and IMASK bits only */
#define RAX_ARM64_REG_CNTP_CVAL_EL0 0x0410
#define RAX_ARM64_REG_CNTV_CTL_EL0  0x0411 /* ENABLE and IMASK bits only */
#define RAX_ARM64_REG_CNTV_CVAL_EL0 0x0412
/* Since ABI 1.15. Trusted host access; guest key accesses retain EL checks. */
#define RAX_ARM64_REG_APIAKEYLO_EL1      0x0413
#define RAX_ARM64_REG_APIAKEYHI_EL1      0x0414
#define RAX_ARM64_REG_APIBKEYLO_EL1      0x0415
#define RAX_ARM64_REG_APIBKEYHI_EL1      0x0416
#define RAX_ARM64_REG_APDAKEYLO_EL1      0x0417
#define RAX_ARM64_REG_APDAKEYHI_EL1      0x0418
#define RAX_ARM64_REG_APDBKEYLO_EL1      0x0419
#define RAX_ARM64_REG_APDBKEYHI_EL1      0x041A
#define RAX_ARM64_REG_APGAKEYLO_EL1      0x041B
#define RAX_ARM64_REG_APGAKEYHI_EL1      0x041C
#define RAX_ARM64_REG_HCR_EL2            0x041D
#define RAX_ARM64_REG_SCR_EL3            0x041E
#define RAX_ARM64_REG_SP_EL2             0x041F
#define RAX_ARM64_REG_SP_EL3             0x0420
#define RAX_ARM64_REG_SCTLR_EL2          0x0421
#define RAX_ARM64_REG_TCR_EL2            0x0422
#define RAX_ARM64_REG_TTBR0_EL2          0x0423
#define RAX_ARM64_REG_TTBR1_EL2          0x0424
#define RAX_ARM64_REG_MAIR_EL2           0x0425
#define RAX_ARM64_REG_VBAR_EL2           0x0426
#define RAX_ARM64_REG_ESR_EL2            0x0427
#define RAX_ARM64_REG_FAR_EL2            0x0428
#define RAX_ARM64_REG_ELR_EL2            0x0429
#define RAX_ARM64_REG_SPSR_EL2           0x042A
#define RAX_ARM64_REG_SCTLR_EL3          0x042B
#define RAX_ARM64_REG_TCR_EL3            0x042C
#define RAX_ARM64_REG_TTBR0_EL3          0x042D
#define RAX_ARM64_REG_MAIR_EL3           0x042E
#define RAX_ARM64_REG_VBAR_EL3           0x042F
#define RAX_ARM64_REG_ESR_EL3            0x0430
#define RAX_ARM64_REG_FAR_EL3            0x0431
#define RAX_ARM64_REG_ELR_EL3            0x0432
#define RAX_ARM64_REG_SPSR_EL3           0x0433


/* ---- AArch32 / ARMv7-A --------------------------------------------------- */
#define RAX_ARM_R(i)    (0x0100 + (i)) /* R0..R12 (4 bytes) */
#define RAX_ARM_S(i)    (0x0200 + (i)) /* S0..S31 (4 bytes) */
/* Since API 1.5: D0..D15 overlay S0..S31 (D<n> = S<2n+1>:S<2n>); Q<n> is
 * D<2n+1>:D<2n>. */
#define RAX_ARM_D(i)    (0x0300 + (i)) /* D0..D31 (8 bytes) */
#define RAX_ARM_Q(i)    (0x0400 + (i)) /* Q0..Q15 (16 bytes) */
#define RAX_ARM_REG_SP   RAX_REG_SP
#define RAX_ARM_REG_LR   RAX_REG_LR
#define RAX_ARM_REG_PC   RAX_REG_PC
#define RAX_ARM_REG_CPSR RAX_REG_PSTATE
#define RAX_ARM_REG_SPSR RAX_REG_SPSR
#define RAX_ARM_REG_FPSCR RAX_REG_FPSCR
/* Since API 1.7; 4 bytes, user-mode engines only. Host writes can seed both;
 * guest instructions may write TPIDRURW but may only read TPIDRURO. */
#define RAX_ARM_REG_TPIDRURW 0x1000
#define RAX_ARM_REG_TPIDRURO 0x1001
/* Since ABI 1.19: Jazelle DBX CP14, Intel XScale CP15 CPAR & 40-bit acc0, and
 * Wireless MMX (iwMMXt / iwMMXt2) 64-bit wR0..wR15 & 32-bit control registers.
 * JIDR and WCID are read-only architectural ID registers. */
/* ARM32 extension register access requires the corresponding core profile. */
#define RAX_ARM_REG_JIDR           0x1100 /* CP14 JIDR (4 bytes, read-only) */
#define RAX_ARM_REG_JOSCR          0x1101 /* CP14 JOSCR (4 bytes), CD bit 0, CV bit 1 */
#define RAX_ARM_REG_JMCR           0x1102 /* CP14 JMCR (4 bytes), JE bit 0 */
#define RAX_ARM_REG_XSCALE_CPAR    0x1200 /* CP15 c15,c1,0 CPAR (4 bytes) */
#define RAX_ARM_REG_XSCALE_ACC0_LO 0x1201 /* CP0 acc0[31:0] (4 bytes) */
#define RAX_ARM_REG_XSCALE_ACC0_HI 0x1202 /* CP0 sign-extended acc0[39:32] (4 bytes) */
#define RAX_ARM_WR(i)              (0x1300 + (i)) /* wR0..wR15 (8 bytes) */
#define RAX_ARM_REG_WCID           0x1400 /* wCID (4 bytes, read-only) */
#define RAX_ARM_REG_WCON           0x1401 /* wCon (4 bytes) */
#define RAX_ARM_REG_WCSSF          0x1402 /* wCSSF (4 bytes) */
#define RAX_ARM_REG_WCASF          0x1403 /* wCASF (4 bytes) */
#define RAX_ARM_WCGR(i)            (0x1404 + (i)) /* wCGR0..wCGR3 (4 bytes) */

/* ---- Cortex-M ------------------------------------------------------------ */
/* The Cortex-M engine (since API 1.5) is a Cortex-M4 without the
 * Floating-point Extension: RAX_CM_S(i) and RAX_CM_REG_FPSCR are reserved
 * and report RAX_ERR_REG. RAX_CM_REG_SP is the active stack pointer (PSP in
 * Thread mode with CONTROL.SPSEL set, otherwise MSP). */
#define RAX_CM_R(i)     (0x0100 + (i)) /* R0..R12 (4 bytes) */
#define RAX_CM_S(i)     (0x0200 + (i)) /* reserved (no FPU) */
#define RAX_CM_REG_SP    RAX_REG_SP
#define RAX_CM_REG_LR    RAX_REG_LR
#define RAX_CM_REG_PC    RAX_REG_PC
#define RAX_CM_REG_XPSR  RAX_REG_PSTATE
#define RAX_CM_REG_FPSCR RAX_REG_FPSCR /* reserved (no FPU) */

/* ---- RISC-V (RV64) ------------------------------------------------------- */
#define RAX_RISCV_X(i)  (0x0100 + (i)) /* x0..x31 (8 bytes; x0 is read-only 0) */
#define RAX_RISCV_F(i)  (0x0200 + (i)) /* f0..f31 (8 bytes) */
#define RAX_RISCV_REG_PC   RAX_REG_PC
#define RAX_RISCV_REG_FCSR RAX_REG_FCSR
/* Since API 1.5: the vector registers, CSRs by number, and the privilege
 * level. RAX_RISCV_V(i) holds VLEN = 128 bits, element bytes in memory
 * order. RAX_RISCV_CSR(n) is CSR n as the hart implements it: fflags, frm,
 * fcsr; vstart, vxsat, vxrm, vcsr, vl, vtype, and vlenb (read-only; vl and
 * vtype are writable here to set up vector state); the machine trap,
 * delegation, and counter-enable CSRs, sepc, scounteren; misa, mvendorid,
 * marchid, mimpid, mhartid (read-only); cycle, time, instret; jvt; and the
 * vendor CSRs the hart keeps. Writes follow each CSR's WARL rules. The
 * sstatus, sie, and sip views are not addressable (use mstatus, mie, mip);
 * a CSR the hart does not implement reports RAX_ERR_REG. Reads and writes of
 * stvec and sscratch also report RAX_ERR_REG until the guest has written them,
 * and those of scause and stval until the guest or a trap into S-mode has set
 * them. satp always reports RAX_ERR_REG, because these engines have no address
 * translation. A user-mode engine stays at privilege 0. */
#define RAX_RISCV_V(i)       (0x0300 + (i)) /* v0..v31 (16 bytes) */
#define RAX_RISCV_CSR(n)     (0x1000 + (n)) /* CSR n, 0..0xFFF (8 bytes) */
#define RAX_RISCV_REG_PRIV   0x0024         /* 0 (U), 1 (S), or 3 (M) (1 byte) */

/* ---- Hexagon ------------------------------------------------------------- */
/* V registers can be written but not read: rax_reg_read and
 * rax_vm_vcpu_reg_read return RAX_ERR_INTERNAL for them. To inspect one, let
 * guest code store it to memory and use rax_mem_read. */
#define RAX_HEX_R(i)    (0x0100 + (i)) /* R0..R31 (4 bytes) */
#define RAX_HEX_V(i)    (0x0200 + (i)) /* V0..V31 (128 bytes; write only) */
#define RAX_HEX_C(i)    (0x0300 + (i)) /* control regs (4 bytes); PC = C9 */
#define RAX_HEX_P(i)    (0x0400 + (i)) /* P0..P3 predicates (1 byte) */
#define RAX_HEX_Q(i)    (0x0500 + (i)) /* Q0..Q3 vector predicates (16 bytes) */
#define RAX_HEX_REG_PC  RAX_HEX_C(9)

/* ===========================================================================
 * Static instruction decode (since API 1.2)
 *
 * A pure, stateless disassembly of a single instruction — no engine, no memory
 * map, no execution, no side effects. Backed by the same comprehensive x86 and
 * ARM (and RISC-V / Hexagon) decoders the emulator uses, exposed here so tools
 * can recover instruction length and control-flow semantics statically.
 * ======================================================================== */

/* Control-flow class of a decoded instruction (rax_decoded.flow). */
#define RAX_FLOW_FALLTHROUGH    0  /* no branch; execution continues to next insn */
#define RAX_FLOW_BRANCH         1  /* unconditional direct jump; `target` valid    */
#define RAX_FLOW_COND_BRANCH    2  /* conditional branch; `target`+`fallthrough`    */
#define RAX_FLOW_INDIRECT_JUMP  3  /* computed jump; no static target               */
#define RAX_FLOW_CALL           4  /* direct call; `target` valid                   */
#define RAX_FLOW_INDIRECT_CALL  5  /* computed call; no static target               */
#define RAX_FLOW_RETURN         6  /* return from function                          */
#define RAX_FLOW_TRAP           7  /* trap / undefined / exception-raising          */
#define RAX_FLOW_SYSCALL        8  /* system call                                   */
#define RAX_FLOW_UNKNOWN        9  /* decoded, but control flow not classified      */

/* Result of rax_decode(). ABI-stable: trailing `_reserved` is for extension. */
typedef struct rax_decoded {
    uint32_t size;        /* instruction length in bytes (0 if !valid)            */
    int32_t  flow;        /* one of RAX_FLOW_*                                     */
    uint32_t is_indirect; /* 1 if the branch/call target is computed at runtime   */
    uint32_t has_target;  /* 1 if `target` holds a resolved direct target         */
    uint64_t target;      /* absolute direct branch/call target (when has_target) */
    uint64_t fallthrough; /* not-taken address for a conditional branch           */
    uint32_t valid;       /* 1 if the bytes decoded to a valid instruction        */
    uint32_t _reserved;
} rax_decoded;

/* Decode ONE instruction at virtual address `pc` from `bytes[0..len)` for the
 * given architecture and CPU mode (same `arch`/`mode` values as
 * rax_engine_open). Fills *out. Returns RAX_OK when the call is well-formed —
 * inspect out->valid to see whether the bytes actually decoded (an undecodable
 * or truncated instruction yields RAX_OK with out->valid == 0). Returns an
 * error status only for a bad argument (NULL out/bytes, unsupported arch).
 *
 * x86 decodes in the code size the mode selects: RAX_MODE_64 (the default),
 * RAX_MODE_32 (protected or compatibility mode), or RAX_MODE_16 (real mode)
 * — since API 1.5; earlier versions decoded every x86 mode as 64-bit code.
 * In 16- and 32-bit code `pc` is the offset in the code segment, and branch
 * targets wrap to the operand size (16 or 32 bits); far jumps and calls have
 * no static target. With an operand-size prefix (66), the decoder wraps the
 * targets of LOOP, LOOPcc and JCXZ/JECXZ to the code size instead, which
 * differs from the architecture. */
RAX_API rax_status rax_decode(int arch, uint32_t mode, uint64_t pc,
                              const void *bytes, size_t len, rax_decoded *out);

/* Versioned static instruction metadata. ABI 1.5+, initially x86 16/32/64.
 * No engine or execution support is implied. All strings are lower-case ASCII,
 * NUL-terminated inline storage. Invalid/truncated bytes return OK, valid=0.
 * Unsupported architecture returns ERR_ARCH. Invalid mode returns ERR_MODE;
 * an engine's RAX_MODE_USER mode (64-bit or 32-bit) is accepted.
 * Caller initializes struct_size and abi_version; too-small/version mismatch
 * returns ERR_ARG without touching output. Larger caller tails are untouched.
 * Operand metadata describes explicit operands, not complete semantic effects.
 * Memory displacement is sign-extended to 64 bits, also when address_bits is 16
 * or 32: the caller reduces the final address to address_bits.
 * For IP-relative memory, displacement is the resolved absolute address and
 * base is empty. A segment base must still be added according to guest mode.
 */
#define RAX_INSTRUCTION_INFO_VERSION 1u
#define RAX_INSTRUCTION_BASIC_COMPLETE 1u
#define RAX_INSTRUCTION_OPERANDS_COMPLETE 2u
#define RAX_INSTRUCTION_UNREPRESENTED 4u /* encoding not exported by native metadata */
#define RAX_OPERAND_REGISTER 1u
#define RAX_OPERAND_MEMORY 2u
#define RAX_OPERAND_IMMEDIATE 3u
#define RAX_OPERAND_TARGET 4u
#define RAX_OPERAND_READ 1u
#define RAX_OPERAND_WRITE 2u
#define RAX_OPERAND_CONDITIONAL 4u

typedef struct rax_instruction_operand {
    uint32_t kind, access, width_bits, address_bits;
    char reg[16], base[16], index[16], segment[8];
    uint32_t scale, _reserved;
    uint64_t displacement, value;
} rax_instruction_operand;

typedef struct rax_instruction_info_t {
    uint32_t struct_size, abi_version;
    rax_decoded decoded;
    char mnemonic[32];
    uint32_t flags, operand_count;
    int32_t stack_pointer_increment; /* 0 if not a fixed stack adjustment */
    uint32_t _reserved;
    rax_instruction_operand operands[5];
} rax_instruction_info_t;

RAX_API rax_status rax_instruction_info(int arch, uint32_t mode, uint64_t pc,
    const void *bytes, size_t len, rax_instruction_info_t *out);

/* ===========================================================================
 * Stateless instruction-effect analysis (since API 1.3)
 *
 * This is a producer-neutral, pointer-free projection of the SMIR lift for one
 * instruction. It includes rax_decode's flow result plus normalized register
 * and memory effects. The library owns no memory in the returned data: callers
 * provide the optional effect array and may use the two-call sizing form.
 *
 * Rich effects are currently defined for x86-64, AArch64, RV64, and Hexagon.
 * Other modes may still produce a valid `decoded` member but set
 * RAX_ANALYSIS_UNSUPPORTED/RAX_ANALYSIS_PARTIAL.
 * ======================================================================== */

#define RAX_ANALYSIS_ABI_VERSION 1u

/* rax_analysis.flags */
#define RAX_ANALYSIS_VALID       (1u << 0) /* decoded.valid is true              */
#define RAX_ANALYSIS_HAS_SMIR    (1u << 1) /* a SMIR lift produced the effects   */
#define RAX_ANALYSIS_COMPLETE    (1u << 2) /* effect set is semantically complete */
#define RAX_ANALYSIS_PARTIAL     (1u << 3) /* useful effects, but not exhaustive */
#define RAX_ANALYSIS_UNSUPPORTED (1u << 4) /* no rich lifter for this insn/mode  */
#define RAX_ANALYSIS_TRUNCATED   (1u << 5) /* caller effect array was too small  */

/* rax_analysis_effect.kind */
#define RAX_EFFECT_REGISTER 1u
#define RAX_EFFECT_MEMORY   2u

/* rax_analysis_effect.access */
#define RAX_EFFECT_READ             (1u << 0)
#define RAX_EFFECT_WRITE            (1u << 1)
#define RAX_EFFECT_CONDITIONAL      (1u << 2)
#define RAX_EFFECT_ATOMIC           (1u << 3)
#define RAX_EFFECT_REPEATED         (1u << 4)
#define RAX_EFFECT_ORDERED          (1u << 5)
#define RAX_EFFECT_IMPLICIT         (1u << 6)
#define RAX_EFFECT_ADDRESS_COMPLETE (1u << 7)
#define RAX_EFFECT_VALUE_COMPLETE   (1u << 8)

/* rax_analysis_effect.value_kind */
#define RAX_VALUE_UNKNOWN  0u
#define RAX_VALUE_CONSTANT 1u
#define RAX_VALUE_REGISTER 2u

/* rax_analysis_effect.address_kind */
#define RAX_ADDRESS_NONE            0u
#define RAX_ADDRESS_UNKNOWN         1u
#define RAX_ADDRESS_ABSOLUTE        2u
#define RAX_ADDRESS_REGISTER        3u
#define RAX_ADDRESS_BASE_DISP       4u
#define RAX_ADDRESS_BASE_INDEX_DISP 5u
#define RAX_ADDRESS_PC_RELATIVE     6u
#define RAX_ADDRESS_GP_RELATIVE     7u
#define RAX_ADDRESS_SEGMENT_RELATIVE 8u

/* Architecture-neutral condition-code masks used by flags_{read,written,
 * undefined}. On x86 N/V mean SF/OF; on ARM they mean N/V. P and A are
 * x86-only. D is the x86 direction flag. */
#define RAX_FLAG_C (1u << 0)
#define RAX_FLAG_Z (1u << 1)
#define RAX_FLAG_N (1u << 2)
#define RAX_FLAG_V (1u << 3)
#define RAX_FLAG_P (1u << 4)
#define RAX_FLAG_A (1u << 5)
#define RAX_FLAG_D (1u << 6)
#define RAX_FLAG_NZCV       (RAX_FLAG_C | RAX_FLAG_Z | RAX_FLAG_N | RAX_FLAG_V)
#define RAX_FLAG_ARITHMETIC (RAX_FLAG_NZCV | RAX_FLAG_P | RAX_FLAG_A)

/* One normalized register or data-memory effect. Ordinary instruction fetch
 * and sequential PC advance are represented by `decoded` rather than repeated
 * as effects. All register fields use the
 * architecture-specific stable RAX_* register-id space above; -1 means absent.
 * `width_bits == 0` means the lift did not expose a precise width. For a
 * register write or memory store, value_kind may prove a direct constant or a
 * direct register copy. Address fields are meaningful according to
 * address_kind. Reserved words are zero and must be ignored. */
typedef struct rax_analysis_effect {
    uint32_t struct_size; /* sizeof(rax_analysis_effect) */
    uint16_t abi_version; /* RAX_ANALYSIS_ABI_VERSION */
    uint16_t kind;        /* RAX_EFFECT_REGISTER/MEMORY */
    uint32_t access;      /* RAX_EFFECT_* bitmask */
    int32_t  reg;         /* affected register, or -1 */
    uint32_t width_bits;
    uint32_t value_kind;  /* RAX_VALUE_* */
    int32_t  source_reg;  /* RAX_VALUE_REGISTER source, or -1 */
    uint32_t address_kind;/* RAX_ADDRESS_* */
    int32_t  base_reg;
    int32_t  index_reg;
    int32_t  segment_reg;
    uint32_t scale;
    uint64_t value;       /* RAX_VALUE_CONSTANT */
    uint64_t address;     /* resolved absolute address when available */
    int64_t  displacement;
    uint64_t _reserved[2];
} rax_analysis_effect;

/* Fixed summary. `effect_count` is the number copied; required_effect_count is
 * the full count. struct_size and abi_version describe the library output. */
typedef struct rax_analysis {
    uint32_t struct_size; /* sizeof(rax_analysis) */
    uint32_t abi_version; /* RAX_ANALYSIS_ABI_VERSION */
    rax_decoded decoded;
    uint32_t flags;       /* RAX_ANALYSIS_* */
    uint32_t effect_count;
    uint32_t required_effect_count;
    uint32_t flags_read;      /* RAX_FLAG_* */
    uint32_t flags_written;   /* RAX_FLAG_* */
    uint32_t flags_undefined; /* RAX_FLAG_* */
    uint32_t smir_op_count;
    uint32_t _reserved0;
    uint64_t _reserved[4];
} rax_analysis;

/* Analyze ONE instruction. `out` and `out_effect_count` are required.
 *
 * Size query: pass effects == NULL and effect_cap == 0; RAX_OK is returned and
 * *out_effect_count/required_effect_count receive the required count.
 *
 * Fill: pass an array of effect_cap records. An undersized non-NULL array is
 * filled with a deterministic prefix, sets RAX_ANALYSIS_TRUNCATED, and returns
 * RAX_ERR_BOUNDS. A NULL array with nonzero capacity is RAX_ERR_ARG. */
RAX_API rax_status rax_analyze(int arch, uint32_t mode, uint64_t pc,
                               const void *bytes, size_t len,
                               rax_analysis *out,
                               rax_analysis_effect *effects, size_t effect_cap,
                               size_t *out_effect_count);

/* =========================================================================
 * Full-process embedding (since ABI 1.8)
 * =========================================================================
 * Windows PE32 x86 / PE32+ x64 and ARM64, plus Linux ELF x86-64, i386,
 * AArch64, AArch32 EABI and RV64 (since ABI 1.9), and Darwin Mach-O x86-64 and
 * AArch64 (since ABI 1.10). All run on Windows, macOS, and Linux hosts. This is
 * separate from RAX_MODE_USER's syscall frontier.
 * Each process owns a dedicated runtime thread; handles may move between
 * caller threads. Serialize all operations except set_cancelled, which may
 * overlap run. Concurrent ordinary operations return RAX_ERR_STATE. Close
 * requires every caller (including cancellation callers) to be quiescent.
 * All input buffers are copied; no callbacks or caller pointers are retained.
 * Buffer/count/output-handle storage must be valid and mutually nonoverlapping.
 *
 * The embedded profile has no host filesystem access or inherited host streams.
 * Supply dependency bytes explicitly; missing dependencies do not search the
 * host. Windows disk operations are denied. Linux and Darwin use guest-local
 * descriptors and immutable supplied files. Native-runtime Linux and Darwin
 * sessions can also create regular files and directories under a private /tmp
 * with a 16 MiB logical byte quota and 1024 live files and directories. The
 * session discards the workspace on close. stdin is finite and empty stdin
 * returns EOF.
 * stdout/stderr share one bounded captured-output pool.
 * There is no process checkpoint/fork API in this version.
 */
typedef struct rax_process rax_process;

typedef struct rax_process_image {
    const char *path;       /* UTF-8 absolute guest path; not NUL-terminated */
    size_t path_size;       /* 1..4096 bytes, excluding any terminator; no NUL */
    const uint8_t *data;
    size_t data_size;       /* 1..64 MiB */
} rax_process_image;

#define RAX_PROCESS_RESULT_VERSION 1u
#define RAX_PROCESS_READY 0u
#define RAX_PROCESS_BUDGET 1u
#define RAX_PROCESS_BLOCKED 2u
#define RAX_PROCESS_CANCELLED 3u
#define RAX_PROCESS_EXITED 4u
#define RAX_PROCESS_FAILED 5u
#define RAX_PROCESS_TIMEOUT 6u
#define RAX_PROCESS_STDOUT 1u
#define RAX_PROCESS_STDERR 2u

typedef struct rax_process_result {
    uint32_t struct_size;    /* initialize to sizeof(rax_process_result) */
    uint32_t version;        /* initialize to RAX_PROCESS_RESULT_VERSION */
    uint32_t reason;         /* RAX_PROCESS_* */
    uint32_t exit_code;      /* valid for EXITED: Windows 32 bits; Linux/Darwin low 8 bits */
    uint64_t turns_started;  /* scheduler calls started, NOT retired instructions */
    uint64_t elapsed_us;     /* monotonic elapsed execution time, microseconds */
} rax_process_result;

/* Open executable bytes, at most 64 supplied dependency images, and at most
 * 256 MiB of executable+dependency bytes total. out is required and is set to
 * NULL on failure. The main image must contain 1..64 MiB. Options are an optional
 * UTF-8 JSON object (NULL/0 means {}), at most 64 KiB, with strict field/type
 * validation and no unknown fields:
 *
 * personality: "windows" (default), "linux" (ABI 1.9), "darwin" (ABI 1.10)
 * architecture: Darwin only, "x86_64" or "aarch64"; omitted selects x86-64
 *   first when present, then AArch64, independent of the host architecture
 * arm_cpu: Linux only (ABI 1.19), "auto" (default, uses .ARM.attributes for
 *   pre-v6 ELF32) or an explicit 32-bit ARM core/ISA name (e.g. "arm926ej-s",
 *   "armv4", "armv4t", "armv5te", "xscale", "iwmmxt2")
 * guest_path: "C:\\program.exe" (default)
 * arguments: arguments after argv[0] (default [], at most 256)
 * command_line: Windows only (ABI 1.17), the entire command line including
 *   argv[0] if used by the guest. Mutually exclusive with arguments. Maximum
 *   32766 UTF-16 code units excluding the terminating NUL. Independent of the
 *   executable image and guest_path. The guest receives the string verbatim.
 * environment: string-valued object, at most 256 entries (omitted: default
 *   Windows environment)
 * current_directory: "C:\\" (default)
 * memory_bytes: 128 MiB (default), 8 MiB..1 GiB, multiple of 4096
 * slice_instructions: 4096 (default), 1..65536
 * console_capacity: 1 MiB (default), 0..16 MiB
 * seed: unsigned 64-bit integer (default 0)
 * native_runtime: boolean (ABI 1.11, default false); select read-only installed
 *   runtime libraries for the matching host OS. General guest host filesystem
 *   and host services remain disabled. Caller-supplied files override selection.
 *   Without an explicit Darwin architecture, native mode selects the host CPU.
 * threading_mode: "deterministic" (default), "auto" or "parallel" (ABI 1.20).
 *   A session runs one guest thread at a time in every mode
 * cpus: 1..64 (ABI 1.20), the number of CPUs that the guest sees. When omitted,
 *   deterministic mode selects 1, and so does "auto" for Windows guests. All
 *   other cases select the host CPU count, up to 64
 * Linux/Darwin defaults: guest_path="/program", current_directory="/", environment={};
 * argv[0] is guest_path. Their supplied paths are canonical absolute POSIX paths
 * (no empty, dot or dot-dot components, <=4095 bytes, <=255 per component).
 * Missing ELF interpreters or Darwin dyld fail during open. Darwin requires
 * dyld at /usr/lib/dyld when the executable names it. Shared caches are also
 * supplied explicitly unless native_runtime is true. Native mode selects
 * installed ELF library roots/cache, Darwin dyld/shared caches, or Windows
 * system DLLs/base API-set schema. Missing inputs, incompatible architectures,
 * unsupported native encodings and unimplemented guest services fail explicitly.
 * This option does not establish support for arbitrary applications or all NT
 * APIs. No host service fallback occurs.
 * Other strings are at most 4096 UTF-8 bytes. Strings cannot contain NUL; environment keys
 * additionally cannot be empty or contain '='. memory_bytes bounds guest backing
 * memory, not total host allocations. Image parsing/loading happens during open;
 * guest initialization code starts only when run is called.
 */
RAX_API rax_status rax_process_open_image(const uint8_t *image, size_t image_size,
    const char *options_json, size_t options_size,
    const rax_process_image *images, size_t image_count, rax_process **out);
RAX_API rax_status rax_process_close(rax_process *process);

/* Run at most 1000000 scheduler turns. One turn executes at most the configured
 * slice_instructions and may instead poll waits or service a DLL call. Zero turns
 * execute no guest work. timeout_us is 0 (no deadline) or at most 60000000.
 * Time/cancellation checks happen BETWEEN turns; neither is hard preemption.
 * Blocked returns without sleeping. Cancellation persists until explicitly
 * cleared. Terminal status/teardown are cached. Guest failure is a successful
 * API call with reason FAILED; inspection supplies the diagnostic. Linux and
 * Darwin signal termination also returns FAILED, with signal details in inspection.
 * Validate the output header before executing; write exactly the v1 record.
 */
RAX_API rax_status rax_process_run(const rax_process *process, uint64_t max_turns,
    uint64_t timeout_us, rax_process_result *out);
RAX_API rax_status rax_process_set_cancelled(const rax_process *process, int cancelled);

/* Query/fill APIs: required is mandatory. NULL/0 output queries required bytes.
 * Insufficient capacity returns BOUNDS and leaves output unchanged. JSON/text
 * sizes INCLUDE the terminating NUL; context sizes do not. A changed process
 * between query/fill may require another query. Inspection is schema_version 1:
 * status, architecture, exit_code/diagnostic, threads (PC/SP/TEB and ModR/M-order
 * x86 GPRs or ARM64 X0..X30), live modules, half-open memory mappings, guest memory
 * use, pending console counts, and actual capabilities. Addresses are hex strings.
 * Inspection including its NUL is limited to 4 MiB; larger results return BOUNDS.
 * Linux inspection replaces Windows modules/TEB/GPR/commit fields with
 * loaded_program (path, entry, load_bias, interpreter_base), resident_bytes,
 * and signal (null or number, name, code, code_name, PC, address,
 * core-default-action flag; code_name is null for a code it does not model).
 * It reports context_format="linux_prstatus": little-endian NT_PRSTATUS bytes,
 * x86-64 216, i386 68, AArch64 272, AArch32 72, RV64 256. These are integer
 * regsets, not Windows CONTEXT or an FP/vector/checkpoint image. Writes require
 * the exact size and apply transactionally, including syscall-entry metadata.
 * Darwin reports context_format="darwin_thread_state64": little-endian Mach
 * integer thread states, x86-64 flavor 4 (168 bytes), AArch64 flavor 6 (272 bytes).
 * It reports loaded_program (path, entry, mach_header, has_dyld), resident_bytes,
 * and signal (null or number, name, PC, core-default-action flag). Each thread's
 * exception_state holds the saved Mach exception registers: AArch64 far and
 * esr, or x86-64 fault_address, trap_number and error_code. Addresses are hex
 * strings. The values begin at zero and can outlive the exception that set them.
 * Context writes require the exact size and preserve thread state on validation
 * failure. Flags follow Mach thread_set_state semantics. No FP/vector or
 * checkpoint is included.
 * Thread IDs are exact guest IDs; inspection returns BOUNDS if an ID exceeds
 * this API's uint32_t range rather than truncating it.
 * Base Windows CONTEXT bytes: x86 0x2cc, x64 0x4d0, ARM64 0x390; flags select
 * groups on write. Extended XSAVE state is not part of this CONTEXT API.
 */
RAX_API rax_status rax_process_info_json(const rax_process *process,
    char *out, size_t capacity, size_t *required);
RAX_API rax_status rax_process_context_read(const rax_process *process, uint32_t tid,
    uint8_t *out, size_t capacity, size_t *required);
RAX_API rax_status rax_process_context_write(const rax_process *process, uint32_t tid,
    const uint8_t *data, size_t size);
/* The last process-API failure on this caller thread; preserved across success. */
RAX_API rax_status rax_process_last_error(char *out, size_t capacity, size_t *required);

/* Guest memory transfers are limited to 16 MiB, obey guest permissions, and
 * change no bytes on a fault. Empty transfers permit NULL buffers. Guest range
 * wrap is BOUNDS. Editing code invalidates every thread's native code cache. */
RAX_API rax_status rax_process_mem_read(const rax_process *process, uint64_t address,
    uint8_t *out, size_t size);
RAX_API rax_status rax_process_mem_write(const rax_process *process, uint64_t address,
    const uint8_t *data, size_t size);
/* Append stdin atomically within its capacity, or return BOUNDS unchanged. */
RAX_API rax_status rax_process_stdin_feed(const rax_process *process,
    const uint8_t *data, size_t size);
/* Drain at most capacity bytes (<=16 MiB) from STDOUT/STDERR. written is required.
 * NULL/0 consumes no bytes; use inspection to query pending byte counts. */
RAX_API rax_status rax_process_output_read(const rax_process *process, uint32_t stream,
    uint8_t *out, size_t capacity, size_t *written);

/* Versioned, pointer-free scalar/legacy-XMM SMIR for an x86-64 instruction.
 * Included by rax.h inside extern "C". No engine, JIT, or guest execution.
 * All structures are outputs; callers allocate the full published size.
 * Operands: NONE=0, TEMP=1 (instruction-local), ARCH=2, IMM=3 (u64 bits).
 * ARCH: GPR encoding 0..31, RIP=32, RFLAGS=33, FS.base=34, GS.base=35.
 * XMM=4 uses id 0..15 and contains the low 128 bits. Legacy writes preserve
 * the architectural backing state above bit 127. VEX/EVEX are unsupported.
 * auxiliary bit 8 selects bits 15:8 for extension sources; bit 0 selects
 * signed loads or the immediate boolean for SET_CF/SET_DF.
 * Widths are bits. Arithmetic follows SMIR modular bit-vector semantics.
 * Flag mask: CF=1, ZF=2, SF=4, OF=8, PF=16, AF=32. Undefined flags
 * retain SMIR's deterministic model; consumers must not infer ISA definedness.
 * Address = base + index*scale + displacement, with optional segment base.
 * address_bits=32 truncates before adding segment; address_bits=64 otherwise.
 * condition: EQ NE ULT ULE UGT UGE SLT SLE SGT SGE NEG POS OF NO_OF P NP ALWAYS
 * encoded 0..16. ULT means x86 CF=1.
 */
#define RAX_SMIR_ABI_VERSION 1u
#define RAX_SMIR_COMPLETE 1u
#define RAX_SMIR_UNSUPPORTED 2u
#define RAX_SMIR_TRUNCATED 4u
#define RAX_SMIR_MOV 1u
#define RAX_SMIR_ADD 2u
#define RAX_SMIR_SUB 3u
#define RAX_SMIR_ADC 4u
#define RAX_SMIR_SBB 5u
#define RAX_SMIR_AND 6u
#define RAX_SMIR_OR 7u
#define RAX_SMIR_XOR 8u
#define RAX_SMIR_AND_NOT 9u
#define RAX_SMIR_SHL 10u
#define RAX_SMIR_SHR 11u
#define RAX_SMIR_SAR 12u
#define RAX_SMIR_ROL 13u
#define RAX_SMIR_ROR 14u
#define RAX_SMIR_RCL 15u
#define RAX_SMIR_RCR 16u
#define RAX_SMIR_NEG 17u
#define RAX_SMIR_INC 18u
#define RAX_SMIR_DEC 19u
#define RAX_SMIR_NOT 20u
#define RAX_SMIR_CMP 21u
#define RAX_SMIR_TEST 22u
#define RAX_SMIR_MUL_U 23u
#define RAX_SMIR_MUL_S 24u
#define RAX_SMIR_DIV_U 25u
#define RAX_SMIR_DIV_S 26u
#define RAX_SMIR_BSWAP 27u
#define RAX_SMIR_ZERO_EXTEND 28u
#define RAX_SMIR_SIGN_EXTEND 29u
#define RAX_SMIR_TRUNCATE 30u
#define RAX_SMIR_LEA 31u
#define RAX_SMIR_LOAD 32u
#define RAX_SMIR_STORE 33u
#define RAX_SMIR_SELECT 34u
#define RAX_SMIR_CMOVE 35u
#define RAX_SMIR_SET_CC 36u
#define RAX_SMIR_READ_FLAGS 37u
#define RAX_SMIR_WRITE_FLAGS 38u
#define RAX_SMIR_SET_CF 39u
#define RAX_SMIR_SET_DF 40u
#define RAX_SMIR_CMC_CF 41u
#define RAX_SMIR_MATERIALIZE_FLAGS 42u
#define RAX_SMIR_NOP 43u
/* BT family: b is masked by width_bits-1; CF receives the old bit.
 * Memory bit-string address adjustment is represented by preceding ops.
 * Locked memory forms remain unsupported unless exported atomically. */
#define RAX_SMIR_BT 44u
#define RAX_SMIR_BTS 45u
#define RAX_SMIR_BTR 46u
#define RAX_SMIR_BTC 47u
/* Legacy 128-bit vector subset. Structure layouts and ABI version stay fixed.
 * VMOV/VLOAD/VSTORE/VXOR operate on 128 bits. VINSERT/VEXTRACT use
 * source_width_bits as lane width and auxiliary as zero-based lane index;
 * VEXTRACT returns 64 bits, sign-extended iff condition==1. VBROADCAST writes
 * a temporary: auxiliary lanes are filled, remaining low-128 bits are zero.
 * X86_MOVDQ transfers 32/64 bits; an XMM destination clears its other low-128
 * bits, a 32-bit GPR destination zero-extends. CHECK_ALIGNMENT is ordered before
 * memory effects and faults when address & (auxiliary-1) != 0.
 * Unsupported instructions and insufficient capacity publish no prefix. */
#define RAX_SMIR_OPERAND_XMM 4u
#define RAX_SMIR_VMOV 48u
#define RAX_SMIR_VLOAD 49u
#define RAX_SMIR_VSTORE 50u
#define RAX_SMIR_VINSERT 51u
#define RAX_SMIR_VEXTRACT 52u
#define RAX_SMIR_X86_MOVDQ 53u
#define RAX_SMIR_CHECK_ALIGNMENT 54u
#define RAX_SMIR_VXOR 55u
#define RAX_SMIR_VBROADCAST 56u
/* ARM scalar export (ABI 1.18). Existing record layouts/IDs are unchanged.
 * ARM operands use kind 5, a separate register bank: X0..X30=0..30,
 * SP=31, PC=32, NZCV=33, PSTATE=34, FPCR=35, FPSR=36,
 * SP_EL0..3=40..43, system-register encoding=0x10000+encoding.
 * AArch32 r0..r14 map to IDs 0..14; r13/r14 do not alias SP/X30.
 * Shifted/extended sources become explicit scalar operations/temporaries.
 * Pair width_bits is PER ELEMENT. LOAD_PAIR commits both destinations only
 * after both reads succeed; STORE_PAIR preserves first-then-second store order.
 * PC_RELATIVE annotates a MOV immediate or absolute effective address proven
 * to translate with PC under a second origin. It does not alter its value.
 * Unknown opcodes/operand kinds must be rejected by consumers. */
#define RAX_SMIR_OPERAND_ARM 5u
#define RAX_SMIR_ARM_SP 31u
#define RAX_SMIR_ARM_PC 32u
#define RAX_SMIR_ARM_NZCV 33u
#define RAX_SMIR_ARM_PSTATE 34u
#define RAX_SMIR_ARM_SYSREG(encoding) (0x10000u + (uint32_t)(encoding))
#define RAX_SMIR_ARM_PC_RELATIVE (1u << 16)
#define RAX_SMIR_CMN 57u
#define RAX_SMIR_LOAD_PAIR 58u
#define RAX_SMIR_STORE_PAIR 59u
/* Optional first operation of an A32 instruction. Evaluate condition against
 * entry NZCV once. If false, suppress ALL remaining operations (including
 * memory accesses/faults, writeback and flags) AND the header's control flow;
 * continue at header.fallthrough. If true, execute the complete body and flow.
 * GUARD_CC is export framing around the strict unconditional SMIR body; it is
 * not a selectable destination value. Exactly one guard, at index zero, is
 * permitted. All fields except size/version/opcode/condition/guest_pc are zero.
 * Consumers without instruction-guard support MUST reject this opcode. */
#define RAX_SMIR_GUARD_CC 60u

    typedef struct rax_smir_operand
    {
        uint32_t kind;
        uint32_t id;
        uint64_t value;
    } rax_smir_operand;
    typedef struct rax_smir_address
    {
        rax_smir_operand base, index, segment;
        uint64_t displacement;
        uint32_t scale, address_bits;
    } rax_smir_address;
    typedef struct rax_smir_op
    {
        uint32_t struct_size, abi_version, opcode, width_bits;
        uint32_t source_width_bits, flags_mask, condition, auxiliary;
        rax_smir_operand dst, dst2, a, b, c;
        rax_smir_address address;
        uint64_t guest_pc;
    } rax_smir_op;
    /* flow: NEXT=0, BRANCH=1, CONDITION=2, CONDITION_REG=3,
 * INDIRECT=4, INDIRECT_MEMORY=5, CALL=6, CALL_REG=7,
 * CALL_MEMORY=8, RETURN=9, TRAP=10, SYSCALL=11,
 * ARM_CALL_INTERWORK=12, ARM_CALL_INTERWORK_REG=13.
 * Flow 12 target, or flow 13 W32 predicate value: bit 0 selects Thumb (1)
 * versus ARM (0); clear bit 0 to obtain the guest PC. Link writes precede the
 * transfer in the exported operations. A32/Thumb flow 4 (BX) uses the same
 * register target-state rule. Consumers must preserve or reject state changes.
 * targets are absolute guest addresses, never host pointers.
 */
    typedef struct rax_smir_instruction
    {
        uint32_t struct_size, abi_version, flags, bytes_consumed;
        uint32_t op_count, required_op_count, temporary_count, flow;
        uint32_t condition, reserved;
        uint64_t target, fallthrough;
        rax_smir_operand predicate;
        rax_smir_address address;
    } rax_smir_instruction;
    /* len must be 1..15. NULL ops with capacity=0 is a size query.
 * Unsupported semantics return RAX_ERR_UNSUPPORTED with zero published ops.
 * Insufficient capacity returns RAX_ERR_BOUNDS with zero published ops (no
 * executable prefix). Only RAX_OK plus COMPLETE is consumable.
 * Caller buffers must be aligned, writable, disjoint and of declared sizes;
 * input must be readable and must not overlap output. No pointers are retained.
 */
    RAX_API rax_status rax_smir_lift_x64(uint64_t pc, const void *bytes, size_t len,
                                         rax_smir_instruction *out, rax_smir_op *ops,
                                         size_t capacity);

/* Static GPR clobbers at recognized privileged/system instructions. NOT SMIR.
 * kind: 1=system read, 2=system write, 3=system instruction/barrier.
 * flags always includes UNKNOWN_EFFECTS: no privilege, exception, mode, memory,
 * or system-state behavior is established. gpr masks use Xn/Rn bit n (SP is
 * not a GPR bit). system_register is the encoding or UINT32_MAX if unavailable.
 * arch/mode accepts the same A64/A32 little-endian modes as the lift API,
 * excluding Thumb. len is exactly 4; PC is 4-byte aligned and A32 PC fits 32
 * bits. out must be a full, aligned, writable 32-byte record, disjoint from
 * input. Its size/version are output metadata, not caller buffer negotiation.
 * This query must never be treated as executable semantics or a successful lift. */
#define RAX_ARM_SYSTEM_INFO_VERSION 1u
#define RAX_ARM_SYSTEM_UNKNOWN_EFFECTS 1u
typedef struct rax_arm_system_info_t {
    uint32_t struct_size, abi_version, kind, flags;
    uint32_t gpr_written, gpr_read, system_register, reserved;
} rax_arm_system_info_t;
RAX_API rax_status rax_arm_system_info(int arch, uint32_t mode, uint64_t pc,
    const void *bytes, size_t len, rax_arm_system_info_t *out);

/* Lift one little-endian AArch64, ARM-state AArch32, or Thumb instruction.
 * arch is ARM64 or ARM; mode is 0/default or LITTLE_ENDIAN, plus ARM/THUMB
 * for AArch32. With THUMB the function does not check arch: it lifts the bytes
 * as Thumb for every value, so pass ARM. Other combinations return
 * RAX_ERR_MODE or RAX_ERR_ARCH.
 * len is 4 for A64/A32 and 2..4 for Thumb; PC alignment is 4/4/2 bytes.
 * A32/Thumb PC must fit 32 bits. The query/fill, no-prefix-on-failure,
 * ownership, alignment and disjoint-buffer contract matches the x64 export.
 * A32 predicates frame the strict unconditional body with GUARD_CC. The C API
 * additionally lifts unshifted register / expanded immediate TST, TEQ, ANDS,
 * ORRS, EORS and BICS into shared scalar SMIR with selective N/Z updates and
 * explicit immediate shifter carry. Other strict lifter frontiers and
 * unexported operations return UNSUPPORTED.
 * COMPLETE describes the exported SMIR contract, not hardware execution. */
RAX_API rax_status rax_smir_lift_arm(int arch, uint32_t mode, uint64_t pc,
    const void *bytes, size_t len, rax_smir_instruction *out,
    rax_smir_op *ops, size_t capacity);

/* ===========================================================================
 * Multi-vCPU virtual machines and parallel batch oracle (ABI 1.20)
 * ======================================================================== */

/* Threading modes for rax_vm_config.threading_mode. */
#define RAX_THREADING_AUTO          0u
#define RAX_THREADING_PARALLEL      1u
#define RAX_THREADING_DETERMINISTIC 2u

/* Maximum vCPU count per rax_vm handle. */
#define RAX_VM_MAX_VCPUS            64u

/* Opaque multi-vCPU virtual machine handle. */
typedef struct rax_vm rax_vm;

/* Configuration for rax_vm_open (56 bytes, naturally aligned, zero padding). */
typedef struct rax_vm_config {
    uint32_t size;           /* sizeof(rax_vm_config), minimum 48 */
    int32_t  arch;           /* RAX_ARCH_* */
    uint32_t mode;           /* RAX_MODE_* */
    uint32_t vcpu_count;     /* 1..=RAX_VM_MAX_VCPUS */
    uint64_t mem_base;       /* page-aligned initial RAM base */
    uint64_t mem_size;       /* page-aligned RAM size (0 = default 256 MiB) */
    uint32_t mem_perms;      /* RAX_PROT_* (0 = RAX_PROT_ALL) */
    uint32_t flags;          /* RAX_OPEN_* */
    uint32_t threading_mode; /* RAX_THREADING_* */
    uint32_t _reserved;      /* must be 0 */
    uint64_t riscv_ext;      /* RAX_RISCV_EXT_* (0 unless arch == RAX_ARCH_RISCV64) */
} rax_vm_config;

/* Open a multi-vCPU VM sharing one coherent guest physical address space. */
RAX_API rax_status rax_vm_open(const rax_vm_config *cfg, rax_vm **out);

/* Close a multi-vCPU VM handle. NULL is a no-op. Refuses to free while
 * rax_vm_run is active on another thread (stop and join first). */
RAX_API void rax_vm_close(rax_vm *vm);

/* Return the number of vCPUs owned by vm, or 0 on an invalid handle. */
RAX_API uint32_t rax_vm_vcpu_count(const rax_vm *vm);

/* Map an additional page-aligned physical region [addr, addr + size). */
RAX_API rax_status rax_vm_mem_map(rax_vm *vm, uint64_t addr, uint64_t size,
                                  uint32_t perms);

/* Read/write shared guest physical RAM (coherent across all vCPUs). A write
 * ends the exclusive reservations that it overlaps, and the next rax_vm_run
 * executes code that it replaced. */
RAX_API rax_status rax_vm_mem_read(const rax_vm *vm, uint64_t addr, void *buf,
                                   size_t len);
RAX_API rax_status rax_vm_mem_write(rax_vm *vm, uint64_t addr,
                                    const void *bytes, size_t len);

/* Read/write registers on vcpu_id (0..rax_vm_vcpu_count(vm)) while stopped. */
RAX_API rax_status rax_vm_vcpu_reg_read(rax_vm *vm, uint32_t vcpu_id,
                                        int regid, void *value,
                                        size_t *out_size);
RAX_API rax_status rax_vm_vcpu_reg_write(rax_vm *vm, uint32_t vcpu_id,
                                         int regid, const void *value);
RAX_API rax_status rax_vm_vcpu_reg_read_u64(rax_vm *vm, uint32_t vcpu_id,
                                            int regid, uint64_t *value);
RAX_API rax_status rax_vm_vcpu_reg_write_u64(rax_vm *vm, uint32_t vcpu_id,
                                             int regid, uint64_t value);

/* Execute all vCPUs concurrently (in AUTO/PARALLEL mode when vcpu_count > 1)
 * or deterministically round-robin until max_insns_per_vcpu (0 = unlimited),
 * timeout_us (0 = none), rax_vm_stop, or guest halt/fault. An instruction that
 * takes the guest to an exception handler instead of completing counts, too. */
RAX_API rax_status rax_vm_run(rax_vm *vm, uint64_t max_insns_per_vcpu,
                              uint64_t timeout_us);

/* Thread-safe asynchronous stop broadcast to all vCPUs. Safe to call from any
 * thread while rax_vm_run is executing. */
RAX_API rax_status rax_vm_stop(rax_vm *vm);

/* Mark vcpu_id as kicked. Thread-safe. This does not restart a vCPU that halted
 * during the current rax_vm_run, and it delivers no interrupt. */
RAX_API rax_status rax_vm_vcpu_kick(rax_vm *vm, uint32_t vcpu_id);

/* Copy vcpu_id's most recent exit descriptor into *out. */
RAX_API rax_status rax_vm_vcpu_last_exit(const rax_vm *vm, uint32_t vcpu_id,
                                         rax_exit *out);

/* One instruction input descriptor for parallel batch decode/analysis. */
typedef struct rax_batch_item {
    const void *bytes;
    size_t      len;
    uint64_t    pc;
    int32_t     arch;
    uint32_t    mode;
} rax_batch_item;

/* Decode count independent instructions in parallel across up to threads
 * workers. 0 and 1 both run on the calling thread, so pass the worker count
 * explicitly for parallel work. out_statuses may be NULL. */
RAX_API rax_status rax_decode_batch(const rax_batch_item *items, size_t count,
                                    uint32_t threads, rax_decoded *out_decoded,
                                    rax_status *out_statuses);

/* Analyze count independent instruction summaries in parallel across up to
 * threads workers. 0 and 1 both run on the calling thread, as for
 * rax_decode_batch. out_statuses may be NULL. */
RAX_API rax_status rax_analyze_batch(const rax_batch_item *items, size_t count,
                                     uint32_t threads,
                                     rax_analysis *out_analyses,
                                     rax_status *out_statuses);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* RAX_H */
