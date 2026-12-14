/*
 * Freestanding pre-ARMv6 (ARMv4 / ARMv4T / ARMv5T / ARMv5TE / ARMv5TEJ)
 * differential-test oracle for `qemu-arm` (`sa1100`, `ti925t`, `arm946`, `arm926`).
 *
 * Compiled with `-nostdlib -static -marm -march=armv4 -mfloat-abi=soft` so zero
 * post-ARMv4 or VFP startup instructions exist anywhere in the binary.
 *
 * Uses the exact same binary wire protocol (`WIRE_MAGIC = 0x32323341`,
 * `InCase32`, `OutCase32`, `ArmState32`) as `oracle-a32.c`.
 */
#include <stdint.h>
#include <stddef.h>

typedef struct {
    uint32_t r[15];
    uint32_t pc;
    uint32_t cpsr;
    uint32_t fpscr;
    uint64_t d[32];
    uint32_t scratch[64];
} ArmState32;

typedef struct {
    uint32_t insn;
    uint32_t mode; /* 0 = ARM32, 1 = Thumb16 (1 hw), 2 = Thumb pair (2 hw) */
    ArmState32 st;
} InCase32;

typedef struct {
    ArmState32 st;
    uint32_t trapped;
    uint32_t valid;
} OutCase32;

_Static_assert(sizeof(ArmState32) == 584, "ArmState32 wire size");
_Static_assert(sizeof(InCase32) == 592, "InCase32 wire size");
_Static_assert(sizeof(OutCase32) == 592, "OutCase32 wire size");

#define WIRE_MAGIC   0x32323341u
#define CODE_ARENA   0x00100000u
#define CODE_SIZE    0x00010000u
#define TEST_SLOT    (CODE_ARENA + 0x8000u)
#define SCRATCH_ADDR 0x00200000u
#define SCRATCH_SIZE 4096u

/* Sentinel words:
 * - 0xE7FFDEFE ([0xFE, 0xDE, 0xFF, 0xE7]):
 *   * At addr % 4 == 0 in ARM32 (T=0): 0xE7FFDEFE = cond AL UDF -> SIGILL.
 *   * At addr % 4 == 0 in Thumb (T=1): low halfword 0xDEFE = Thumb UDF -> SIGILL.
 * - 0xDEFEDEFE: Thumb UDF at every 2-byte offset (both % 4 == 0 and % 4 == 2),
 *   placed at slot16[1..3] and [TEST_SLOT + 0x100 .. TEST_SLOT + 0x2100) for
 *   halfword-aligned Thumb branch targets (e.g. BLX imm with H=1).
 */
#define SENTINEL_THUMB_HW   0xDEFEu
#define SENTINEL_THUMB_WORD 0xDEFEDEFEu
#define SENTINEL_DUAL_WORD  0xE7FFDEFEu

/* Linux 32-bit ARM EABI syscall numbers */
#define NR_read           3
#define NR_write          4
#define NR_rt_sigreturn   173
#define NR_rt_sigaction   174
#define NR_sigaltstack    186
#define NR_mmap2          192
#define NR_exit_group     248
#define NR_ARM_cacheflush 0x000f0002

#define SIGILL  4
#define SIGTRAP 5
#define SIGBUS  7
#define SIGFPE  8
#define SIGSEGV 11

#define SA_SIGINFO  0x00000004u
#define SA_ONSTACK  0x08000000u
#define SA_NODEFER  0x40000000u
#define SA_RESTORER 0x04000000u

#define PROT_READ  0x1
#define PROT_WRITE 0x2
#define PROT_EXEC  0x4
#define MAP_PRIVATE   0x02
#define MAP_FIXED     0x10
#define MAP_ANONYMOUS 0x20

struct kernel_sigcontext {
    uint32_t trap_no;
    uint32_t error_code;
    uint32_t oldmask;
    uint32_t arm_r0;
    uint32_t arm_r1;
    uint32_t arm_r2;
    uint32_t arm_r3;
    uint32_t arm_r4;
    uint32_t arm_r5;
    uint32_t arm_r6;
    uint32_t arm_r7;
    uint32_t arm_r8;
    uint32_t arm_r9;
    uint32_t arm_r10;
    uint32_t arm_fp;
    uint32_t arm_ip;
    uint32_t arm_sp;
    uint32_t arm_lr;
    uint32_t arm_pc;
    uint32_t arm_cpsr;
    uint32_t fault_address;
};

struct kernel_stack_t {
    uint32_t ss_sp;
    int32_t  ss_flags;
    uint32_t ss_size;
};

struct kernel_ucontext {
    uint32_t               uc_flags;
    uint32_t               uc_link;
    struct kernel_stack_t  uc_stack;
    struct kernel_sigcontext uc_mcontext;
    uint32_t               uc_sigmask[2];
};

struct kernel_sigaction {
    void     (*k_sa_handler)(int, void *, void *);
    uint32_t sa_flags;
    void     (*sa_restorer)(void);
    uint32_t sa_mask[2];
};

static inline long sys1(long nr, long a0) {
    register long r7 __asm__("r7") = nr;
    register long r0 __asm__("r0") = a0;
    __asm__ volatile("swi #0" : "+r"(r0) : "r"(r7) : "memory", "cc");
    return r0;
}

static inline long sys2(long nr, long a0, long a1) {
    register long r7 __asm__("r7") = nr;
    register long r0 __asm__("r0") = a0;
    register long r1 __asm__("r1") = a1;
    __asm__ volatile("swi #0" : "+r"(r0) : "r"(r7), "r"(r1) : "memory", "cc");
    return r0;
}

static inline long sys3(long nr, long a0, long a1, long a2) {
    register long r7 __asm__("r7") = nr;
    register long r0 __asm__("r0") = a0;
    register long r1 __asm__("r1") = a1;
    register long r2 __asm__("r2") = a2;
    __asm__ volatile("swi #0" : "+r"(r0) : "r"(r7), "r"(r1), "r"(r2) : "memory", "cc");
    return r0;
}

static inline long sys4(long nr, long a0, long a1, long a2, long a3) {
    register long r7 __asm__("r7") = nr;
    register long r0 __asm__("r0") = a0;
    register long r1 __asm__("r1") = a1;
    register long r2 __asm__("r2") = a2;
    register long r3 __asm__("r3") = a3;
    __asm__ volatile("swi #0" : "+r"(r0) : "r"(r7), "r"(r1), "r"(r2), "r"(r3) : "memory", "cc");
    return r0;
}

static inline long sys6(long nr, long a0, long a1, long a2, long a3, long a4, long a5) {
    register long r7 __asm__("r7") = nr;
    register long r0 __asm__("r0") = a0;
    register long r1 __asm__("r1") = a1;
    register long r2 __asm__("r2") = a2;
    register long r3 __asm__("r3") = a3;
    register long r4 __asm__("r4") = a4;
    register long r5 __asm__("r5") = a5;
    __asm__ volatile("swi #0"
        : "+r"(r0)
        : "r"(r7), "r"(r1), "r"(r2), "r"(r3), "r"(r4), "r"(r5)
        : "memory", "cc");
    return r0;
}

__attribute__((noreturn)) static void die(int code) {
    sys1(NR_exit_group, code);
    for (;;) {}
}

static void mem_copy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0; i < n; i++) d[i] = s[i];
}

static void mem_zero(void *dst, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    for (size_t i = 0; i < n; i++) d[i] = 0;
}

/* GCC may emit calls to memcpy/memset for struct assignment. */
void *memcpy(void *dst, const void *src, size_t n) {
    mem_copy(dst, src, n);
    return dst;
}
void *memset(void *dst, int c, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    for (size_t i = 0; i < n; i++) d[i] = (uint8_t)c;
    return dst;
}

extern void sig_restorer(void);
__asm__(
    ".arm\n"
    ".balign 4\n"
    ".global sig_restorer\n"
    "sig_restorer:\n"
    "    mov r7, #173\n"
    "    swi #0\n"
);

static volatile int             g_phase;
static InCase32                 g_in;
static OutCase32                g_out;
static struct kernel_sigcontext g_saved_mc;
static uint8_t                  g_altstack[32768] __attribute__((aligned(16)));

static void handler(int sig, void *si, void *uc_) {
    (void)si;
    struct kernel_ucontext *uc = (struct kernel_ucontext *)uc_;
    struct kernel_sigcontext *mc = &uc->uc_mcontext;

    if (g_phase == 0) {
        mem_copy(&g_saved_mc, mc, sizeof(*mc));
        g_saved_mc.arm_pc += 4; /* step past launch sentinel */

        mc->arm_r0  = g_in.st.r[0];
        mc->arm_r1  = g_in.st.r[1];
        mc->arm_r2  = g_in.st.r[2];
        mc->arm_r3  = g_in.st.r[3];
        mc->arm_r4  = g_in.st.r[4];
        mc->arm_r5  = g_in.st.r[5];
        mc->arm_r6  = g_in.st.r[6];
        mc->arm_r7  = g_in.st.r[7];
        mc->arm_r8  = g_in.st.r[8];
        mc->arm_r9  = g_in.st.r[9];
        mc->arm_r10 = g_in.st.r[10];
        mc->arm_fp  = g_in.st.r[11];
        mc->arm_ip  = g_in.st.r[12];
        mc->arm_sp  = g_in.st.r[13];
        mc->arm_lr  = g_in.st.r[14];
        mc->arm_pc  = TEST_SLOT;

        uint32_t thumb = (g_in.mode != 0) ? (1u << 5) : 0u;
        mc->arm_cpsr = (mc->arm_cpsr & ~0xF80F0020u)
                     | (g_in.st.cpsr & 0xF8000000u)
                     | thumb;
        g_phase = 1;
        return;
    }

    uint32_t pc = mc->arm_pc;
    int hit_sentinel = (sig == SIGILL)
        && (pc >= CODE_ARENA && pc < CODE_ARENA + CODE_SIZE)
        && (pc != TEST_SLOT)
        && !(g_in.mode == 2 && pc == TEST_SLOT + 2);

    g_out.trapped   = hit_sentinel ? 0u : (uint32_t)sig;
    g_out.valid     = 0u;
    g_out.st.r[0]   = mc->arm_r0;
    g_out.st.r[1]   = mc->arm_r1;
    g_out.st.r[2]   = mc->arm_r2;
    g_out.st.r[3]   = mc->arm_r3;
    g_out.st.r[4]   = mc->arm_r4;
    g_out.st.r[5]   = mc->arm_r5;
    g_out.st.r[6]   = mc->arm_r6;
    g_out.st.r[7]   = mc->arm_r7;
    g_out.st.r[8]   = mc->arm_r8;
    g_out.st.r[9]   = mc->arm_r9;
    g_out.st.r[10]  = mc->arm_r10;
    g_out.st.r[11]  = mc->arm_fp;
    g_out.st.r[12]  = mc->arm_ip;
    g_out.st.r[13]  = mc->arm_sp;
    g_out.st.r[14]  = mc->arm_lr;
    g_out.st.pc     = pc - TEST_SLOT;
    g_out.st.cpsr   = mc->arm_cpsr;

    mem_copy(mc, &g_saved_mc, sizeof(*mc));
    g_phase = 0;
}

static void read_exact(void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    while (n > 0) {
        long r = sys3(NR_read, 0, (long)p, (long)n);
        if (r <= 0) die(2);
        p += r;
        n -= (size_t)r;
    }
}

static void write_exact(const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    while (n > 0) {
        long r = sys3(NR_write, 1, (long)p, (long)n);
        if (r <= 0) die(3);
        p += r;
        n -= (size_t)r;
    }
}

static void run_one(void) {
    uint16_t *slot16 = (uint16_t *)(uintptr_t)TEST_SLOT;
    uint32_t *slot32 = (uint32_t *)(uintptr_t)TEST_SLOT;

    slot32[0] = SENTINEL_DUAL_WORD;
    slot32[1] = SENTINEL_THUMB_WORD;

    if (g_in.mode == 0) {
        slot32[0] = g_in.insn;
        slot32[1] = SENTINEL_DUAL_WORD;
    } else if (g_in.mode == 1) {
        slot16[0] = (uint16_t)g_in.insn;
        slot16[1] = SENTINEL_THUMB_HW;
        slot16[2] = SENTINEL_THUMB_HW;
    } else {
        slot16[0] = (uint16_t)(g_in.insn >> 16);
        slot16[1] = (uint16_t)g_in.insn;
        slot16[2] = SENTINEL_THUMB_HW;
        slot16[3] = SENTINEL_THUMB_HW;
    }

    sys3(NR_ARM_cacheflush, (long)TEST_SLOT, (long)(TEST_SLOT + 16), 0);
    mem_copy((void *)(uintptr_t)SCRATCH_ADDR, g_in.st.scratch, sizeof(g_in.st.scratch));
    mem_zero(&g_out, sizeof(g_out));

    g_phase = 0;
    __asm__ volatile(".word 0xE7FFDEFE" ::: "memory");

    mem_copy(g_out.st.scratch, (const void *)(uintptr_t)SCRATCH_ADDR, sizeof(g_out.st.scratch));
    slot32[0] = SENTINEL_DUAL_WORD;
    slot32[1] = SENTINEL_DUAL_WORD;
}

void oracle_main(void) {
    long code_map = sys6(
        NR_mmap2,
        (long)CODE_ARENA,
        (long)CODE_SIZE,
        PROT_READ | PROT_WRITE | PROT_EXEC,
        MAP_PRIVATE | MAP_FIXED | MAP_ANONYMOUS,
        -1,
        0
    );
    if ((uint32_t)code_map != CODE_ARENA) die(10);

    uint32_t *words = (uint32_t *)(uintptr_t)CODE_ARENA;
    for (size_t i = 0; i < CODE_SIZE / 4; i++) {
        uint32_t addr = CODE_ARENA + (uint32_t)(i * 4);
        /*
         * Reserve [TEST_SLOT + 0x180 .. TEST_SLOT + 0x190) for halfword-aligned
         * (% 4 == 2) Thumb-only branch landing pads (0xDEFEDEFE = Thumb UDF at
         * both halfwords). Everywhere else uses 0xE7FFDEFE, which is AL UDF in
         * ARM32 AND 0xDEFE Thumb UDF at every % 4 == 0 address.
         */
        if (addr >= TEST_SLOT + 0x180u && addr < TEST_SLOT + 0x190u) {
            words[i] = SENTINEL_THUMB_WORD;
        } else {
            words[i] = SENTINEL_DUAL_WORD;
        }
    }
    sys3(NR_ARM_cacheflush, (long)CODE_ARENA, (long)(CODE_ARENA + CODE_SIZE), 0);

    long scratch_map = sys6(
        NR_mmap2,
        (long)SCRATCH_ADDR,
        (long)SCRATCH_SIZE,
        PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_FIXED | MAP_ANONYMOUS,
        -1,
        0
    );
    if ((uint32_t)scratch_map != SCRATCH_ADDR) die(11);

    struct kernel_stack_t ss;
    ss.ss_sp    = (uint32_t)(uintptr_t)g_altstack;
    ss.ss_flags = 0;
    ss.ss_size  = sizeof(g_altstack);
    if (sys2(NR_sigaltstack, (long)&ss, 0) != 0) die(14);

    struct kernel_sigaction sa;
    mem_zero(&sa, sizeof(sa));
    sa.k_sa_handler = handler;
    sa.sa_flags     = SA_SIGINFO | SA_ONSTACK | SA_NODEFER | SA_RESTORER;
    sa.sa_restorer  = sig_restorer;

    static const int sigs[] = { SIGILL, SIGTRAP, SIGSEGV, SIGBUS, SIGFPE };
    for (size_t i = 0; i < sizeof(sigs) / sizeof(sigs[0]); i++) {
        if (sys4(NR_rt_sigaction, sigs[i], (long)&sa, 0, 8) != 0) die(12);
    }

    uint32_t hdr[2];
    read_exact(hdr, sizeof(hdr));
    if (hdr[0] != WIRE_MAGIC) die(13);
    write_exact(hdr, sizeof(hdr));

    uint32_t count = hdr[1];
    for (uint32_t i = 0; i < count; i++) {
        read_exact(&g_in, sizeof(g_in));
        run_one();
        write_exact(&g_out, sizeof(g_out));
    }
    die(0);
}

__asm__(
    ".arm\n"
    ".balign 4\n"
    ".global _start\n"
    "_start:\n"
    "    mov fp, #0\n"
    "    mov lr, #0\n"
    "    bl oracle_main\n"
    "1:  b 1b\n"
);
