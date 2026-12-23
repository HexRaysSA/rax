// rax.hpp — Idiomatic C++ wrapper for the RAX emulation engine.
//
// Header-only, C++17. Wraps the stable C ABI in `rax.h` with RAII, type-safe
// register access, std::function-based hooks (lambdas welcome), and exceptions
// for error handling. Include this instead of (or alongside) rax.h.
//
//   #include <rax.hpp>
//   rax::Engine e(rax::Arch::X86, RAX_MODE_64);
//   e.memWrite(0x1000, code, sizeof(code));
//   e.setReg(RAX_X86_REG_RIP, uint64_t(0x1000));
//   e.start(0x1000);
//   uint64_t result = e.regU64(RAX_X86_REG_RAX);
//
// Exceptions: most operations throw rax::Error (carrying a Status and a
// message). startStatus() and interrupt() return a Status and never throw, so
// check their results. Engine::lastExit() and Vm::stop() ignore errors.

#ifndef RAX_HPP
#define RAX_HPP

#include "rax.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace rax {

// --- Enums ----------------------------------------------------------------

enum class Arch : int {
    X86     = RAX_ARCH_X86,
    Arm64   = RAX_ARCH_ARM64,
    Arm     = RAX_ARCH_ARM,
    Riscv64 = RAX_ARCH_RISCV64,
    Hexagon = RAX_ARCH_HEXAGON,
    CortexM = RAX_ARCH_CORTEXM,
};

enum class Status : int {
    Ok          = RAX_OK,
    NoMem       = RAX_ERR_NOMEM,
    Arg         = RAX_ERR_ARG,
    Handle      = RAX_ERR_HANDLE,
    ArchErr     = RAX_ERR_ARCH,
    Backend     = RAX_ERR_BACKEND,
    Mode        = RAX_ERR_MODE,
    Map         = RAX_ERR_MAP,
    Perm        = RAX_ERR_PERM,
    Bounds      = RAX_ERR_BOUNDS,
    Reg         = RAX_ERR_REG,
    State       = RAX_ERR_STATE,
    Fault       = RAX_ERR_FAULT,
    Io          = RAX_ERR_IO,
    Format      = RAX_ERR_FORMAT,
    Hook        = RAX_ERR_HOOK,
    Unsupported = RAX_ERR_UNSUPPORTED,
    Internal    = RAX_ERR_INTERNAL,
};

using Exit = rax_exit;
using FaultInfo = rax_fault_info;
using ExceptionInfo = rax_exception_info;
using SyscallInfo = rax_syscall_info;
using MemRegion = rax_mem_region;
using Decoded = rax_decoded;

inline const char* strerror(Status s) { return rax_strerror(static_cast<int>(s)); }

// Complete caller-owned ARM SMIR with two-call sizing and atomic rejection.
struct SmirInstruction {
    rax_smir_instruction instruction{};
    std::vector<rax_smir_op> operations;
};

inline SmirInstruction liftArm(Arch arch, uint32_t mode, uint64_t pc,
                               const void* bytes, size_t length);

// --- Error ----------------------------------------------------------------

class Error : public std::runtime_error {
public:
    explicit Error(Status s, std::string ctx = {})
        : std::runtime_error(build(s, ctx)), status_(s) {}
    Status status() const noexcept { return status_; }

private:
    Status status_;
    static std::string build(Status s, const std::string& ctx) {
        std::string m = rax_strerror(static_cast<int>(s));
        if (!ctx.empty()) m = ctx + ": " + m;
        return m;
    }
};

inline void check(rax_status s, const char* ctx = nullptr) {
    if (s != RAX_OK) throw Error(static_cast<Status>(s), ctx ? ctx : "");
}

inline SmirInstruction liftArm(Arch arch, uint32_t mode, uint64_t pc,
                               const void* bytes, size_t length) {
    SmirInstruction result;
    check(rax_smir_lift_arm(static_cast<int>(arch), mode, pc, bytes, length,
                          &result.instruction, nullptr, 0), "liftArm query");
    result.operations.resize(result.instruction.required_op_count);
    rax_smir_op sentinel{};
    auto* output = result.operations.empty() ? &sentinel : result.operations.data();
    check(rax_smir_lift_arm(static_cast<int>(arch), mode, pc, bytes, length,
                          &result.instruction, output, result.operations.size()), "liftArm fill");
    if (result.instruction.flags != RAX_SMIR_COMPLETE)
        throw Error(Status::Unsupported, "liftArm incomplete result");
    return result;
}

// --- Stateless decode and analysis -----------------------------------------

/// Decodes one instruction (rax_decode). An undecodable instruction returns a
/// record with `valid == 0`; only malformed arguments throw.
inline Decoded decode(Arch arch, uint32_t mode, uint64_t pc, const void* bytes, size_t len) {
    Decoded d{};
    check(rax_decode(static_cast<int>(arch), mode, pc, bytes, len, &d), "decode");
    return d;
}
inline Decoded decode(Arch arch, uint32_t mode, uint64_t pc, const std::vector<uint8_t>& bytes) {
    return decode(arch, mode, pc, bytes.data(), bytes.size());
}

/// The rax_analyze summary and its complete effect list.
struct Analysis {
    rax_analysis summary{};
    std::vector<rax_analysis_effect> effects;
};

/// Analyzes one instruction (rax_analyze), negotiating the effect count.
inline Analysis analyze(Arch arch, uint32_t mode, uint64_t pc, const void* bytes, size_t len) {
    Analysis a;
    size_t count = 0;
    check(rax_analyze(static_cast<int>(arch), mode, pc, bytes, len, &a.summary, nullptr, 0, &count),
          "analyze");
    if (count) {
        a.effects.resize(count);
        check(rax_analyze(static_cast<int>(arch), mode, pc, bytes, len, &a.summary,
                          a.effects.data(), a.effects.size(), &count),
              "analyze");
        a.effects.resize(count);
    }
    return a;
}
inline Analysis analyze(Arch arch, uint32_t mode, uint64_t pc, const std::vector<uint8_t>& bytes) {
    return analyze(arch, mode, pc, bytes.data(), bytes.size());
}

/// Stateless metadata uses the same guest mode as the native RAX decoder.
using InstructionInfo = rax_instruction_info_t;
inline InstructionInfo instructionInfo(Arch arch, uint32_t mode, uint64_t pc,
                                       const void* bytes, size_t len) {
    InstructionInfo info{};
    info.struct_size = sizeof(info);
    info.abi_version = RAX_INSTRUCTION_INFO_VERSION;
    check(rax_instruction_info(static_cast<int>(arch), mode, pc, bytes, len, &info),
          "rax_instruction_info");
    return info;
}

// --- Hook thunks ----------------------------------------------------------
//
// std::function hooks are owned by the Engine. Each is heap-allocated so its
// address is stable; it is passed as the C `user` pointer. The owning Engine
// pointer is fixed up on move.

class Engine; // fwd

namespace detail {

// The C ABI transfers raw register buffers little-endian. Arithmetic/enum
// template arguments represent native scalar values; other trivially copyable
// arguments (for example vector byte arrays) retain their byte representation.
template <class T> void convertScalarByteOrder(unsigned char* bytes) {
    if constexpr (std::is_arithmetic_v<T> || std::is_enum_v<T>) {
        const uint16_t one = 1;
        if (*reinterpret_cast<const unsigned char*>(&one) == 0)
            std::reverse(bytes, bytes + sizeof(T));
    }
}

struct Hook {
    Engine* owner = nullptr;
    uint32_t id = 0;
    std::function<void(Engine&, uint64_t, uint32_t)> code;       // code/block
    std::function<void(Engine&, uint32_t)> intr;
    std::function<uint64_t(Engine&, uint32_t, uint32_t)> ioIn;
    std::function<void(Engine&, uint32_t, uint32_t, uint64_t)> ioOut;
    std::function<uint64_t(Engine&, uint64_t, uint32_t)> mmioRead;
    std::function<void(Engine&, uint64_t, uint32_t, uint64_t)> mmioWrite;
    std::function<bool(Engine&, uint64_t)> invalid;
    std::function<void(Engine&, int, uint64_t, uint32_t, uint64_t)> mem;
    std::function<void(Engine&, uint64_t, uint32_t, uint32_t)> syscall;
};

} // namespace detail

// --- Engine ---------------------------------------------------------------

class Engine {
public:
    using CodeFn = std::function<void(Engine&, uint64_t /*addr*/, uint32_t /*size*/)>;
    using IntrFn = std::function<void(Engine&, uint32_t /*intno*/)>;
    using IoInFn = std::function<uint64_t(Engine&, uint32_t /*port*/, uint32_t /*size*/)>;
    using IoOutFn = std::function<void(Engine&, uint32_t /*port*/, uint32_t /*size*/, uint64_t /*value*/)>;
    using MmioReadFn = std::function<uint64_t(Engine&, uint64_t /*addr*/, uint32_t /*size*/)>;
    using MmioWriteFn = std::function<void(Engine&, uint64_t /*addr*/, uint32_t /*size*/, uint64_t /*value*/)>;
    using InvalidFn = std::function<bool(Engine&, uint64_t /*addr*/)>;
    using MemFn = std::function<void(Engine&, int /*kind*/, uint64_t /*addr*/, uint32_t /*size*/, uint64_t /*value*/)>;
    using SyscallFn = std::function<void(Engine&, uint64_t /*pc*/, uint32_t /*insn*/, uint32_t /*imm*/)>;

    // -- lifecycle --
    Engine(Arch arch, uint32_t mode) {
        rax_engine* h = nullptr;
        check(rax_engine_open(static_cast<int>(arch), mode, &h), "rax_engine_open");
        h_ = h;
    }
    explicit Engine(const rax_engine_config& cfg) {
        rax_engine* h = nullptr;
        check(rax_engine_open_config(&cfg, &h), "rax_engine_open_config");
        h_ = h;
    }
    ~Engine() {
        if (h_) rax_engine_close(h_);
    }
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    Engine(Engine&& o) noexcept { moveFrom(std::move(o)); }
    Engine& operator=(Engine&& o) noexcept {
        if (this != &o) {
            if (h_) rax_engine_close(h_);
            hooks_.clear();
            moveFrom(std::move(o));
        }
        return *this;
    }

    rax_engine* raw() const noexcept { return h_; }

    void reset() { check(rax_engine_reset(h_), "reset"); }
    void configurePauth(const rax_arm64_pauth_config& config) {
        check(rax_arm64_pauth_configure(h_, &config), "arm64_pauth_configure");
    }
    rax_arm64_pauth_config pauthConfig() const {
        rax_arm64_pauth_config config{};
        config.size = sizeof(config);
        check(rax_arm64_pauth_get_config(h_, &config), "arm64_pauth_get_config");
        return config;
    }
    void configureFp(const rax_arm64_fp_config& config) {
        check(rax_arm64_fp_configure(h_, &config), "arm64_fp_configure");
    }
    rax_arm64_fp_config fpConfig() const {
        rax_arm64_fp_config config{};
        config.size = sizeof(config);
        check(rax_arm64_fp_get_config(h_, &config), "arm64_fp_get_config");
        return config;
    }
    void configureArm32(const rax_arm32_config& config) {
        check(rax_arm32_configure(h_, &config), "arm32_configure");
    }
    rax_arm32_config arm32Config() const {
        rax_arm32_config config{};
        config.size = sizeof(config);
        check(rax_arm32_get_config(h_, &config), "arm32_get_config");
        return config;
    }
    Arch arch() const noexcept { return static_cast<Arch>(rax_engine_arch(h_)); }
    uint32_t mode() const noexcept { return rax_engine_mode(h_); }
    bool supportsStepping() const noexcept { return rax_engine_supports_stepping(h_) != 0; }

    std::string errmsg() const {
        int n = rax_engine_errmsg(h_, nullptr, 0);
        if (n <= 0) return {};
        std::string s(static_cast<size_t>(n), '\0');
        rax_engine_errmsg(h_, &s[0], s.size() + 1);
        return s;
    }

    // -- memory --
    void memMap(uint64_t addr, uint64_t size, uint32_t perms) {
        check(rax_mem_map(h_, addr, size, perms), "mem_map");
    }
    void memUnmap(uint64_t addr, uint64_t size) {
        check(rax_mem_unmap(h_, addr, size), "mem_unmap");
    }
    void memProtect(uint64_t addr, uint64_t size, uint32_t perms) {
        check(rax_mem_protect(h_, addr, size, perms), "mem_protect");
    }
    void memWrite(uint64_t addr, const void* data, size_t len) {
        check(rax_mem_write(h_, addr, data, len), "mem_write");
    }
    void memWrite(uint64_t addr, const std::vector<uint8_t>& d) { memWrite(addr, d.data(), d.size()); }
    void memRead(uint64_t addr, void* data, size_t len) {
        check(rax_mem_read(h_, addr, data, len), "mem_read");
    }
    std::vector<uint8_t> memRead(uint64_t addr, size_t len) {
        std::vector<uint8_t> v(len);
        if (len) memRead(addr, v.data(), len);
        return v;
    }
    void memWriteVirt(uint64_t vaddr, const void* data, size_t len) {
        check(rax_mem_write_virt(h_, vaddr, data, len), "mem_write_virt");
    }
    void memReadVirt(uint64_t vaddr, void* data, size_t len) {
        check(rax_mem_read_virt(h_, vaddr, data, len), "mem_read_virt");
    }
    uint64_t translate(uint64_t vaddr, int access = RAX_ACCESS_READ) {
        uint64_t pa = 0;
        check(rax_mem_translate(h_, vaddr, access, &pa), "mem_translate");
        return pa;
    }
    std::vector<MemRegion> regions() const {
        size_t n = 0;
        check(rax_mem_regions(h_, nullptr, &n), "mem_regions");
        std::vector<MemRegion> v(n);
        if (n) check(rax_mem_regions(h_, v.data(), &n), "mem_regions");
        v.resize(n);
        return v;
    }

    // -- registers --
    static size_t regSize(Arch arch, int regid) {
        return rax_reg_size(static_cast<int>(arch), regid);
    }
    size_t regSize(int regid) const { return rax_reg_size(rax_engine_arch(h_), regid); }

    // Typed scalar read/write (T must be trivially copyable and match the
    // register's natural width). Arithmetic/enum values use native byte order;
    // aggregate values retain the C API's raw byte representation.
    template <class T> T reg(int regid) {
        static_assert(std::is_trivially_copyable_v<T>, "register type must be trivially copyable");
        T v{};
        size_t out = 0;
        check(rax_reg_read(h_, regid, &v, &out), "reg_read");
        detail::convertScalarByteOrder<T>(reinterpret_cast<unsigned char*>(&v));
        return v;
    }
    template <class T> void setReg(int regid, const T& v) {
        static_assert(std::is_trivially_copyable_v<T>, "register type must be trivially copyable");
        unsigned char bytes[sizeof(T)];
        std::memcpy(bytes, &v, sizeof(T));
        detail::convertScalarByteOrder<T>(bytes);
        check(rax_reg_write(h_, regid, bytes), "reg_write");
    }
    uint64_t regU64(int regid) {
        uint64_t v = 0;
        check(rax_reg_read_u64(h_, regid, &v), "reg_read_u64");
        return v;
    }
    void setReg(int regid, uint64_t v) { check(rax_reg_write_u64(h_, regid, v), "reg_write_u64"); }

    std::vector<uint8_t> regBytes(int regid) {
        size_t sz = regSize(regid);
        std::vector<uint8_t> v(sz);
        size_t out = 0;
        check(rax_reg_read(h_, regid, v.data(), &out), "reg_read");
        v.resize(out);
        return v;
    }
    void setRegBytes(int regid, const std::vector<uint8_t>& v) {
        check(rax_reg_write(h_, regid, v.data()), "reg_write");
    }

    // -- execution --
    Status start(uint64_t begin, uint64_t until = RAX_NO_ADDR, uint64_t timeoutUs = 0,
                 uint64_t count = 0) {
        rax_status s = rax_emu_start(h_, begin, until, timeoutUs, count);
        if (s != RAX_OK) throw Error(static_cast<Status>(s), "emu_start");
        return Status::Ok;
    }
    // Non-throwing variant: returns the status; inspect lastExit() for the reason.
    Status startStatus(uint64_t begin, uint64_t until = RAX_NO_ADDR, uint64_t timeoutUs = 0,
                       uint64_t count = 0) noexcept {
        return static_cast<Status>(rax_emu_start(h_, begin, until, timeoutUs, count));
    }
    uint64_t step(uint64_t count = 1) {
        uint64_t executed = 0;
        check(rax_emu_step(h_, count, &executed), "emu_step");
        return executed;
    }
    void stop() { check(rax_emu_stop(h_), "emu_stop"); }
    Exit lastExit() const {
        Exit e;
        std::memset(&e, 0, sizeof(e));
        rax_emu_last_exit(h_, &e);
        return e;
    }
    FaultInfo lastFault() const {
        FaultInfo f{};
        f.struct_size = sizeof(f);
        f.version = RAX_FAULT_INFO_VERSION;
        check(rax_emu_last_fault(h_, &f), "emu_last_fault");
        return f;
    }
    /// The exception the last run/step reported (check RAX_EXCEPTION_VALID).
    ExceptionInfo lastException() const {
        ExceptionInfo x{};
        x.struct_size = sizeof(x);
        x.version = RAX_EXCEPTION_INFO_VERSION;
        check(rax_emu_last_exception(h_, &x), "emu_last_exception");
        return x;
    }
    /// Last syscall in this run/step; check RAX_SYSCALL_VALID.
    SyscallInfo lastSyscall() const {
        SyscallInfo x{};
        x.struct_size = sizeof(x);
        x.version = RAX_SYSCALL_INFO_VERSION;
        check(rax_emu_last_syscall(h_, &x), "emu_last_syscall");
        return x;
    }
    uint64_t icount() const noexcept { return rax_emu_icount(h_); }
    bool userMode() const noexcept { return (rax_engine_mode(h_) & RAX_MODE_USER) != 0; }

    // -- interrupts --
    Status interrupt(uint32_t vector) noexcept {
        return static_cast<Status>(rax_interrupt(h_, vector));
    }
    void nmi() { check(rax_nmi(h_), "nmi"); }
    bool canInterrupt() const noexcept { return rax_can_interrupt(h_) != 0; }

    // -- hooks --
    uint32_t hookCode(uint64_t begin, uint64_t end, CodeFn fn) {
        auto* hk = newHook();
        hk->code = std::move(fn);
        return registerHook(hk, "hook_add_code", [&](uint32_t* id) {
            return rax_hook_add_code(h_, begin, end, &Engine::codeTramp, hk, id);
        });
    }
    uint32_t hookCode(CodeFn fn) { return hookCode(1, 0, std::move(fn)); } // all addresses
    uint32_t hookBlock(uint64_t begin, uint64_t end, CodeFn fn) {
        auto* hk = newHook();
        hk->code = std::move(fn);
        return registerHook(hk, "hook_add_block", [&](uint32_t* id) {
            return rax_hook_add_block(h_, begin, end, &Engine::codeTramp, hk, id);
        });
    }
    uint32_t hookIntr(IntrFn fn) {
        auto* hk = newHook();
        hk->intr = std::move(fn);
        return registerHook(hk, "hook_add_intr", [&](uint32_t* id) {
            return rax_hook_add_intr(h_, &Engine::intrTramp, hk, id);
        });
    }
    uint32_t hookIoIn(IoInFn fn) {
        auto* hk = newHook();
        hk->ioIn = std::move(fn);
        return registerHook(hk, "hook_add_io_in", [&](uint32_t* id) {
            return rax_hook_add_io_in(h_, &Engine::ioInTramp, hk, id);
        });
    }
    uint32_t hookIoOut(IoOutFn fn) {
        auto* hk = newHook();
        hk->ioOut = std::move(fn);
        return registerHook(hk, "hook_add_io_out", [&](uint32_t* id) {
            return rax_hook_add_io_out(h_, &Engine::ioOutTramp, hk, id);
        });
    }
    uint32_t hookMmioRead(MmioReadFn fn) {
        auto* hk = newHook();
        hk->mmioRead = std::move(fn);
        return registerHook(hk, "hook_add_mmio_read", [&](uint32_t* id) {
            return rax_hook_add_mmio_read(h_, &Engine::mmioReadTramp, hk, id);
        });
    }
    uint32_t hookMmioWrite(MmioWriteFn fn) {
        auto* hk = newHook();
        hk->mmioWrite = std::move(fn);
        return registerHook(hk, "hook_add_mmio_write", [&](uint32_t* id) {
            return rax_hook_add_mmio_write(h_, &Engine::mmioWriteTramp, hk, id);
        });
    }
    uint32_t hookInvalid(InvalidFn fn) {
        auto* hk = newHook();
        hk->invalid = std::move(fn);
        return registerHook(hk, "hook_add_invalid", [&](uint32_t* id) {
            return rax_hook_add_invalid(h_, &Engine::invalidTramp, hk, id);
        });
    }
    /// Per-access memory hook. `types` is a mask of RAX_HOOK_MEM_READ/WRITE/FETCH;
    /// `[begin, end]` filters by address (begin > end ⇒ all addresses).
    uint32_t hookMem(uint32_t types, uint64_t begin, uint64_t end, MemFn fn) {
        auto* hk = newHook();
        hk->mem = std::move(fn);
        return registerHook(hk, "hook_add_mem", [&](uint32_t* id) {
            return rax_hook_add_mem(h_, types, begin, end, &Engine::memTramp, hk, id);
        });
    }
    uint32_t hookMem(uint32_t types, MemFn fn) { return hookMem(types, 1, 0, std::move(fn)); }
    /// User-mode system-call hook (RAX_MODE_USER engines). The PC already holds
    /// the resume address; service the call through the register API.
    uint32_t hookSyscall(SyscallFn fn) {
        auto* hk = newHook();
        hk->syscall = std::move(fn);
        return registerHook(hk, "hook_add_syscall", [&](uint32_t* id) {
            return rax_hook_add_syscall(h_, &Engine::syscallTramp, hk, id);
        });
    }
    void hookDel(uint32_t id) {
        check(rax_hook_del(h_, id), "hook_del");
        for (auto it = hooks_.begin(); it != hooks_.end(); ++it) {
            if ((*it)->id == id) { hooks_.erase(it); break; }
        }
    }

    // -- context --
    std::vector<uint8_t> contextSave() const {
        size_t need = 0;
        check(rax_context_save(h_, nullptr, 0, &need), "context_save");
        std::vector<uint8_t> v(need);
        if (need) check(rax_context_save(h_, v.data(), v.size(), &need), "context_save");
        v.resize(need);
        return v;
    }
    void contextRestore(const void* data, size_t len) {
        check(rax_context_restore(h_, data, len), "context_restore");
    }
    void contextRestore(const std::vector<uint8_t>& v) { contextRestore(v.data(), v.size()); }

private:
    rax_engine* h_ = nullptr;
    std::vector<std::unique_ptr<detail::Hook>> hooks_;

    detail::Hook* newHook() {
        hooks_.push_back(std::make_unique<detail::Hook>());
        auto* hk = hooks_.back().get();
        hk->owner = this;
        return hk;
    }
    // Registers the newest hook, `hk`, through `add`; a failed registration
    // drops it (and its callback) before the error propagates.
    template <class Add>
    uint32_t registerHook(detail::Hook* hk, const char* what, Add add) {
        uint32_t id = 0;
        try {
            check(add(&id), what);
        } catch (...) {
            hooks_.pop_back();
            throw;
        }
        hk->id = id;
        return id;
    }

    void moveFrom(Engine&& o) noexcept {
        h_ = o.h_;
        hooks_ = std::move(o.hooks_);
        o.h_ = nullptr;
        for (auto& hk : hooks_) hk->owner = this; // fix up stable thunk back-pointers
    }

    static detail::Hook& hk(void* user) { return *static_cast<detail::Hook*>(user); }

    static void codeTramp(rax_engine*, uint64_t a, uint32_t s, void* u) {
        auto& h = hk(u);
        if (h.code) h.code(*h.owner, a, s);
    }
    static void intrTramp(rax_engine*, uint32_t v, void* u) {
        auto& h = hk(u);
        if (h.intr) h.intr(*h.owner, v);
    }
    static uint64_t ioInTramp(rax_engine*, uint32_t p, uint32_t s, void* u) {
        auto& h = hk(u);
        return h.ioIn ? h.ioIn(*h.owner, p, s) : 0;
    }
    static void ioOutTramp(rax_engine*, uint32_t p, uint32_t s, uint64_t val, void* u) {
        auto& h = hk(u);
        if (h.ioOut) h.ioOut(*h.owner, p, s, val);
    }
    static uint64_t mmioReadTramp(rax_engine*, uint64_t a, uint32_t s, void* u) {
        auto& h = hk(u);
        return h.mmioRead ? h.mmioRead(*h.owner, a, s) : 0;
    }
    static void mmioWriteTramp(rax_engine*, uint64_t a, uint32_t s, uint64_t val, void* u) {
        auto& h = hk(u);
        if (h.mmioWrite) h.mmioWrite(*h.owner, a, s, val);
    }
    static int invalidTramp(rax_engine*, uint64_t a, void* u) {
        auto& h = hk(u);
        return (h.invalid && h.invalid(*h.owner, a)) ? 1 : 0;
    }
    static void memTramp(rax_engine*, int kind, uint64_t a, uint32_t s, uint64_t val, void* u) {
        auto& h = hk(u);
        if (h.mem) h.mem(*h.owner, kind, a, s, val);
    }
    static void syscallTramp(rax_engine*, uint64_t pc, uint32_t insn, uint32_t imm, void* u) {
        auto& h = hk(u);
        if (h.syscall) h.syscall(*h.owner, pc, insn, imm);
    }
};

// Full-process RAII wrapper. See rax_process_* for the closed host-service
// profile and threading contract. Serialize calls except setCancelled().
class Process {
public:
    struct Image { std::string path; std::vector<uint8_t> bytes; };

    Process(const void* image, size_t size, const std::string& optionsJson = "{}",
            const std::vector<Image>& dependencies = {}) {
        std::vector<rax_process_image> images;
        images.reserve(dependencies.size());
        for (const auto& entry : dependencies)
            images.push_back({entry.path.data(), entry.path.size(), entry.bytes.data(), entry.bytes.size()});
        processCheck(rax_process_open_image(static_cast<const uint8_t*>(image), size,
            optionsJson.data(), optionsJson.size(), images.data(), images.size(), &h_));
    }
    explicit Process(const std::vector<uint8_t>& image, const std::string& optionsJson = "{}",
                     const std::vector<Image>& dependencies = {})
        : Process(image.data(), image.size(), optionsJson, dependencies) {}
    ~Process() { if (h_) rax_process_close(h_); }
    Process(const Process&) = delete;
    Process& operator=(const Process&) = delete;
    Process(Process&& other) noexcept : h_(std::exchange(other.h_, nullptr)) {}
    Process& operator=(Process&& other) noexcept {
        if (this != &other) {
            if (h_) rax_process_close(h_);
            h_ = std::exchange(other.h_, nullptr);
        }
        return *this;
    }

    rax_process_result run(uint64_t maxTurns, uint64_t timeoutUs = 0) {
        rax_process_result result{};
        result.struct_size = sizeof(result);
        result.version = RAX_PROCESS_RESULT_VERSION;
        processCheck(rax_process_run(h_, maxTurns, timeoutUs, &result));
        return result;
    }
    void setCancelled(bool cancelled = true) {
        processCheck(rax_process_set_cancelled(h_, cancelled ? 1 : 0));
    }
    std::string infoJson() const {
        size_t required = 0;
        processCheck(rax_process_info_json(h_, nullptr, 0, &required));
        std::vector<char> bytes(required);
        processCheck(rax_process_info_json(h_, bytes.data(), bytes.size(), &required));
        return std::string(bytes.data(), required ? required - 1 : 0);
    }
    std::vector<uint8_t> context(uint32_t tid) const {
        size_t required = 0;
        processCheck(rax_process_context_read(h_, tid, nullptr, 0, &required));
        std::vector<uint8_t> bytes(required);
        processCheck(rax_process_context_read(h_, tid, bytes.data(), bytes.size(), &required));
        bytes.resize(required);
        return bytes;
    }
    void setContext(uint32_t tid, const std::vector<uint8_t>& bytes) {
        processCheck(rax_process_context_write(h_, tid, bytes.data(), bytes.size()));
    }
    std::vector<uint8_t> readMemory(uint64_t address, size_t size) const {
        transferBound(size);
        std::vector<uint8_t> bytes(size);
        processCheck(rax_process_mem_read(h_, address, bytes.data(), bytes.size()));
        return bytes;
    }
    void writeMemory(uint64_t address, const void* data, size_t size) {
        processCheck(rax_process_mem_write(h_, address, static_cast<const uint8_t*>(data), size));
    }
    void feedStdin(const void* data, size_t size) {
        processCheck(rax_process_stdin_feed(h_, static_cast<const uint8_t*>(data), size));
    }
    std::vector<uint8_t> readOutput(uint32_t stream, size_t capacity) {
        transferBound(capacity);
        std::vector<uint8_t> bytes(capacity);
        size_t written = 0;
        processCheck(rax_process_output_read(h_, stream, bytes.data(), bytes.size(), &written));
        bytes.resize(written);
        return bytes;
    }
    rax_process* handle() const noexcept { return h_; }

private:
    rax_process* h_ = nullptr;
    static void transferBound(size_t size) {
        if (size > (size_t(16) << 20)) throw Error(Status::Bounds, "process transfer exceeds 16 MiB");
    }
    static void processCheck(rax_status status) {
        if (status == RAX_OK) return;
        size_t required = 0;
        std::string message = "process operation";
        if (rax_process_last_error(nullptr, 0, &required) == RAX_OK && required) {
            std::vector<char> text(required);
            if (rax_process_last_error(text.data(), text.size(), &required) == RAX_OK)
                message.assign(text.data(), required - 1);
        }
        throw Error(static_cast<Status>(status), message);
    }
};

// Multi-vCPU virtual machine RAII wrapper (ABI 1.20).
// stop() and kick() are thread-safe from any thread while run() is executing.
class Vm {
public:
    explicit Vm(const rax_vm_config& cfg) {
        rax_vm_config c = cfg;
        if (c.size == 0) c.size = sizeof(rax_vm_config);
        check(rax_vm_open(&c, &h_));
    }
    Vm(Arch arch, uint32_t mode, uint32_t vcpuCount,
       uint32_t threadingMode = RAX_THREADING_AUTO,
       uint64_t memBase = 0, uint64_t memSize = 0) {
        rax_vm_config cfg{};
        cfg.size = sizeof(cfg);
        cfg.arch = static_cast<int32_t>(arch);
        cfg.mode = mode;
        cfg.vcpu_count = vcpuCount;
        cfg.mem_base = memBase;
        cfg.mem_size = memSize;
        cfg.mem_perms = RAX_PROT_ALL;
        cfg.threading_mode = threadingMode;
        check(rax_vm_open(&cfg, &h_));
    }
    ~Vm() { if (h_) rax_vm_close(h_); }
    Vm(const Vm&) = delete;
    Vm& operator=(const Vm&) = delete;
    Vm(Vm&& other) noexcept : h_(std::exchange(other.h_, nullptr)) {}
    Vm& operator=(Vm&& other) noexcept {
        if (this != &other) {
            if (h_) rax_vm_close(h_);
            h_ = std::exchange(other.h_, nullptr);
        }
        return *this;
    }

    uint32_t vcpuCount() const noexcept { return rax_vm_vcpu_count(h_); }
    void memMap(uint64_t addr, uint64_t size, uint32_t perms = RAX_PROT_ALL) {
        check(rax_vm_mem_map(h_, addr, size, perms));
    }
    void memRead(uint64_t addr, void* buf, size_t len) const {
        check(rax_vm_mem_read(h_, addr, buf, len));
    }
    std::vector<uint8_t> memRead(uint64_t addr, size_t len) const {
        std::vector<uint8_t> out(len);
        if (len) memRead(addr, out.data(), len);
        return out;
    }
    void memWrite(uint64_t addr, const void* bytes, size_t len) {
        check(rax_vm_mem_write(h_, addr, bytes, len));
    }
    void memWrite(uint64_t addr, const std::vector<uint8_t>& bytes) {
        if (!bytes.empty()) memWrite(addr, bytes.data(), bytes.size());
    }
    uint64_t regU64(uint32_t vcpuId, int regid) {
        uint64_t v = 0;
        check(rax_vm_vcpu_reg_read_u64(h_, vcpuId, regid, &v));
        return v;
    }
    void setRegU64(uint32_t vcpuId, int regid, uint64_t value) {
        check(rax_vm_vcpu_reg_write_u64(h_, vcpuId, regid, value));
    }
    void run(uint64_t maxInsnsPerVcpu = 0, uint64_t timeoutUs = 0) {
        check(rax_vm_run(h_, maxInsnsPerVcpu, timeoutUs));
    }
    void stop() noexcept { rax_vm_stop(h_); }
    void kick(uint32_t vcpuId) { check(rax_vm_vcpu_kick(h_, vcpuId)); }
    rax_exit lastExit(uint32_t vcpuId) const {
        rax_exit e{};
        check(rax_vm_vcpu_last_exit(h_, vcpuId, &e));
        return e;
    }
    rax_vm* handle() const noexcept { return h_; }

private:
    rax_vm* h_ = nullptr;
    static void check(rax_status st) {
        if (st != RAX_OK) throw Error(static_cast<Status>(st), rax_strerror(st));
    }
};

// Parallel batch static decode (ABI 1.20). With threads = 0 or 1 the call runs on
// the calling thread; pass a worker count above 1 for parallel work.
inline std::vector<rax_decoded> decodeBatch(const std::vector<rax_batch_item>& items,
                                            uint32_t threads = 0,
                                            std::vector<rax_status>* statusesOut = nullptr) {
    std::vector<rax_decoded> out(items.size());
    if (statusesOut) statusesOut->assign(items.size(), RAX_OK);
    if (items.empty()) return out;
    rax_status st = rax_decode_batch(
        items.data(), items.size(), threads, out.data(),
        statusesOut ? statusesOut->data() : nullptr);
    if (st != RAX_OK) throw Error(static_cast<Status>(st), rax_strerror(st));
    return out;
}

// Parallel batch static analysis summaries (ABI 1.20). The threads argument works
// as in decodeBatch().
inline std::vector<rax_analysis> analyzeBatch(const std::vector<rax_batch_item>& items,
                                              uint32_t threads = 0,
                                              std::vector<rax_status>* statusesOut = nullptr) {
    std::vector<rax_analysis> out(items.size());
    if (statusesOut) statusesOut->assign(items.size(), RAX_OK);
    if (items.empty()) return out;
    rax_status st = rax_analyze_batch(
        items.data(), items.size(), threads, out.data(),
        statusesOut ? statusesOut->data() : nullptr);
    if (st != RAX_OK) throw Error(static_cast<Status>(st), rax_strerror(st));
    return out;
}

} // namespace rax

#endif // RAX_HPP
