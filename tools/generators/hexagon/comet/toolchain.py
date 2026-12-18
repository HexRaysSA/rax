"""Build the target C runtime and configure the Comet guest toolchain."""
from pathlib import Path
import os
import shlex
import shutil
import struct
import subprocess

HERE = Path(__file__).resolve().parent
TRIPLE = "hexagon-unknown-linux-musl"
LLVM7 = "clang+llvm-7.1.0-x86_64-linux-gnu-ubuntu-14.04"
TINFO = "libtinfo5_6.4-4_amd64.deb"
CRT7 = "compiler-rt-7.1.0.src.tar.xz"
INTEGER_ASM = frozenset(f"{op}{width}3.S" for op in ("div", "mod", "udiv", "umod")
                        for width in ("di", "si"))
RUNTIME_ASM = INTEGER_ASM | {"dfaddsub.S", "dfdiv.S", "dfmul.S"}
SOFT_FLOAT = """
comparedf2 comparesf2 adddf3 addsf3 divdf3 divsf3 extendsfdf2 fixdfdi fixdfsi
fixsfdi fixsfsi fixunsdfdi fixunsdfsi fixunssfdi fixunssfsi floatdidf floatdisf
floatsidf floatsisf floatundidf floatundisf floatunsidf floatunsisf muldf3 mulsf3
subdf3 subsf3 truncdfsf2
""".split()


def flags(version):
    return {4: 3, 5: 4, 55: 5}.get(version, int(str(version), 16))


def check_elf(path, version, kind=2):
    """ELF32 little-endian, expected e_type, EM_HEXAGON and e_flags."""
    with path.open("rb") as stream:
        header = stream.read(52)
    if (len(header) != 52 or header[:7] != b"\x7fELF\x01\x01\x01"
            or struct.unpack_from("<HH", header, 16) != (kind, 164)
            or struct.unpack_from("<I", header, 36)[0] != flags(version)):
        raise ValueError(f"{path} is not a Hexagon V{version} ELF of type {kind}")


def unpack(archive, directory, *members):
    directory.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "--no-same-owner", "-xf", archive, "-C", directory,
                    "--strip-components=1", *members], check=True)


def llvm7(cache, root):
    """Unpack only the legacy assembler, C compiler and their local support."""
    unpack(cache / f"{LLVM7}.tar.xz", root / "clang7",
           f"{LLVM7}/bin/clang-7", f"{LLVM7}/lib/clang")
    unpack(cache / CRT7, root / "compiler-rt")
    subprocess.run(["dpkg-deb", "-x", cache / TINFO, root / "tinfo"], check=True)
    return {
        "LD_LIBRARY_PATH": str(root / "tinfo/lib/x86_64-linux-gnu"),
        "COMET_CLANG7": str(root / "clang7/bin/clang-7"),
    }


class Toolchain:
    def __init__(self, version, root, cache, jobs, env):
        self.version = version
        self.root = root
        self.cache = cache
        self.jobs = jobs
        self.env = env.copy()
        self.sysroot = root / "sysroot"
        self.tools = root / "bin"
        self.tools.mkdir()
        self.cc = self.env.get("COMET_CLANG7", "clang") if version == 4 else "clang"
        self.target = [self.cc, f"--target={TRIPLE}", f"-mv{version}"]
        self.builtins = self.sysroot / "usr/lib/libclang_rt.builtins-hexagon.a"
        self.builtins.parent.mkdir(parents=True)

    def run(self, *args, cwd=None, **options):
        return subprocess.run(args, cwd=cwd or self.root, env=self.env, check=True, **options)

    def kernel_flags(self):
        cflags = ["-Wno-null-pointer-arithmetic"]
        # With LLVM 22.1.8 the greedy allocator can interchange R11:10 and
        # R15:14 in do_pagemap_cmd across identical invocations. Keep the
        # configuration, source and optimizer intact and pin this one object.
        extra = ["CFLAGS_task_mmu.o=-mllvm -regalloc=basic"]
        if self.version == 4:
            # Linux 6.12 requires a recent Clang. Use its integer frontend
            # and assemble every resulting file with the real V4 target.
            (self.tools / "llvm-mc").symlink_to(HERE / "assemble_v4.py")
            target = ["-mv5", f"-B{self.tools}/", "-fno-integrated-as", "-fno-addrsig"]
            cflags.extend(target)
            extra.append("KAFLAGS=" + " ".join(target))
        else:
            # arch/hexagon/include/asm/elf.h only defines this through V4.
            cflags.append(f"-DELF_CORE_EFLAGS={flags(self.version):#x}")
            if self.version < 60:
                extra.append("AFLAGS_memcpy_likely_aligned.o=-Xclangas -target-feature -Xclangas +v60")
        # ld.lld obtains the ISA from its inputs and rejects GNU -G0/-mvN.
        return ["ldflags-y=", "LDFLAGS_vmlinux=", "KCFLAGS=" + " ".join(cflags), *extra]

    def verify_early_jump(self, linux, kernel):
        """Check the one hint spelling against a native pre-V60 assembly."""
        if self.version >= 60:
            return
        obj = kernel / "arch/hexagon/lib/memcpy_likely_aligned.o"
        check_elf(obj, self.version, kind=1)
        source = (linux / "arch/hexagon/lib/memcpy_likely_aligned.S").read_text()
        # This is a separate reference assembly, never linked into the guest.
        hint = "if (!p2) jumpr:t r31"
        if source.count(hint) != 1:
            raise ValueError("unexpected pre-V60 jump spelling")
        body = source.split("SYM_FUNC_START(", 1)[1].split("\n", 1)[1].split("SYM_FUNC_END(", 1)[0]
        body = body.replace(hint, "if (!p2) jumpr r31")
        self.run(*self.target, "-c", "-x", "assembler", "-", "-o", "reference.o",
                 input=body.encode())
        self.run("llvm-objcopy", "--dump-section", ".text=expected", "reference.o")
        self.run("llvm-objcopy", "--dump-section", ".text=actual", obj, "observed.o")
        reference = (self.root / "expected").read_bytes()
        observed = (self.root / "actual").read_bytes()
        # Parse bits depend on packet position. The jump and all of its
        # operands must match, allowing solely the otherwise unused bit 12.
        delta = [i for i, (x, y) in enumerate(zip(reference, observed)) if x != y]
        if len(reference) != len(observed) or len(delta) != 1:
            raise ValueError("pre-V60 memory helper differs outside the branch hint")
        byte = delta[0]
        word = struct.unpack_from("<I", reference, byte & ~3)[0]
        if byte % 4 != 1 or observed[byte] ^ reference[byte] != 0x10 or word & ~0xc000 != 0x537f0200:
            raise ValueError("unexpected pre-V60 branch encoding")

    def runtime(self, musl):
        objects = []
        assembly = INTEGER_ASM if self.version == 4 else RUNTIME_ASM
        for name in sorted(assembly):
            source = self.cache / name
            obj = self.root / (source.name + ".o")
            self.run(*self.target, "-G0", "-c", source, "-o", obj)
            check_elf(obj, self.version, kind=1)
            objects.append(obj)
        self.run("llvm-ar", "rcs", self.builtins, *objects)
        build = self.root / "musl"
        build.mkdir()
        env = self.env | {
            "AR": "llvm-ar", "STRIP": "llvm-strip", "RANLIB": "llvm-ranlib",
            "CC": shlex.join(self.target), "LIBCC": str(self.builtins),
            "CFLAGS": "-G0 -O1 -fno-builtin -mlong-calls -Wno-switch-bool -Wno-unsupported-floating-point-opt",
        }
        subprocess.run([musl / "configure", "--disable-shared", "--target=hexagon",
                        f"--prefix={self.sysroot}/usr"], cwd=build, env=env, check=True)
        args = []
        if self.version == 4:
            # Select musl's portable routines in place of its three inline
            # hardware-FP overrides. The compiler supplies soft-FP libcalls.
            args.append("ARCH_SRCS=$(filter-out %/math/hexagon/fmaf.c %/math/hexagon/fmaxf.c "
                        "%/math/hexagon/fminf.c,$(sort $(wildcard $(ARCH_GLOBS))))")
        self.run("make", f"-j{self.jobs}", *args, "install", cwd=build)
        check_elf(self.sysroot / "usr/lib/crt1.o", self.version, kind=1)
        if self.version == 4:
            self.soft_float()

    def soft_float(self):
        src = self.root.parent / "compiler-rt/lib/builtins"
        objects = []
        for name in SOFT_FLOAT:
            obj = self.root / f"{name}.o"
            self.run(*self.target, "-G0", "-O2", "-ffreestanding", "-fno-builtin",
                     "-isystem", self.sysroot / "usr/include", "-I", src,
                     "-c", src / f"{name}.c", "-o", obj)
            objects.append(obj)
        # Match the V4 compiler's libcall names, including intra-library calls.
        symbols = self.run("llvm-nm", "--defined-only", *objects, capture_output=True, text=True)
        names = set()
        for line in symbols.stdout.splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[1] in ("T", "W") and parts[2].startswith("__"):
                names.add(parts[2])
        rename = self.root / "soft-float.map"
        rename.write_text("".join(f"{n} __hexagon_{n[2:]}\n" for n in sorted(names)))
        for obj in objects:
            self.run("llvm-objcopy", f"--redefine-syms={rename}", obj)
        entry = self.root / "abi2.o"
        self.run(*self.target, "-G0", "-c", src / "hexagon/common_entry_exit_abi2.S", "-o", entry)
        self.run("llvm-ar", "rcs", self.builtins, entry, *objects)

    def busybox_tools(self):
        for suffix in ("ar", "strip", "nm", "ld", "ranlib", "objcopy", "objdump", "readelf"):
            tool = "ld.lld" if suffix == "ld" else "llvm-" + suffix
            path = shutil.which(tool)
            if not path:
                raise RuntimeError(f"missing {tool}")
            (self.tools / f"hx-{suffix}").symlink_to(path)
        # The old Clang driver looks for a proprietary linker. Use the
        # modern Linux driver solely to link the already assembled V4 objects.
        flags = [f"--sysroot={self.sysroot}", "-Wno-unused-command-line-argument"]
        driver = ["#!/bin/sh", "set -eu"]
        if self.version == 4:
            compile_cmd = shlex.join([*self.target, *flags, "-isystem", f"{self.sysroot}/usr/include"])
            driver.extend([
                'for arg in "$@"; do',
                '    case "$arg" in',
                '        -c|-S|-E|-M|-MM|-dM|-dumpmachine|-v|--version)',
                f'            exec {compile_cmd} "$@"',
                '            ;;',
                '    esac',
                'done',
            ])
        link = ["clang", f"--target={TRIPLE}", f"-mv{max(self.version, 5)}", "-fuse-ld=lld", *flags]
        driver.append(f'exec {shlex.join(link)} "$@"')
        wrapper = self.tools / "hx-gcc"
        wrapper.write_text("\n".join(driver) + "\n")
        wrapper.chmod(0o755)
        return str(self.tools / "hx-")
