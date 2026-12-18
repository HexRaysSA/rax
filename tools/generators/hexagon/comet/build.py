#!/usr/bin/env python3
"""Build a Linux 6.12 Comet kernel with a static BusyBox initramfs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile

from toolchain import CRT7, HERE, LLVM7, RUNTIME_ASM, TINFO, Toolchain, check_elf, llvm7, unpack

VERSIONS = (4, 5, 55, 60, 62, 65, 66, 67, 68, 69)
DEFAULT_OUT = HERE.parents[3] / "target/hexagon-comet"
LINUX = "linux-6.12.tar.xz"
BUSYBOX = "busybox-1.37.0.tar.bz2"
MUSL_REV = "6d7621470acf277cbb00550655ed7140d3e4cff9"
MUSL = f"musl-{MUSL_REV}.tar.gz"
BUILTINS = ("https://raw.githubusercontent.com/llvm/llvm-project/llvmorg-22.1.8/"
            "compiler-rt/lib/builtins/hexagon/")
BASE_URLS = {
    LINUX: f"https://cdn.kernel.org/pub/linux/kernel/v6.x/{LINUX}",
    BUSYBOX: f"https://busybox.net/downloads/{BUSYBOX}",
    MUSL: f"https://codeload.github.com/qualcomm/musl/tar.gz/{MUSL_REV}",
}
V4_URLS = {
    f"{LLVM7}.tar.xz": "https://releases.llvm.org/7.1.0/" + LLVM7.replace("+", "%2B") + ".tar.xz",
    CRT7: f"https://releases.llvm.org/7.1.0/{CRT7}",
    TINFO: f"https://deb.debian.org/debian/pool/main/n/ncurses/{TINFO}",
}
CMDLINE = "mem=128M console=ttyS0,115200n8 rdinit=/init"
APPLETS = """
LFS BUSYBOX FEATURE_PREFER_APPLETS STATIC INSTALL_APPLET_SYMLINKS NO_DEBUG_LIB
FEATURE_BUFFERS_USE_MALLOC FEATURE_EDITING TRY_LOOP_CONFIGURE CAT ECHO ENV FALSE
ID LS MKDIR PRINTF PWD SLEEP TEST TRUE UNAME MOUNT SETSID SH_IS_ASH BASH_IS_NONE
SHELL_ASH ASH ASH_OPTIMIZE_FOR_SIZE ASH_JOB_CONTROL ASH_EXPAND_PRMT ASH_ECHO
ASH_PRINTF ASH_TEST FEATURE_SH_MATH FEATURE_SH_MATH_64 FEATURE_SH_STANDALONE
""".split()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def acquire(cache, name, url, expected, offline):
    """Only publish a new download once it matches the pinned digest."""
    path = cache / name
    if not path.exists():
        if offline:
            raise FileNotFoundError(f"offline cache is missing {name}")
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as handle:
            partial = Path(handle.name)
        try:
            subprocess.run(["curl", "--fail", "--location", "--proto", "=https",
                            "--retry", "3", "--connect-timeout", "30",
                            "--output", partial, url], check=True)
            if digest(partial) != expected:
                raise ValueError(f"downloaded SHA-256 differs for {name}")
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    elif digest(path) != expected:
        raise ValueError(f"cached SHA-256 differs for {name}")


def sources(cache, versions, offline):
    pins = {}
    for line in (HERE / "sources.sha256").read_text().splitlines():
        sha, name = line.split()
        if (not re.fullmatch("[0-9a-f]{64}", sha) or name in pins
                or name != Path(name).name):
            raise ValueError(f"invalid source pin {line!r}")
        pins[name] = sha
    expected = set(BASE_URLS) | set(V4_URLS) | RUNTIME_ASM
    if pins.keys() != expected:
        raise ValueError(f"unexpected or missing source pins: {sorted(pins.keys() ^ expected)}")
    urls = BASE_URLS.copy()
    if 4 in versions:
        if platform.machine() != "x86_64" or platform.system() != "Linux":
            raise RuntimeError("the pinned V4 cross compiler needs an x86-64 Linux host")
        urls.update(V4_URLS)
    urls.update({name: BUILTINS + name for name in sorted(RUNTIME_ASM)})
    cache.mkdir(parents=True, exist_ok=True)
    for name, url in urls.items():
        acquire(cache, name, url, pins[name], offline)
    return {name: pins[name] for name in urls}


def busybox(tc):
    source = tc.root / "busybox"
    unpack(tc.cache / BUSYBOX, source)
    make = ["make", "-C", source, "ARCH=hexagon", f"CROSS_COMPILE={tc.busybox_tools()}"]
    tc.run(*make, "allnoconfig")
    config = source / ".config"
    settings = {key: "y" for key in APPLETS}
    # BusyBox include/libbb.h describes this switch for compilers that
    # hoist the read of ash's global pointer across its allocation.
    options = "-DBB_GLOBAL_CONST="
    if tc.version == 4:
        options += " -G0 -mlong-calls -fPIC"
    settings.update(EXTRA_CFLAGS=f'"{options}"', FEATURE_EDITING_MAX_LEN="1024",
                    BUSYBOX_EXEC_PATH='"/proc/self/exe"')
    lines = []
    for line in config.read_text().splitlines():
        match = re.match(r"(?:# )?CONFIG_(\w+)(?:=| is not set)", line)
        if not match or match[1] not in settings:
            lines.append(line)
    lines += [f"CONFIG_{k}={v}" for k, v in settings.items()]
    config.write_text("\n".join(lines) + "\n")
    tc.run(*make, "oldconfig", input=b"\n" * 4096)
    resolved = set(config.read_text().splitlines())
    missing = [k for k, v in settings.items() if f"CONFIG_{k}={v}" not in resolved]
    if missing:
        raise ValueError(f"BusyBox configuration dropped {missing}")
    tc.run(*make, f"-j{tc.jobs}")
    program = source / "busybox"
    check_elf(program, tc.version)
    return program


def initramfs(root, program):
    manifest = root / "initramfs.txt"
    manifest.write_text(f"""dir /bin 0755 0 0
dir /dev 0755 0 0
dir /proc 0555 0 0
dir /sys 0555 0 0
dir /tmp 01777 0 0
nod /dev/console 0600 0 0 c 5 1
nod /dev/ttyS0 0600 0 0 c 4 64
nod /dev/tty 0666 0 0 c 5 0
nod /dev/null 0666 0 0 c 1 3
file /bin/busybox {program} 0755 0 0
slink /bin/sh busybox 0777 0 0
slink /bin/mount busybox 0777 0 0
file /init {HERE / "init"} 0755 0 0
""")
    return manifest


def configure(tc, linux, kernel):
    make = ["make", "-C", linux, f"O={kernel}", "ARCH=hexagon", "LLVM=1",
            "CROSS_COMPILE=hexagon-linux-musl-", *tc.kernel_flags()]
    tc.run(*make, "comet_defconfig")
    cfg = [linux / "scripts/config", "--file", kernel / ".config",
           "--set-val", "HEXAGON_ARCH_VERSION", str(tc.version),
           "--set-str", "CMDLINE", CMDLINE,
           "--set-str", "LOCALVERSION", "",
           "--set-val", "SERIAL_8250_NR_UARTS", "1",
           "--set-val", "SERIAL_8250_RUNTIME_UARTS", "1"]
    # This profile runs entirely from initramfs and has no block controller.
    for name in ("SMP MODULES NET INPUT VT HID USB_SUPPORT SOUND DRM DEBUG_INFO "
                 "BLOCK PCI EXT2_FS EXT3_FS EXT4_FS INITRAMFS_COMPRESSION_NONE "
                 "INITRAMFS_PRESERVE_MTIME").split():
        cfg.extend(["-d", name])
    for name in ("DEVTMPFS DEVTMPFS_MOUNT BLK_DEV_INITRD BINFMT_ELF BINFMT_SCRIPT "
                 "TMPFS SHMEM PROC_FS SYSFS TTY SERIAL_8250 SERIAL_8250_CONSOLE "
                 "INITRAMFS_COMPRESSION_GZIP").split():
        cfg.extend(["-e", name])
    tc.run(*cfg)
    tc.run(*make, "olddefconfig")
    tc.run(*make, f"-j{tc.jobs}", f"INSTALL_HDR_PATH={tc.sysroot}/usr", "headers_install")
    return make


def build(tc, linux, output, pins):
    kernel = tc.root / "kernel"
    make = configure(tc, linux, kernel)
    tc.runtime(tc.root.parent / "musl")
    program = busybox(tc)
    # Kbuild runs in the output directory. CONFIG_IKCONFIG embeds this
    # name in the image, so it must be independent of the temporary path.
    manifest = initramfs(kernel, program)
    tc.run(linux / "scripts/config", "--file", kernel / ".config",
           "--set-str", "INITRAMFS_SOURCE", manifest.name)
    tc.run(*make, "olddefconfig")
    required = {
        f"CONFIG_HEXAGON_ARCH_VERSION={tc.version}", "CONFIG_HEXAGON_COMET=y",
        "CONFIG_PAGE_SIZE_4KB=y", "CONFIG_SERIAL_8250_CONSOLE=y",
        "# CONFIG_SMP is not set", f'CONFIG_CMDLINE="{CMDLINE}"',
        f'CONFIG_INITRAMFS_SOURCE="{manifest.name}"', "CONFIG_INITRAMFS_COMPRESSION_GZIP=y",
    }
    missing = required.difference((kernel / ".config").read_text().splitlines())
    if missing:
        raise ValueError(f"kernel configuration dropped {sorted(missing)}")
    tc.run(*make, f"-j{tc.jobs}", "vmlinux")
    vmlinux = kernel / "vmlinux"
    check_elf(vmlinux, tc.version)
    tc.verify_early_jump(linux, kernel)
    symbols = tc.run("llvm-nm", vmlinux, capture_output=True, text=True).stdout
    if not re.search(r"^c0001000 \w external_cmdline_buffer$", symbols, re.M):
        raise ValueError("unexpected kernel command line buffer address")
    image = tc.root / "boot.bin"
    tc.run("llvm-objcopy", "-O", "binary", vmlinux, image)
    if image.read_bytes()[4096:4608] != bytes(512):
        raise ValueError("Comet boot image does not reserve the command line")
    files = {"boot.bin": image, "vmlinux": vmlinux, "busybox": program,
             "linux.config": kernel / ".config", "busybox.config": program.parent / ".config"}
    record = {
        "isa": f"v{tc.version}",
        "sources": pins,
        "artifacts": {name: digest(path) for name, path in files.items()},
        "clang": tc.run("clang", "--version", capture_output=True, text=True).stdout.splitlines()[0],
        "inputs": {name: digest(HERE / name) for name in
                   ("build.py", "toolchain.py", "assemble_v4.py", "init", "rax_comet.c")},
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, path in files.items():
        shutil.copyfile(path, output / name)
    (output / "manifest.json").write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    print(f"Built {output / 'boot.bin'}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument("--isa", choices=[f"v{v}" for v in VERSIONS], nargs="+", default=["v68"])
    targets.add_argument("--all", action="store_true", help="build all ten guest revisions")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache", type=Path, help="directory for the pinned downloads")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("-j", "--jobs", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    return args


def main():
    args = parse_args()
    versions = VERSIONS if args.all else list(dict.fromkeys(int(a[1:]) for a in args.isa))
    out = args.out.resolve()
    cache = args.cache.resolve() if args.cache else out / "cache"
    if any(re.search(r"\s", str(path)) for path in (out, HERE)):
        raise ValueError("the kernel and initramfs build require paths without whitespace")
    pins = sources(cache, versions, args.offline)
    env = os.environ.copy()
    for name in ("CFLAGS", "CPPFLAGS", "CXXFLAGS", "LDFLAGS", "ARCH", "CROSS_COMPILE",
                 "KBUILD_OUTPUT", "KCONFIG_CONFIG", "MAKEFLAGS", "LLVM_IAS"):
        env.pop(name, None)
    env.update(KBUILD_BUILD_USER="rax", KBUILD_BUILD_HOST="comet", KBUILD_BUILD_VERSION="1",
               KBUILD_BUILD_TIMESTAMP="2024-11-17 00:00:00 +0000", SOURCE_DATE_EPOCH="1731801600",
               LC_ALL="C", TZ="UTC", DEBUGINFOD_URLS="")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out, prefix=".build-") as workdir:
        work = Path(workdir)
        linux = work / "linux"
        unpack(cache / LINUX, linux)
        unpack(cache / MUSL, work / "musl")
        # No architecture or generic kernel source changes. Add one board
        # translation unit and register it in the existing kernel Makefile.
        board = linux / "arch/hexagon/kernel"
        shutil.copyfile(HERE / "rax_comet.c", board / "rax_comet.c")
        with (board / "Makefile").open("a") as makefile:
            makefile.write("\nobj-y += rax_comet.o\n")
        legacy = llvm7(cache, work) if 4 in versions else {}
        for v in versions:
            print(f"Building Comet V{v}", flush=True)
            root = work / f"v{v}"
            root.mkdir()
            tc = Toolchain(v, root, cache, args.jobs, env | (legacy if v == 4 else {}))
            build(tc, linux, out / f"v{v}", pins)


if __name__ == "__main__":
    main()
