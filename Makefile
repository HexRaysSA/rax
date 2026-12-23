# Rax Emulator Makefile
#
# Targets:
#   build          - Build rax library and binaries (release)
#   build-debug    - Build rax in debug mode
#   pgo            - Profile-guided release build for the build host
#   bench          - Build and run the throughput benchmarks
#   test/tests     - Run all tests of rax and the engine crates, with ignored tests
#   test-quick     - Run tests without x86_64-suite and ignored tests (faster)
#   microkernel    - Build the bare-metal microkernel for four architectures
#   microkernel-<arch> - Build it for x86_64, aarch64 or armv6 only
#   test-microkernel - Boot the microkernel on five machines and check the results
#   run-microkernel- Start the example runner (does not run the current image)
#   linux          - Fetch and build a Linux kernel for the build host (uncompressed vmlinux)
#   run-linux      - Build rax and boot a local x86-64 Linux kernel in the emulator
#   clean          - Clean Cargo build output
#   clean-linux    - Remove the fetched Linux source and linux/vmlinux
#   help           - Show the target list

# Linux kernel configuration
LINUX_VERSION ?= v6.12
LINUX_DIR     := linux/kernel/linux
LINUX_VMLINUX := linux/vmlinux
NPROC         := $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)

.PHONY: all build build-debug pgo bench test tests test-quick microkernel microkernel-x86_64 microkernel-aarch64 microkernel-armv6 test-microkernel run-microkernel linux run-linux clean clean-linux help

# Default target
all: build

# Build rax in release mode
build:
	cargo build --release

# Build rax in debug mode
build-debug:
	cargo build

# Profile-guided optimization build (~+20% interpreter throughput).
# Produces target/release/rax optimized for the build host (target-cpu=native).
# For a portable PGO build: PGO_TARGET_CPU=x86-64-v3 make pgo
pgo:
	@bash tools/build/pgo-build.sh

# Build + run the interpreter and AArch64 JIT throughput benchmarks (MIPS).
bench:
	RUSTFLAGS="-C target-cpu=native" cargo build --release --example bench_loop --example bench_mem --example bench_jit
	./target/release/examples/bench_loop
	./target/release/examples/bench_mem
	./target/release/examples/bench_jit

# Run the tests of rax and the engine crates, with x86_64-suite and the ignored
# tests. This leaves out rax-capi and the ASL parser. Tests skip when their guest
# image, device or reference tool is missing.
test:
	cargo test --release --features x86_64-suite -- --include-ignored

# Alias for test
tests: test

# Run tests without the full x86_64 instruction suite (faster)
test-quick:
	cargo test --release

# Build the bare-metal microkernel for four architectures (x86_64, aarch64,
# armv6, armv5tej). Requires a nightly toolchain with rust-src.
microkernel:
	./guests/microkernel/build.sh all

microkernel-x86_64:
	./guests/microkernel/build.sh x86_64
microkernel-aarch64:
	./guests/microkernel/build.sh aarch64
microkernel-armv6:
	./guests/microkernel/build.sh armv6

# Boot the microkernel on x86_64, aarch64, armv6 and armv5tej (Versatile PB and
# Integrator/CP) under rax. Every boot has to pass all in-guest checks and print
# the same n-body checksum. Images are built only if they are missing. Set
# FORCE_BUILD=1 to rebuild them.
# The microkernel CI workflow checks the same boots on every push.
test-microkernel:
	./guests/microkernel/run-all.sh

# Build the x86_64 microkernel and start examples/run_microkernel.rs. The example
# loads the image at 1 MiB, but the image is linked at 16 MiB, above the RAM that
# the example provides. Use test-microkernel, or boot the image directly:
#   rax --backend emulator --arch x86-64 --kernel guests/microkernel/microkernel-x86_64.bin
run-microkernel: microkernel-x86_64
	cargo run --release --no-default-features --features all-guests,all-personalities --example run_microkernel

# Fetch Linux kernel source. LINUX_VERSION applies only while there is no clone:
# run `make clean-linux` before you change the version.
$(LINUX_DIR):
	@mkdir -p linux/kernel
	git clone --depth 1 --branch $(LINUX_VERSION) https://github.com/torvalds/linux.git $(LINUX_DIR)

# Build uncompressed Linux kernel (vmlinux) for the architecture of the build host.
# run.sh needs an x86-64 kernel. On another host, set ARCH=x86_64 and CROSS_COMPILE.
$(LINUX_VMLINUX): $(LINUX_DIR)
	@echo "Configuring Linux kernel..."
	cd $(LINUX_DIR) && make defconfig
	@echo "Disabling kernel compression..."
	cd $(LINUX_DIR) && ./scripts/config --disable CONFIG_KERNEL_GZIP
	cd $(LINUX_DIR) && ./scripts/config --disable CONFIG_KERNEL_BZIP2
	cd $(LINUX_DIR) && ./scripts/config --disable CONFIG_KERNEL_LZMA
	cd $(LINUX_DIR) && ./scripts/config --disable CONFIG_KERNEL_XZ
	cd $(LINUX_DIR) && ./scripts/config --disable CONFIG_KERNEL_LZO
	cd $(LINUX_DIR) && ./scripts/config --disable CONFIG_KERNEL_LZ4
	cd $(LINUX_DIR) && ./scripts/config --disable CONFIG_KERNEL_ZSTD
	cd $(LINUX_DIR) && ./scripts/config --enable CONFIG_KERNEL_UNCOMPRESSED
	cd $(LINUX_DIR) && make olddefconfig
	@echo "Building Linux kernel (this may take a while)..."
	cd $(LINUX_DIR) && make -j$(NPROC) vmlinux
	cp $(LINUX_DIR)/vmlinux $(LINUX_VMLINUX)
	@echo "Built $(LINUX_VMLINUX) ($$(stat -c%s $(LINUX_VMLINUX) 2>/dev/null || stat -f%z $(LINUX_VMLINUX)) bytes)"

# Convenience target to fetch and build Linux
linux: $(LINUX_VMLINUX)

# Build rax and boot a local x86-64 Linux kernel (RAX_KERNEL or linux/vmlinux)
# through the software emulator. The repository includes no vmlinux: run
# `make linux` first.
run-linux:
	./run.sh

# Clean the Cargo build output of the workspace and the microkernel. This keeps
# the Linux source, the guests/microkernel/microkernel-<arch>.bin images and the
# C API example binaries. Remove the last two with `make -C guests/microkernel clean`
# and `make -C capi clean`.
clean:
	cargo clean
	cd guests/microkernel && cargo clean
	rm -f guests/microkernel/microkernel.bin

# Remove the fetched Linux source and linux/vmlinux, including a kernel that you
# placed there yourself.
clean-linux:
	rm -rf linux/kernel/linux
	rm -f $(LINUX_VMLINUX)

# Show help
help:
	@echo "Rax Emulator - Available targets:"
	@echo ""
	@echo "  make build           - Build rax library and binaries (release mode)"
	@echo "  make build-debug     - Build rax library and binaries (debug mode)"
	@echo "  make pgo             - Build rax with profile-guided optimization for this host"
	@echo "  make bench           - Build and run the throughput benchmarks"
	@echo "  make test            - Run all tests of rax and the engine crates, with x86_64-suite"
	@echo "                         and ignored tests, but without rax-capi and the ASL parser."
	@echo "                         Tests skip when a guest image, device or tool is missing."
	@echo "  make tests           - Alias for 'make test'"
	@echo "  make test-quick      - Run tests without x86_64-suite and ignored tests (faster)"
	@echo "  make microkernel     - Build the microkernel for x86_64, aarch64, armv6 and armv5tej"
	@echo "  make microkernel-x86_64, microkernel-aarch64, microkernel-armv6"
	@echo "                       - Build the microkernel for one architecture"
	@echo "  make test-microkernel - Boot the microkernel on five machines and check the results"
	@echo "  make run-microkernel - Start the example runner. It does not run the current image,"
	@echo "                         so use 'make test-microkernel' instead."
	@echo "  make linux           - Fetch and build a Linux kernel for this host (linux/vmlinux)"
	@echo "  make run-linux       - Build rax and boot a local x86-64 kernel in the emulator"
	@echo "                         (RAX_KERNEL or linux/vmlinux). Run 'make linux' first."
	@echo "  make clean           - Clean Cargo build output. Linux source and microkernel images stay."
	@echo "  make clean-linux     - Remove the fetched Linux source and linux/vmlinux"
	@echo "  make help            - Show this help message"
	@echo ""
	@echo "Linux kernel options:"
	@echo "  LINUX_VERSION=v6.12  - Kernel version for the first fetch (default: v6.12)."
	@echo "                         Run 'make clean-linux' before you change it."
	@echo ""
	@echo "Examples:"
	@echo "  make build test      - Build rax and run the tests"
	@echo "  make test-microkernel - Quick check of the emulator (needs nightly Rust)"
	@echo "  make linux           - Fetch and build uncompressed Linux kernel"
	@echo "  make run-linux       - Boot the kernel that 'make linux' built on an x86-64 host"
	@echo "  make clean-linux && make linux LINUX_VERSION=v6.6 - Build another kernel version"
