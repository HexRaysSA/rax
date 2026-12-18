# Guest payloads

| Directory | Contents |
|---|---|
| [linux/aarch64](linux/aarch64/) | Image and initramfs for the [AArch64 boot example](../docs/getting-started/linux-guests.md) |
| [linux/armv6](linux/armv6/) | Linux Image, zImage, device trees and initramfs |
| [linux/x86_64](linux/x86_64/) | Linux Image and initramfs |
| [initrd](initrd/) | BusyBox filesystem tree and compressed archive used by the root launcher |
| [microkernel](microkernel/) | Independent Rust package for [five machine boots](../docs/development/microkernel.md) |

The Linux directories include their kernel configurations and symbol maps.
The images and BusyBox files come from the repository at commit
`2fb910cee`. Exact upstream build inputs are unknown. See the
[distribution notices](../THIRD_PARTY_NOTICES.md) before redistribution.

From the repository root, run `tools/build/build-busybox-initrd.sh OUTPUT`
to package the existing filesystem into a separate archive. Use
`make microkernel` to build the bare-metal images.
The root launcher still accepts `RAX_KERNEL` and `RAX_INITRD` overrides.
