"""Host-only checks for the guest build and terminal verifier."""
from pathlib import Path
import json
import re
import struct
import tempfile
import unittest
from unittest.mock import patch

from build import HERE, VERSIONS, acquire, digest, sources
from smoke import CLOCK_RECOVERY, KNOWN_WARNING, audit_console, response, verify_artifacts
from toolchain import check_elf


class CometTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    @staticmethod
    def header(flags, kind=2):
        header = bytearray(52)
        header[:7] = b"\x7fELF\x01\x01\x01"
        struct.pack_into("<HH", header, 16, kind, 164)
        struct.pack_into("<I", header, 36, flags)
        return header

    def test_exact_revision_and_machine(self):
        path = self.root / "guest"
        # arch/hexagon/include/asm/elf.h and llvm/BinaryFormat/ELF.h
        values = (3, 4, 5, 0x60, 0x62, 0x65, 0x66, 0x67, 0x68, 0x69)
        for v, value in zip(VERSIONS, values, strict=True):
            path.write_bytes(self.header(value))
            for requested in VERSIONS:
                if requested == v:
                    check_elf(path, requested)
                else:
                    with self.assertRaises(ValueError):
                        check_elf(path, requested)
        for offset in (0, 4, 5, 6, 16, 18, 19, 36, 39):
            wrong = self.header(0x68)
            wrong[offset] ^= 1
            path.write_bytes(wrong)
            with self.assertRaises(ValueError):
                check_elf(path, 68)
        path.write_bytes(self.header(0x68)[:51])
        with self.assertRaises(ValueError):
            check_elf(path, 68)

    def test_artifact_substitution(self):
        artifacts = {}
        for name in ("boot.bin", "busybox", "vmlinux"):
            file = self.root / name
            file.write_bytes(self.header(0x68) if name != "boot.bin" else b"raw")
            artifacts[name] = digest(file)
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({"isa": "v68", "artifacts": artifacts}))
        verify_artifacts(self.root, 68)
        with self.assertRaises(ValueError):
            verify_artifacts(self.root, 69)
        (self.root / "boot.bin").write_bytes(b"other")
        with self.assertRaises(ValueError):
            verify_artifacts(self.root, 68)

    def test_exact_pins_required_before_acquiring_any_sources(self):
        pins = (HERE / "sources.sha256").read_text()
        with patch("build.acquire") as download, patch("build.HERE", self.root):
            for wrong in (pins.replace("dfmul.S", "extra.S"), pins + pins,
                          "\n".join(line for line in pins.splitlines() if "divdi3.S" not in line),
                          pins + "0" * 64 + "  extra.S\n"):
                (self.root / "sources.sha256").write_text(wrong)
                with self.assertRaises(ValueError):
                    sources(self.root, [68], False)
                download.assert_not_called()
            (self.root / "sources.sha256").write_text(pins)
            verified = sources(self.root, [68], True)
            self.assertEqual(len(verified), 14)
            self.assertEqual({call.args[1] for call in download.call_args_list}, set(verified))

    def test_downloads_fail_closed(self):
        source = self.root / "source.tar"
        with patch("build.subprocess.run") as download:
            with self.assertRaises(FileNotFoundError):
                acquire(self.root, source.name, "unused", "0" * 64, True)
            download.assert_not_called()
            with self.assertRaises(ValueError):
                acquire(self.root, source.name, "unused", "0" * 64, False)
            self.assertEqual(list(self.root.iterdir()), [])
            source.write_bytes(b"cached")
            with self.assertRaises(ValueError):
                acquire(self.root, source.name, "unused", "0" * 64, False)
            self.assertEqual(source.read_bytes(), b"cached")
            acquire(self.root, source.name, "unused", digest(source), True)
            self.assertEqual(download.call_count, 1)

    def test_output_must_be_a_new_line_followed_by_a_prompt(self):
        for bad in ("# echo 63\n# ", "63", "63\n", "630\n# ", "163\n# ", "63\npanic\n# "):
            self.assertIsNone(re.search(response("63"), bad, re.M), bad)
        self.assertIsNotNone(re.search(response("63"), "# echo $((7 * 9))\n63\n# ", re.M))
        self.assertIsNone(re.search(response("6.12.0"), "6x12x0\n# ", re.M))

    def test_panic_or_unrecognized_warning_cannot_pass(self):
        known = f"WARNING: CPU: 0 PID: 0 at {KNOWN_WARNING}"
        for bad in ("Oops: failed", "Kernel panic", "job control turned off", "BUG: x",
                    known, "WARNING: unrelated\n" + CLOCK_RECOVERY):
            with self.assertRaises(RuntimeError):
                audit_console(bad)
        self.assertEqual(audit_console(known + "\n" + CLOCK_RECOVERY), [known])


if __name__ == "__main__":
    unittest.main()
