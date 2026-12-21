"""The verification path must never update a missing or stale ABI table."""

import unittest
from unittest.mock import patch

import gen_syscalls


class CheckTables(unittest.TestCase):
    def test_check_only_reads_outputs(self):
        for exists, data in [(False, b""), (True, b"stale\n"), (True, b"current\n")]:
            with self.subTest(exists=exists, data=data), patch("gen_syscalls.Path") as path:
                output = path.return_value
                output.is_file.return_value = exists
                output.read_bytes.return_value = data

                if data == b"current\n":
                    gen_syscalls.emit("table.rs", ["current"], "one row", check=True)
                else:
                    with self.assertRaisesRegex(SystemExit, "missing or stale"):
                        gen_syscalls.emit("table.rs", ["current"], "one row", check=True)

                output.parent.mkdir.assert_not_called()
                output.write_bytes.assert_not_called()


if __name__ == "__main__":
    unittest.main()
