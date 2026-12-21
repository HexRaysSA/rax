"""Cargo output layouts used by the standalone HVF consumers."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "build"))
from cargo_artifacts import dependency_flags


class CargoArtifactsTest(unittest.TestCase):
    def test_workspace_and_dependency_outputs_are_both_searchable(self):
        rows = [
            {"reason": "build-script-executed", "out_dir": "unrelated"},
            {
                "reason": "compiler-artifact",
                "filenames": [
                    "debug/librax.rlib",
                    "debug/build/rax/session/out/librax.rmeta",
                    "debug/deps/libserde.rlib",
                    "debug/deps/libserde.rmeta",
                ],
            },
        ]

        messages = b"\n".join(json.dumps(row).encode() for row in rows)
        self.assertEqual(
            dependency_flags(messages),
            [
                "-Ldependency=debug",
                "-Ldependency=debug/build/rax/session/out",
                "-Ldependency=debug/deps",
            ],
        )

    def test_empty_build_has_no_implicit_search_directory(self):
        with self.assertRaises(ValueError):
            dependency_flags(b'{"reason":"build-finished","success":true}')
