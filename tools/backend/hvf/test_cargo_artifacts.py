"""Cargo output layouts used by the standalone HVF consumers."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "build"))
from cargo_artifacts import dependency_flags, library_dependency_flags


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

    def test_published_library_finds_both_cargo_layouts(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = Path(directory)
            library = profile / "librax_backend.rlib"
            hashed = profile / "build/serde/session/out"
            macro = profile / "build/serde_derive/session/out"
            script = profile / "build/serde/script/out"
            for path in [profile / "deps", hashed, macro, script]:
                path.mkdir(parents=True)
            (hashed / "libserde-1.rlib").touch()
            (macro / "libserde_derive-1.so").touch()
            (script / "private.rs").touch()

            self.assertEqual(
                library_dependency_flags(library),
                [
                    f"-Ldependency={profile}",
                    f"-Ldependency={hashed}",
                    f"-Ldependency={macro}",
                    f"-Ldependency={profile / 'deps'}",
                ],
            )
