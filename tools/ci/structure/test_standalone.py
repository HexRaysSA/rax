"""Regression tests for finding standalone engine packages."""

import unittest

from standalone import engine_dependencies, package_manifests


class StandaloneTests(unittest.TestCase):
    def test_only_path_imports_of_the_engine_are_selected(self):
        manifest = {
            "dependencies": {
                "rax": {"path": "../.."},
                "rax-core": "1.0",
                "serde": {"path": "../serde"},
            },
            "dev-dependencies": {"rax-isa-ebpf": {"path": "../../crates/isa/ebpf"}},
        }
        self.assertEqual(engine_dependencies(manifest), ["rax", "rax-isa-ebpf"])

    def test_only_packages_with_their_own_lockfile_are_standalone(self):
        tracked = [
            "Cargo.lock",
            "Cargo.toml",
            "capi/Cargo.toml",
            "docs/archived/Cargo.lock",
            "tools/parser/Cargo.lock",
            "tools/parser/Cargo.toml",
        ]
        self.assertEqual(list(package_manifests(tracked)), ["tools/parser/Cargo.toml"])


if __name__ == "__main__":
    unittest.main()
