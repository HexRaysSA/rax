"""Invalid repositories that the layout and dependency checks must reject."""

import unittest

from check import dependency_errors, isolation_errors
from inventory import FRAGMENT, changed_ignores, missing_tests
from modules import Scan
import repository


def package(name, *dependencies, optional=(), dev=()):
    return {
        "name": name,
        "dependencies": [
            *({"name": target, "kind": None} for target in dependencies),
            *({"name": target, "kind": None, "optional": True} for target in optional),
            *({"name": target, "kind": "dev"} for target in dev),
        ],
    }


def stats(*, lines=10, size=100, overrides=0, fragment=False, oversized=False):
    return {
        "lines": lines,
        "bytes": size,
        "path_attributes": overrides,
        "fragment": fragment,
        "oversized": oversized,
    }


class DependencyTests(unittest.TestCase):
    def test_cpus_cannot_reach_each_other(self):
        packages = [package("rax-isa-arm", "rax-isa-riscv"), package("rax-isa-riscv")]
        self.assertEqual(
            list(isolation_errors(packages)),
            ["rax-isa-arm: reaches rax-isa-riscv"],
        )

    def test_smir_cannot_reach_a_cpu_through_a_model(self):
        packages = [
            package("rax-smir", "rax-model-arm"),
            package("rax-model-arm", "rax-isa-arm"),
            package("rax-isa-arm"),
        ]
        self.assertIn(
            "rax-smir: reaches rax-isa-arm",
            list(isolation_errors(packages)),
        )

    def test_personalities_cannot_reach_each_other(self):
        packages = [package("rax-user-darwin", "rax-user-linux"), package("rax-user-linux")]
        self.assertEqual(
            list(isolation_errors(packages)),
            ["rax-user-darwin: reaches rax-user-linux"],
        )

    def test_optional_edges_are_followed_and_dev_edges_are_not(self):
        packages = [
            package("rax-isa-arm", optional=["rax-smir"]),
            package("rax-isa-riscv"),
            package("rax-smir", optional=["rax-isa-hexagon"], dev=["rax-isa-riscv"]),
            package("rax-isa-hexagon"),
        ]
        self.assertEqual(
            list(isolation_errors(packages)),
            ["rax-isa-arm: reaches rax-isa-hexagon", "rax-smir: reaches rax-isa-hexagon"],
        )

    def test_table_matches_every_kind_of_edge(self):
        packages = [package("rax-a", "rax-b", dev=["rax-c"]), package("rax-b"), package("rax-c")]
        allowed = {"rax-a": {"required": ["rax-b"], "dev": ["rax-c"]}, "rax-b": {}, "rax-c": {}}
        self.assertEqual(list(dependency_errors(allowed, packages)), [])

        # A development edge must not cover a production dependency.
        packages[0] = package("rax-a", "rax-b", "rax-c", dev=["rax-c"])
        self.assertEqual(
            list(dependency_errors(allowed, packages)),
            ["rax-a: unreviewed required dependency on rax-c"],
        )

        packages[0] = package("rax-a", optional=["rax-b"], dev=["rax-c"])
        self.assertEqual(len(list(dependency_errors(allowed, packages))), 2)

    def test_unlisted_members_and_host_specific_edges_fail(self):
        packages = [package("rax-a", "rax-b"), package("rax-b")]
        packages[0]["dependencies"][0]["target"] = "cfg(unix)"
        errors = list(dependency_errors({"rax-a": {"required": ["rax-b"]}}, packages))
        self.assertEqual(
            errors,
            [
                "rax-b: dependency table and workspace members differ",
                "rax-a: rax-b must not depend on the host platform",
            ],
        )


class RegisterTests(unittest.TestCase):
    def register(self, lines, size=100):
        return {
            "oversized": [{"owner": "o", "reason": "r", "files": [["big.rs", lines, size]]}],
        }

    def test_growth_shrinkage_and_new_debt_fail(self):
        measured = {"big.rs": stats(lines=2100, oversized=True)}
        self.assertEqual(list(repository.register_errors(self.register(2100), measured)), [])
        for recorded in (2099, 2101):
            with self.subTest(recorded=recorded):
                errors = list(repository.register_errors(self.register(recorded), measured))
                self.assertEqual(len(errors), 1)

        measured["new.rs"] = stats(lines=2000, oversized=True)
        errors = list(repository.register_errors(self.register(2100), measured))
        self.assertEqual(errors, ["new.rs: new oversized source [2000, 100]"])

    def test_stale_entries_fail(self):
        errors = list(repository.register_errors(self.register(2100), {}))
        self.assertEqual(errors, ["big.rs: remove the stale oversized entry"])

    def test_numbered_fragments_and_overrides_need_entries(self):
        measured = {"part2.rs": stats(fragment=True, overrides=1)}
        errors = list(repository.register_errors({}, measured))
        self.assertEqual(
            errors,
            ["part2.rs: new path_overrides source [1]", "part2.rs: new fragments source []"],
        )

    def test_generated_sources_need_a_matching_generator(self):
        register = {"generated": [{"path": "src/t.rs", "generator": "tools/gen.py"}]}
        headers = {"src/t.rs": "tools/gen.py"}
        files = {"src/t.rs", "tools/gen.py"}
        self.assertEqual(list(repository.generated_errors(register, headers, files)), [])
        self.assertEqual(len(list(repository.generated_errors(register, headers, set()))), 1)
        self.assertEqual(len(list(repository.generated_errors(register, {}, files))), 1)
        self.assertEqual(len(list(repository.generated_errors({}, headers, files))), 1)


class LayoutTests(unittest.TestCase):
    def test_unexpected_root_entries_fail(self):
        files = ["Cargo.toml", "src/lib.rs", "notes.md", "microkernel/main.rs"]
        self.assertEqual(
            list(repository.root_errors(files)),
            [
                "microkernel/: unexpected entry at the repository root",
                "notes.md: unexpected entry at the repository root",
            ],
        )

    def test_modules_with_children_use_mod_rs(self):
        files = [
            "crates/a/src/lib.rs",
            "crates/a/src/cpu.rs",
            "crates/a/src/cpu/tests/state.rs",
            "crates/a/src/memory/mod.rs",
            "crates/a/src/notes.rs",
            "crates/a/src/notes/README.md",
            "tests/suites/cpu.rs",
            "tests/suites/cpu/state.rs",
        ]
        self.assertEqual(
            list(repository.module_errors(files)),
            ["crates/a/src/cpu.rs: a module with children belongs in crates/a/src/cpu/mod.rs"],
        )

    def test_repeated_prefixes_beside_a_directory_fail(self):
        files = [
            "capi/src/jit/mod.rs",
            "capi/src/jit_cache.rs",
            "capi/src/jit_entry_tests.rs",
            # These share a prefix with each other, not with a directory.
            "capi/src/apx_adx.rs",
            "capi/src/apx_ccmp.rs",
            "capi/src/apx_push.rs",
        ]
        self.assertEqual(list(repository.module_errors(files)), [])
        self.assertEqual(
            list(repository.module_errors([*files, "capi/src/jit_verify.rs"])),
            ["capi/src/jit/: 3 files beside it repeat its name, first capi/src/jit_cache.rs"],
        )

    def test_broken_links_fail_only_in_maintained_documents(self):
        documents = {
            "docs/guide.md": "[a](gone.md) [b](../src/) [c](#here) [d](https://x.y/z)",
            "docs/specifications/isa.md": "[a](gone.md)",
            "docs/report-2026-10-15.md": "[a](gone.md)",
            "docs/example.md": "```\n[a](gone.md)\n```",
        }
        files = [*documents, "src/lib.rs"]
        self.assertEqual(
            list(repository.link_errors(documents.__getitem__, files)),
            ["docs/guide.md: broken link to gone.md"],
        )

    def test_obsolete_code_paths_fail_only_in_maintained_documents(self):
        documents = {
            "docs/guide.md": "`crates/a/src/gone.rs` `crates/a/src/` `crates/a/src/{x,y}.rs`",
            "crates/a/README.md": "`src/gone.rs` `tools/gone.py`",
            "docs/report-2026-10-15.md": "`crates/a/src/gone.rs`",
            repository.MIGRATION_RECORD: "`crates/a/src/gone.rs`",
        }
        files = [*documents, "crates/a/src/lib.rs"]
        self.assertEqual(
            list(repository.link_errors(documents.__getitem__, files)),
            [
                "crates/a/README.md: obsolete path tools/gone.py",
                "docs/guide.md: obsolete path crates/a/src/gone.rs",
            ],
        )

    def test_former_root_paths_fail_inside_commands(self):
        command = "```sh\nrax --kernel linux-aarch64/Image \\\n    --initrd ./initrd.cpio.gz\n```"
        current = (
            "```sh\nrax --kernel guests/linux/aarch64/Image --initrd=guests/initrd/initrd.cpio.gz\n"
            "codesign --entitlements tools/build/macos/rax.entitlements rax\nscripts/config\n```"
        )
        documents = {
            "docs/guide.md": f"{command}\n`rax.entitlements`",
            "docs/current.md": current,
            "guests/README.md": "[microkernel](microkernel/)",
            "docs/report-2026-10-15.md": command,
            "docs/architecture/user-mode/windows-crt-exit.md": command,
            repository.MIGRATION_RECORD: command,
        }
        files = [*documents, "guests/microkernel/build.sh"]
        self.assertEqual(
            list(repository.link_errors(documents.__getitem__, files)),
            [
                "docs/guide.md: obsolete path initrd.cpio.gz",
                "docs/guide.md: obsolete path linux-aarch64/Image",
                "docs/guide.md: obsolete path rax.entitlements",
            ],
        )

    def test_scripts_name_existing_engine_sources(self):
        scripts = {
            "tools/vm/oracle.py": (
                "['crates/a/src/lib.rs', 'crates/a/src/gone.rs', '/tmp/crates/a/src/x.rs']\n"
                "f'crates/a/src/{name}.rs', 'crates/a/src/*.rs', 'crates/a/src/'"
            ),
            "tools/vm/test_oracle.py": "'crates/a/src/gone.rs'",
            "tools/user/gen.rb": "'capi/src/gone.rs'",
            "tests/support/run.py": "'crates/a/src/gone.rs'",
        }
        files = [*scripts, "crates/a/src/lib.rs"]
        self.assertEqual(
            list(repository.script_errors(scripts.__getitem__, files)),
            [
                "tools/user/gen.rb: missing source capi/src/gone.rs",
                "tools/vm/oracle.py: missing source crates/a/src/gone.rs",
            ],
        )

    def test_manifests_keep_sources_and_notices(self):
        engine = {"name": "rax-core", "license": "MIT", "repository": "r", "description": "d"}
        manifests = {"rax-core": {"include": ["/src/**/*.rs", "/Cargo.toml"]}}
        self.assertEqual(
            list(repository.packaging_errors([{**engine, "publish": []}], manifests)), []
        )
        errors = list(
            repository.packaging_errors([{**engine, "license": None, "publish": None}], manifests)
        )
        self.assertEqual(len(errors), 2)

        capi = {**engine, "name": "rax-capi"}
        errors = list(repository.packaging_errors([capi], {"rax-capi": manifests["rax-core"]}))
        self.assertIn("rax-capi: package omits /THIRD_PARTY_NOTICES.md", errors)


class ReachabilityTests(unittest.TestCase):
    sources = {
        "src/lib.rs": """
            // mod commented;
            const TEXT: &str = "mod quoted; {";
            mod a;
            mod inline { mod nested; #[test] fn direct() {} }
            #[path = "elsewhere/c.rs"]
            #[cfg(unix)]
            mod c;
        """,
        "src/a.rs": "fn body() { if true {} }\nmod tests;",
        "src/a/tests.rs": "#[test]\n#[ignore]\nfn from_a_file() {}",
        "src/inline/nested.rs": "include!(\"data.inc.rs\");",
        "src/inline/data.inc.rs": "",
        "src/elsewhere/c.rs": "",
    }

    def scan(self):
        scan = Scan(self.sources.__getitem__, self.sources)
        scan.target("rax", "src/lib.rs", library=True)
        return scan

    def test_declarations_reach_every_layout(self):
        scan = self.scan()
        self.assertEqual(scan.reached, set(self.sources))
        self.assertEqual(scan.tests, {"rax": {"a::tests::from_a_file", "inline::direct"}})

    def test_undeclared_targets_and_modules_fail(self):
        files = [*self.sources, "tests/suites/new/main.rs", "src/orphan.rs"]
        self.assertEqual(
            list(repository.reachability_errors({}, files, self.scan().reached)),
            [
                "src/orphan.rs: no Cargo target compiles this source",
                "tests/suites/new/main.rs: no Cargo target compiles this source",
            ],
        )

    def test_registered_groups_must_keep_their_count(self):
        register = {"unreachable": [{"prefix": "tests/old/", "files": 2}]}
        errors = list(repository.reachability_errors(register, ["tests/old/a.rs"], set()))
        self.assertEqual(errors, ["tests/old/: records 2 unreachable files, found 1"])


class InventoryTests(unittest.TestCase):
    def test_generic_and_numbered_names_are_fragments(self):
        for name in ("misc.rs", "extra.rs", "extra2.rs", "vector_extra.rs", "part_3/mod.rs"):
            with self.subTest(name=name):
                self.assertTrue(FRAGMENT.search(f"crates/a/src/{name}"))
        for name in ("chunk_extract.rs", "extract/mod.rs", "partial.rs"):
            with self.subTest(name=name):
                self.assertFalse(FRAGMENT.search(f"crates/a/src/{name}"))

    def test_moved_tests_match_by_name_and_count(self):
        before = {"./lib/rax": {"all": ["old::a: test", "old::same: test", "x::same: test"]}}
        after = {
            "core/lib/rax_core": {"all": ["new::a: test", "y::same: test"]},
            "vm/lib/rax_vm": {"all": ["z::same: test"]},
        }
        self.assertEqual(list(missing_tests(before, after, {})), [])

        after["vm/lib/rax_vm"]["all"] = ["z::renamed: test"]
        self.assertEqual(list(missing_tests(before, after, {})), [("same", 1)])
        self.assertEqual(list(missing_tests(before, after, {"same": "renamed"})), [])
        self.assertEqual(list(missing_tests(before, after, {"same": "gone"})), [("same", 1)])

    def test_consolidated_tests_must_still_run_once(self):
        before = {"lib": {"all": ["a::same: test"]}, "bin": {"all": ["b::same: test"]}}
        after = {"lib": {"all": ["a::same: test"]}}
        self.assertEqual(list(missing_tests(before, after, {}, {"same"})), [])
        after["lib"]["all"] = []
        self.assertEqual(list(missing_tests(before, after, {}, {"same"})), [("same", 2)])

    def test_ignored_status_must_not_change(self):
        before = {"lib": {"all": ["a::slow: test", "a::fast: test"], "ignored": ["a::slow: test"]}}
        after = {
            "core": {"all": ["b::slow: test"], "ignored": ["b::slow: test"]},
            # A new ignored test may reuse the name of a moved one.
            "vm": {"all": ["b::fast: test", "c::fast: test"], "ignored": ["c::fast: test"]},
        }
        self.assertEqual(list(changed_ignores(before, after)), [])

        after["vm"] = {"all": ["b::fast: test"], "ignored": ["b::fast: test"]}
        after["core"]["ignored"] = []
        self.assertEqual(
            list(changed_ignores(before, after)),
            [("fast", 1, "now ignored"), ("slow", 1, "no longer ignored")],
        )

        # A missing test has no counterpart to compare.
        self.assertEqual(list(changed_ignores(before, {})), [])


class FilterTests(unittest.TestCase):
    tests = {"rax": {"vm::a"}, "rax-vm": {"runtime::tests::execution::b"}, "rax-capi": {"c"}}

    def errors(self, command):
        commands = {"ci.yml": repository.test_commands(f"        run: {command}\n")}
        return list(repository.filter_errors(commands, self.tests, ["rax", "rax-vm"]))

    def test_filters_must_select_a_test_in_the_named_package(self):
        selected = "cargo test --locked -p rax-vm --lib runtime:: -- --exact"
        self.assertEqual(self.errors(selected), [])
        self.assertEqual(
            self.errors("cargo test --locked -p rax --lib runtime::"),
            ["ci.yml: `runtime::` selects no library test in rax"],
        )

    def test_plain_commands_search_the_default_members(self):
        self.assertEqual(self.errors("cargo test --lib runtime::"), [])
        self.assertEqual(len(self.errors("cargo test --lib vm::runtime::")), 1)
        excluded = "cargo test --workspace --exclude rax-vm --lib runtime::"
        self.assertEqual(len(self.errors(excluded)), 1)

    def test_continued_lines_and_manifest_selection_are_followed(self):
        command = "cargo test --manifest-path capi/Cargo.toml \\\n            missing \\\n -- --exact"
        self.assertEqual(
            self.errors(command), ["ci.yml: `missing` selects no library test in rax-capi"]
        )

    def test_shell_variables_and_other_targets_are_out_of_scope(self):
        self.assertEqual(self.errors('cargo test -p rax-vm --lib "$case_name" -- --exact'), [])
        self.assertEqual(self.errors("cargo test --test arm missing"), [])

    def test_toolchain_commands_are_checked(self):
        command = "cargo +nightly test -Z build-std --lib"
        self.assertEqual(self.errors(f"{command} runtime::"), [])
        self.assertEqual(
            self.errors(f"{command} missing::"),
            ["ci.yml: `missing::` selects no library test in the default members"],
        )

    def test_harness_filters_are_checked(self):
        harness = "--exact --skip gone --test-threads 1 --format=terse"
        self.assertEqual(self.errors(f"cargo test --lib -- runtime:: {harness}"), [])
        self.assertEqual(
            self.errors(f"cargo test --lib -- runtime:: missing:: {harness} | tee log"),
            ["ci.yml: `missing::` selects no library test in the default members"],
        )

    def test_embedding_targets_are_checked(self):
        targets = (
            ("--test", "user_windows_memory"),
            ("-p", "rax-vm", "--lib", "runtime::"),
            ("--lib", "vm::"),
            ("--lib", "runtime::"),
        )
        commands = {repository.EMBEDDING: repository.embedding_commands(targets)}
        self.assertEqual(
            list(repository.filter_errors(commands, self.tests, ["rax", "rax-vm"])),
            [f"{repository.EMBEDDING}: `runtime::` selects no library test in rax"],
        )


class TargetTests(unittest.TestCase):
    targets = {"boot": [], "fuzz": ["suite"], "jit": ["guest"], "tooling": []}
    features = {"default": ["guest"], "guest": [], "suite": []}

    def run_by(self, workflow, extra=()):
        workflows = {"ci.yml": workflow}
        commands = {"ci.yml": repository.test_commands(workflow), "extra": extra}
        return repository.run_targets(
            self.targets, self.features, workflows, commands, ["rax", "rax-vm"]
        )

    def test_names_come_from_commands_variables_and_matrices(self):
        workflow = (
            '  SUITES: "--test boot"\n'
            "        test: [jit, fuzz]\n"
            "      - name: cargo test --test tooling\n"
            "        # cargo test --test tooling\n"
            "        run: cargo test --test ${{ matrix.test }} -- --test-threads=1\n"
            "        run: cargo build --test tooling\n"
            "        run: cargo test --test tooling --no-run\n"
        )
        self.assertEqual(self.run_by(workflow), {"boot", "fuzz", "jit"})
        self.assertEqual(self.run_by("", [["-p", "rax", "--test", "tooling"]]), {"tooling"})

    def test_broad_selections_run_targets_with_enabled_features(self):
        defaults = {"boot", "jit", "tooling"}
        for arguments in ("--locked", "-p rax", "--workspace -- --skip slow"):
            with self.subTest(arguments=arguments):
                self.assertEqual(self.run_by(f"run: cargo test {arguments}\n"), defaults)

        minimal = "run: cargo test -p rax --no-default-features --features suite\n"
        self.assertEqual(self.run_by(minimal), {"boot", "fuzz", "tooling"})

    def test_narrow_selections_run_no_other_target(self):
        for command in (
            "cargo test --lib",
            "cargo test --locked boot",
            "cargo test -p rax-vm",
            "cargo test --workspace --exclude rax",
            "cargo test --manifest-path tools/parser/Cargo.toml",
            "cargo test --no-run",
            "suite=(cargo test --locked",
        ):
            with self.subTest(command=command):
                self.assertEqual(self.run_by(f"run: {command}\n"), set())

    def test_unowned_and_stale_targets_fail(self):
        manual = {"tooling": "reason", "boot": "reason", "gone": "reason"}
        self.assertEqual(
            list(repository.target_errors(self.targets, {"boot", "jit"}, manual)),
            [
                "fuzz: no workflow or CI script runs this test target",
                "boot: CI runs this target, remove it from MANUAL_TARGETS",
                "gone: MANUAL_TARGETS names an unknown test target",
            ],
        )


class PathFilterTests(unittest.TestCase):
    files = ["Cargo.toml", "crates/a/src/lib.rs", "src/lib.rs", "tests/support/ebpf_run.rs"]

    def errors(self, *patterns):
        items = "".join(f"      # Comment\n      - {pattern}\n" for pattern in patterns)
        workflow = f"on:\n  push:\n    paths:\n{items}    branches: [master]\njobs:\n"
        return list(repository.path_filter_errors({"ci.yml": workflow}, self.files))

    def test_every_pattern_must_match_a_tracked_file(self):
        self.assertEqual(
            self.errors("Cargo.toml", "'crates/**'", '"tests/support/ebpf_*.rs"', "**/lib.rs"), []
        )
        self.assertEqual(
            self.errors("Cargo.toml", "'src/vm/**'", "crates/*.rs"),
            [
                "ci.yml: path filter `crates/*.rs` matches no tracked file",
                "ci.yml: path filter `src/vm/**` matches no tracked file",
            ],
        )

    def test_root_sources_need_the_engine_crates(self):
        self.assertEqual(self.errors("src/**", "crates/**"), [])
        self.assertEqual(
            self.errors("src/**", "crates/a/**"),
            ["ci.yml: a path filter on `src/**` must also name `crates/**`"],
        )


if __name__ == "__main__":
    unittest.main()
