"""Invalid repositories that the layout and dependency checks must reject."""

import os
import tempfile
import unittest

from check import dependency_errors, isolation_errors, present
from inventory import (
    FRAGMENT,
    changed_ignores,
    classify,
    included_sources,
    is_measured,
    missing_tests,
    numbered_siblings,
    scan_blob,
)
from modules import Scan
import repository
from test_workflows import workflow
from workflows import selection, test_commands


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

    def test_generated_corpora_need_a_manifest_entry(self):
        manifest = {
            "corpora": {
                "arm": {"outputs": "tests/generated/arm/{a32,helpers.rs}"},
                "sweep": {"output": "tests/generated/sweep.rs"},
            }
        }
        files = [
            "tests/generated/README.md",
            "tests/generated/manifest.toml",
            "tests/generated/arm/a32/branch/mod.rs",
            "tests/generated/arm/helpers.rs",
            "tests/generated/sweep.rs",
        ]
        self.assertEqual(list(repository.manifest_errors(manifest, files)), [])

        # An included table needs no `.rs` suffix, and `a32` is not a name prefix.
        added = ["tests/generated/arm/a32_extra.rs", "tests/generated/table.inc"]
        self.assertEqual(
            list(repository.manifest_errors(manifest, [*files, *added])),
            [f"{path}: tests/generated/manifest.toml has no entry for it" for path in added],
        )
        self.assertEqual(
            list(repository.manifest_errors(manifest, files[:-2])),
            [
                "tests/generated/manifest.toml: tests/generated/arm/helpers.rs matches no file",
                "tests/generated/manifest.toml: tests/generated/sweep.rs matches no file",
            ],
        )

    def test_engine_sources_only_include_generated_tables(self):
        sources = {
            "crates/a/src/lib.rs": (
                'include!("table.rs");\ninclude!("rest.rs");\n// include!("noted.rs");\n'
                'include!(concat!(env!("OUT_DIR"), "/built.rs"));\n'
                'const TEXT: &str = include_str!("notes.txt");\n'
            ),
            "src/lib.rs": 'include!("../tests/generated/sweep.rs");',
            "tests/suites/a.rs": 'include!("shared.rs");',
        }
        register = {"generated": [{"path": "crates/a/src/table.rs", "generator": "tools/gen.py"}]}
        scan = Scan(sources.__getitem__, sources)
        for path in sources:
            scan.target("a", path)
        self.assertEqual(
            list(repository.include_errors(register, scan.items)),
            [
                "crates/a/src/lib.rs: make crates/a/src/rest.rs a module, "
                "only registered generated sources may be included",
                "crates/a/src/lib.rs: include! names no literal file",
            ],
        )

    def test_generated_headers_name_the_command_that_writes_a_source(self):
        sources = {
            "crates/a/src/t.rs": "// Generated by tools/gen.py.\n",
            "tools/a/table.rs": "//! Rows.\n//!\n//! Two\n//! lines.\n//!\n"
            "//! Generated by `python3 tools/gen.py`. Do not edit.\n",
            # A corpus reader, an output template and a generated test corpus.
            "crates/a/src/oracle.rs": "//! Reads cases generated by `tools/gen.py`.\n",
            "tools/a/writer.rs": '//! Writer.\nconst HEADER: &str = "Generated by tools/gen.py";\n',
            "tests/generated/arm/t.rs": "// Generated by tools/gen.py.\n",
        }
        self.assertEqual(
            repository.generated_headers(sources.__getitem__, sources),
            {"crates/a/src/t.rs": "tools/gen.py", "tools/a/table.rs": "tools/gen.py"},
        )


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

    def test_links_to_directories_are_root_entries(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "guests/linux"))
            os.symlink("guests/linux", os.path.join(root, "linux-x86_64"))
            os.symlink("gone", os.path.join(root, "broken"))
            tracked = present(root, ["linux-x86_64", "broken", "deleted.md"])
        self.assertEqual(tracked, ["linux-x86_64", "broken"])
        self.assertEqual(len(list(repository.root_errors(tracked))), 2)

    def test_modules_with_children_use_mod_rs(self):
        files = [
            "crates/a/src/lib.rs",
            "crates/a/src/cpu.rs",
            "crates/a/src/cpu/tests/state.rs",
            "crates/a/src/memory/mod.rs",
            "crates/a/src/notes.rs",
            "crates/a/src/notes/README.md",
            "examples/demo.rs",
            "examples/demo/state.rs",
        ]
        self.assertEqual(
            list(repository.module_errors(files)),
            ["crates/a/src/cpu.rs: a module with children belongs in crates/a/src/cpu/mod.rs"],
        )

    def test_only_target_roots_sit_beside_their_modules_in_tests(self):
        files = [
            "tests/suites/cpu.rs",
            "tests/suites/cpu/state.rs",
            "tests/suites/cpu/state/flags.rs",
        ]
        nested = (
            "tests/suites/cpu/state.rs: a module with children belongs in "
            "tests/suites/cpu/state/mod.rs"
        )
        self.assertEqual(list(repository.module_errors(files, {"tests/suites/cpu.rs"})), [nested])
        self.assertEqual(
            list(repository.module_errors(files)),
            ["tests/suites/cpu.rs: a module with children belongs in tests/suites/cpu/mod.rs", nested],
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

    def test_large_groups_need_the_directory_they_simulate(self):
        group = [f"crates/a/src/cpu_jit_{index:02}.rs" for index in range(repository.GROUP_LIMIT)]
        files = ["crates/a/src/cpu.rs", "crates/a/src/lib.rs", *group]
        self.assertEqual(list(repository.module_errors(files[:-1])), [])
        # The shorter prefix `cpu` names the same files once more.
        self.assertEqual(
            list(repository.module_errors(files)),
            [
                f"crates/a/src/cpu_jit_*.rs: {len(group)} files belong in "
                "crates/a/src/cpu_jit/, first crates/a/src/cpu_jit_00.rs"
            ],
        )

        # Suites may group files by prefix, and standalone tools keep their own layout.
        for directory in ("tests/suites", "tools/demo/src"):
            outside = [path.replace("crates/a/src", directory) for path in files]
            self.assertEqual(list(repository.module_errors(outside)), [])

    def test_broken_links_fail_only_in_maintained_documents(self):
        documents = {
            "docs/guide.md": "[a](gone.md) [b](../src/) [c](#here) [d](https://x.y/z)",
            "docs/architecture/arm/README.md": "[a](gone.md)",
            "docs/development/testing/README.md": "[a](gone.md)",
            "docs/specifications/isa.md": "[a](gone.md)",
            "docs/development/testing/report-2026-10-15.md": "[a](gone.md)",
            "docs/example.md": "```\n[a](gone.md)\n```",
        }
        files = [*documents, "src/lib.rs"]
        self.assertEqual(
            list(repository.link_errors(documents.__getitem__, files)),
            [
                "docs/architecture/arm/README.md: broken link to gone.md",
                "docs/development/testing/README.md: broken link to gone.md",
                "docs/guide.md: broken link to gone.md",
            ],
        )

    def test_reference_pages_have_to_need_their_exemption(self):
        documents = {
            "docs/development/emulation/qemu.md": "`tests/gone.c`",
            "docs/development/emulation/README.md": "`tests/gone.c`",
            "docs/development/emulation/repaired.md": "[a](qemu.md)",
        }
        pages = ["qemu.md", "repaired.md", "removed.md"]
        pages = [f"docs/development/emulation/{name}" for name in pages]
        self.assertEqual(
            list(repository.link_errors(documents.__getitem__, documents, pages)),
            [
                "docs/development/emulation/README.md: obsolete path tests/gone.c",
                "docs/development/emulation/removed.md: remove the stale REFERENCE_PAGES entry",
                "docs/development/emulation/repaired.md: remove the stale REFERENCE_PAGES entry",
            ],
        )

    def test_obsolete_code_paths_fail_only_in_maintained_documents(self):
        documents = {
            "docs/guide.md": "`crates/a/src/gone.rs` `crates/a/src/` `crates/{name}/src/`",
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

    def test_every_alternative_of_a_path_must_exist(self):
        documents = {
            "docs/guide.md": "`crates/{a,gone}/src/` `crates/a/src/{x, y,z{1,2}}.rs`",
        }
        files = [*documents, "crates/a/src/x.rs", "crates/a/src/z1.rs"]
        self.assertEqual(
            list(repository.link_errors(documents.__getitem__, files)),
            [
                "docs/guide.md: obsolete path crates/a/src/y.rs",
                "docs/guide.md: obsolete path crates/a/src/z2.rs",
                "docs/guide.md: obsolete path crates/gone/src/",
            ],
        )

    def test_root_sources_are_checked_where_no_directory_shares_their_name(self):
        named = "`src/lib.rs` `src/gone.rs` `tests/gone/`"
        documents = {
            "AGENTS.md": named,
            "docs/guide.md": named,
            "tests/README.md": named,
            # Its own `src/` hides the one at the root, its missing `tests/` does not.
            "crates/a/docs/guide.md": named,
        }
        files = [*documents, "src/lib.rs", "crates/a/src/lib.rs"]
        self.assertEqual(
            list(repository.link_errors(documents.__getitem__, files)),
            [
                "AGENTS.md: obsolete path src/gone.rs",
                "AGENTS.md: obsolete path tests/gone/",
                "crates/a/docs/guide.md: obsolete path tests/gone/",
                "docs/guide.md: obsolete path src/gone.rs",
                "docs/guide.md: obsolete path tests/gone/",
                "tests/README.md: obsolete path src/gone.rs",
                "tests/README.md: obsolete path tests/gone/",
            ],
        )

    def test_dated_records_may_name_the_root_sources_of_their_commit(self):
        record = "docs/architecture/user-mode/windows-crt-exit.md"
        named = "`src/user/{gone,lost}.rs` `tests/gone.rs` `crates/gone/src/`"
        documents = {record: named, "docs/architecture/user-mode/windows-crt.md": "`src/gone.rs`"}
        self.assertEqual(
            list(repository.link_errors(documents.__getitem__, documents)),
            [
                f"{record}: obsolete path crates/gone/src/",
                "docs/architecture/user-mode/windows-crt.md: obsolete path src/gone.rs",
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
        self.assertEqual(scan.libraries, {"rax": {"a::tests::from_a_file", "inline::direct"}})

    def test_conditional_paths_reach_every_alternative(self):
        for attributes, reached in (
            ('#[cfg_attr(all(), path = "x/b.rs")]', {"src/b.rs", "src/x/b.rs"}),
            ('#[cfg(unix)] #[path = "x/b.rs"]', {"src/x/b.rs"}),
            ('#[path = "x/b.rs"] #[cfg(unix)]\npub(crate)', {"src/x/b.rs"}),
            (
                '#[cfg_attr(unix, path = "x/b.rs")]\n#[cfg_attr(windows, path = "y/b.rs")]',
                {"src/b.rs", "src/x/b.rs", "src/y/b.rs"},
            ),
            ('/* #[path = "x/b.rs"] */', {"src/b.rs"}),
        ):
            with self.subTest(attributes=attributes):
                sources = {"src/lib.rs": f"{attributes} mod b;"}
                sources |= {path: "" for path in ("src/b.rs", "src/x/b.rs", "src/y/b.rs")}
                scan = Scan(sources.__getitem__, sources)
                scan.target("rax", "src/lib.rs", library=True)
                self.assertEqual(scan.reached - {"src/lib.rs"}, reached)

    def test_targets_that_share_a_source_each_own_its_tests(self):
        sources = {
            "src/lib.rs": '#[path = "../tests/support/shared.rs"]\nmod shared;',
            "tests/suites/a.rs": (
                '#[path = "../support/shared.rs"]\nmod first;\n#[test] fn own() {}'
            ),
            "tests/suites/b.rs": 'mod outer { include!("../support/shared.rs"); }',
            "tests/support/shared.rs": "#[test]\nfn common() {}",
        }
        scan = Scan(sources.__getitem__, sources)
        scan.target("rax", "src/lib.rs", library=True)
        scan.target("rax", "tests/suites/a.rs", test="a")
        scan.target("rax", "tests/suites/b.rs", test="b")
        self.assertEqual(scan.reached, set(sources))
        self.assertEqual(scan.libraries, {"rax": {"shared::common"}})
        self.assertEqual(
            scan.integration,
            {("rax", "a"): {"first::common", "own"}, ("rax", "b"): {"outer::common"}},
        )

    def test_undeclared_targets_and_modules_fail(self):
        files = [*self.sources, "tests/suites/new/main.rs", "src/orphan.rs"]
        self.assertEqual(
            list(repository.reachability_errors({}, files, self.scan().reached)),
            [
                "src/orphan.rs: no Cargo target compiles this source",
                "tests/suites/new/main.rs: no Cargo target compiles this source",
            ],
        )

    def test_registered_groups_must_keep_their_files(self):
        files = ["tests/old/a.rs", "tests/old/b.rs"]
        digest = repository.path_digest(files)
        group = {
            "prefix": "tests/old/", "files": 2, "digest": digest, "owner": "o", "reason": "r",
        }

        def errors(files, **changes):
            register = {"unreachable": [{**group, **changes}]}
            return list(repository.reachability_errors(register, files, set()))

        self.assertEqual(errors(files), [])
        self.assertEqual(errors(files[::-1]), [])

        # A new undeclared source must not take the place of a deleted one.
        replaced = ["tests/old/a.rs", "tests/old/c.rs"]
        for current in (files[:1], replaced):
            with self.subTest(files=current):
                found = f"files = {len(current)}, digest = \"{repository.path_digest(current)}\""
                self.assertEqual(
                    errors(current),
                    [f"tests/old/: the unreachable sources changed, they are {found}"],
                )

        for field in ("owner", "reason"):
            with self.subTest(field=field):
                self.assertEqual(
                    errors(files, **{field: ""}),
                    ["unreachable: every entry needs an owner and a reason"],
                )


class InventoryTests(unittest.TestCase):
    def test_generic_and_numbered_names_are_fragments(self):
        for name in (
            "chunk1.rs", "chunk_1.rs", "extra.rs", "extra2.rs", "extras.rs", "misc.rs",
            "miscellaneous.rs", "miscellaneous/nop.rs", "part_3/mod.rs", "parts_1.rs",
            "section_2.rs", "split_1.rs", "vector_extra.rs",
        ):
            with self.subTest(name=name):
                self.assertTrue(FRAGMENT.search(f"crates/a/src/{name}"))
        for name in (
            "chunk_extract.rs", "cp15.rs", "extract/mod.rs", "partial.rs", "section.rs",
            "sections/mod.rs", "split.rs", "sse4.rs", "x87_stack.rs",
        ):
            with self.subTest(name=name):
                self.assertFalse(FRAGMENT.search(f"crates/a/src/{name}"))

    def test_siblings_with_a_number_each_are_fragments(self):
        for names in (
            ("ops_1.rs", "ops_2.rs"),
            ("ops_1/mod.rs", "ops_3.rs"),
            ("ops_07.rs", "ops_8.rs"),
            ("tests/mod.rs", "tests_2/mod.rs"),
            ("ops.rs", "ops_2.rs"),
        ):
            with self.subTest(names=names):
                paths = [f"crates/a/src/{name}" for name in names]
                numbered = numbered_siblings(paths)
                self.assertTrue(classify(paths[1], scan_blob(b""), numbered)["fragment"])

        for names in (
            # Register and vector widths, instruction set names and Windows builds.
            ("load_8.rs", "load_16.rs", "load_32.rs", "load_64.rs"),
            ("lane.rs", "lane_128.rs", "lane_256.rs"),
            ("x86.rs", "x86_64/mod.rs"),
            ("sse3.rs", "sse4.rs"),
            ("cp14.rs", "cp15.rs"),
            ("x87_fild.rs", "x87_fist.rs"),
            ("profile_26200.rs", "profile_29704.rs"),
            # One number without a sibling, or siblings in other directories.
            ("ops_1.rs", "names_2.rs"),
            ("a/ops_1.rs", "b/ops_2.rs"),
        ):
            with self.subTest(names=names):
                paths = [f"crates/a/src/{name}" for name in names]
                numbered = numbered_siblings(paths)
                for path in paths:
                    self.assertFalse(classify(path, scan_blob(b""), numbered)["fragment"])

    def test_included_sources_are_measured_whatever_their_suffix(self):
        blob = scan_blob(
            b'include!("table.inc");\n    core::include!(\n    "../shared/rest.rs"\n);\n'
            b'// include!("noted.inc");\nconst T: &str = include_str!("text.txt");\n'
        )
        tree = {
            "crates/a/src/lib.rs": "first",
            "crates/a/src/table.inc": "second",
            "crates/a/src/noted.inc": "second",
            "crates/a/src/text.txt": "second",
            "crates/a/shared/rest.rs": "second",
        }
        self.assertEqual(
            included_sources(tree, "crates/a/src/lib.rs", blob),
            {"crates/a/src/table.inc", "crates/a/shared/rest.rs"},
        )
        # The corpora have a manifest of their own.
        corpus = scan_blob(b'include!("../generated/table.inc");')
        tree["tests/generated/table.inc"] = "second"
        self.assertEqual(included_sources(tree, "tests/suites/a.rs", corpus), set())

    def test_handwritten_sources_outside_the_engine_are_measured(self):
        for path in (
            "capi/build.rs",
            "crates/a/src/lib.rs",
            "examples/bench.rs",
            "guests/microkernel/src/main.rs",
            "tests/suites/smir/jit/x86_64.rs",
            "tests/support/run.rs",
            "tools/generators/arm/src/eval.rs",
        ):
            with self.subTest(path=path):
                self.assertTrue(is_measured(path))
        for path in (
            "docs/specifications/isa.rs",
            "tests/generated/arm/a64.rs",
            "tests/suites/README.md",
            "vendor/vm-memory/src/lib.rs",
        ):
            with self.subTest(path=path):
                self.assertFalse(is_measured(path))

    def test_every_measured_source_has_the_same_limits(self):
        data = b"\n" * 2000
        for path in ("crates/a/src/a.rs", "tests/suites/a.rs", "tools/a/misc.rs"):
            with self.subTest(path=path):
                self.assertTrue(classify(path, scan_blob(data))["oversized"])
                self.assertFalse(classify(path, scan_blob(data[1:]))["oversized"])
                self.assertTrue(classify(path, scan_blob(b"/" * 150_000))["oversized"])
        self.assertTrue(classify("tools/a/misc.rs", scan_blob(b""))["fragment"])

    def test_overrides_count_only_in_engine_sources(self):
        blob = scan_blob(b'#[path = "b.rs"]\nmod b;\n    #[path="c.rs"] mod c;')
        self.assertEqual(blob, {"bytes": 49, "lines": 3, "path_attributes": 2, "includes": []})
        for path, count in (
            ("capi/src/a.rs", 2),
            ("crates/a/src/a.rs", 2),
            ("src/a.rs", 2),
            ("tests/suites/a.rs", 0),
            ("tools/a.rs", 0),
        ):
            with self.subTest(path=path):
                self.assertEqual(classify(path, blob)["path_attributes"], count)

    def test_every_form_of_an_override_counts(self):
        for source, count in (
            (b'#[cfg_attr(unix, path = "b.rs")]\nmod b;', 1),
            (b'#[cfg_attr(all(unix, feature = "x"), path = "b.rs")] mod b;', 1),
            (b'#[cfg(unix)] #[path = "b.rs"]\nmod b;', 1),
            (b'#[\n    path = "b.rs"\n]\nmod b;', 1),
            (b'#[path = r"b.rs"]\nmod b;', 1),
            (b'// #[path = "b.rs"]\n/*\n#[path = "b.rs"]\n*/\nmod b;', 0),
            (b'const T: &str = r#"\n#[path = "b.rs"]\n"#;', 0),
            (b'#[cfg_attr(unix, allow(dead_code))]\nfn f() { let path = "b.rs"; }', 0),
        ):
            with self.subTest(source=source):
                self.assertEqual(scan_blob(source)["path_attributes"], count)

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
    libraries = {
        "rax": {"vm::a"},
        "rax-vm": {"runtime::tests::execution::b"},
        "rax-capi": {"process::c"},
    }
    integration = {("rax", "arm"): {"vfp::add", "vfp::sub"}, ("rax", "fuzz"): {"random"}}

    def check(self, commands):
        defaults = ["rax", "rax-vm"]
        return list(
            repository.filter_errors(commands, self.libraries, self.integration, defaults)
        )

    def errors(self, script):
        commands = list(test_commands(workflow(script)))
        # A command that is not recognised would pass every check.
        self.assertTrue(commands, script)
        return self.check({"ci.yml": commands})

    def test_filters_must_select_a_test_in_the_named_package(self):
        selected = "cargo test --locked -p rax-vm --lib runtime:: -- --test-threads=1"
        self.assertEqual(self.errors(selected), [])
        self.assertEqual(
            self.errors("cargo test --locked -p rax --lib runtime::"),
            ["ci.yml: `runtime::` selects no test in rax"],
        )

    def test_integration_filters_must_select_a_test_in_the_named_targets(self):
        self.assertEqual(self.errors("cargo test --test arm vfp::"), [])
        self.assertEqual(self.errors("cargo test --test=arm --test fuzz random"), [])
        self.assertEqual(
            self.errors("cargo test --test arm random"),
            ["ci.yml: `random` selects no test in --test arm"],
        )
        # The library is searched only when the command also selects it.
        self.assertEqual(len(self.errors("cargo test --test arm vm::a")), 1)
        self.assertEqual(self.errors("cargo test --lib --test arm vm::a"), [])

    def test_probes_with_an_array_of_features_are_checked(self):
        probe = 'if cargo test "${features[@]}" --test fuzz \\\n  %s \\\n  -- --exact; then'
        self.assertEqual(self.errors(probe % "random"), [])
        self.assertEqual(
            self.errors(probe % "renamed"), ["ci.yml: `renamed` selects no test in --test fuzz"]
        )

    def test_exact_filters_need_the_complete_path(self):
        self.assertEqual(self.errors("cargo test --lib vm::a -- --exact"), [])
        for command in (
            "cargo test -p rax-vm --lib runtime:: -- --exact",
            "cargo test --test arm -- --exact add",
        ):
            with self.subTest(command=command):
                self.assertEqual(len(self.errors(command)), 1)

    def test_commands_without_a_target_search_every_target(self):
        for name in ("vm::a", "vfp::add", "execution::"):
            with self.subTest(name=name):
                self.assertEqual(self.errors(f"cargo test {name}"), [])
        for command in (
            "cargo test missing::",
            "cargo test missing:: --lib",
            "cargo test -p rax-vm vfp::add",
        ):
            with self.subTest(command=command):
                self.assertEqual(len(self.errors(command)), 1)

    def test_every_command_of_a_line_is_checked(self):
        for separator in (" && ", "; ", " || ", " | "):
            with self.subTest(separator=separator):
                line = separator.join(("cargo test --lib vm::a", "cargo test --lib missing::"))
                self.assertEqual(len(self.errors(line)), 1)

    def test_names_from_known_variables_are_checked(self):
        loop = 'for name in vm::a %s; do cargo test --lib "$name"; done'
        self.assertEqual(self.errors(loop % "runtime::"), [])
        self.assertEqual(
            self.errors(loop % "missing::"),
            ["ci.yml: `missing::` selects no test in the default members"],
        )

    def test_plain_commands_search_the_default_members(self):
        self.assertEqual(self.errors("cargo test --lib runtime::"), [])
        self.assertEqual(len(self.errors("cargo test --lib vm::runtime::")), 1)
        excluded = "cargo test --workspace --exclude rax-vm --lib runtime::"
        self.assertEqual(len(self.errors(excluded)), 1)
        self.assertEqual(len(self.errors("cargo test --lib process::")), 1)
        self.assertEqual(self.errors("cargo test --workspace --lib process::"), [])

    def test_continued_lines_and_manifest_selection_are_followed(self):
        command = "cargo test --manifest-path capi/Cargo.toml \\\n    missing \\\n -- --exact"
        self.assertEqual(
            self.errors(command), ["ci.yml: `missing` selects no test in rax-capi"]
        )
        # The scan covers no standalone package. The others have a name to use.
        self.assertEqual(self.errors("cargo test --manifest-path tools/x/Cargo.toml a"), [])
        self.assertEqual(len(self.errors("cargo test --manifest-path crates/x/Cargo.toml a")), 1)

    def test_shell_variables_and_other_targets_are_out_of_scope(self):
        for command in (
            'cargo test -p rax-vm --lib "$case_name" -- --exact',
            "cargo test --test ${{ matrix.test }} missing",
            'cargo test -p "$package" --lib missing',
            "cargo test --bin rax missing",
            "cargo test --doc missing",
        ):
            with self.subTest(command=command):
                self.assertEqual(self.errors(command), [])

    def test_toolchain_commands_are_checked(self):
        command = "cargo +nightly test -Z build-std --lib"
        self.assertEqual(self.errors(f"{command} runtime::"), [])
        self.assertEqual(
            self.errors(f"{command} missing::"),
            ["ci.yml: `missing::` selects no test in the default members"],
        )

    def test_harness_filters_are_checked(self):
        harness = "--skip gone --test-threads 1 --format=terse"
        self.assertEqual(self.errors(f"cargo test --lib -- runtime:: {harness}"), [])
        self.assertEqual(
            self.errors(f"cargo test --lib -- runtime:: missing:: {harness} | tee log"),
            ["ci.yml: `missing::` selects no test in the default members"],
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
            self.check(commands),
            [f"{repository.EMBEDDING}: `runtime::` selects no test in rax"],
        )


class CountTests(unittest.TestCase):
    """Shell variables hide test names, so the step has to look at its output."""

    COMMAND = 'cargo test --lib "$tests" | tee log'

    def errors(self, *scripts, **options):
        text = workflow(*scripts, **options)
        self.assertTrue(list(test_commands(text)), scripts)
        return list(repository.count_errors({"ci.yml": text}))

    def test_names_from_variables_need_a_count(self):
        for command, name in (
            ('cargo test --lib "$tests" -- --nocapture', "$tests"),
            ("cargo test --test arm $case -- --exact", "$case"),
            ("cargo test --lib -- $case", "$case"),
            ("cargo test --lib -- ${{ matrix.filter }}", "${matrix.filter}"),
            ("case=vm::a\ncargo test --lib $case", "$case"),
            ('cargo test --lib -- --nocapture "${filters[@]}"', "${filters[@]}"),
            ('cargo test "${features[@]}" --test arm -- "${skips[@]}"', "${skips[@]}"),
        ):
            with self.subTest(command=command):
                message = f"ci.yml: count the tests that `{name}` selects"
                self.assertEqual(self.errors(command), [message])
                proof = "grep -E '^test result: ok\\. [1-9][0-9]* passed' log"
                self.assertEqual(self.errors(f"{command}\n{proof}"), [])

    def test_a_count_must_fail_without_tests(self):
        for proof in (
            "grep -E '^test result: ok\\. [1-9][0-9]* passed' log",
            "grep -F 'test result: ok. 1 passed;' log",
            "if grep -q '^running 0 tests' log; then exit 1; fi",
            'grep -F -x "test $case ... ok" "$log"',
            "if ($LASTEXITCODE -ne 0 -or\n"
            "    !(Select-String -LiteralPath $log -Quiet "
            "-Pattern '^test result: ok\\. 2 passed;')) {\n  exit 1\n}",
            "$found.counted = Select-String -LiteralPath $log -Quiet "
            "-Pattern '^test result: ok\\. 1 passed; 0 failed;'\n"
            "if ($found.code -ne 0 -or !$found.counted) {\n  throw 'No test ran'\n}",
        ):
            with self.subTest(proof=proof):
                self.assertEqual(self.errors(f"{self.COMMAND}\n{proof}"), [])

        for proof in (
            "# test result: ok",
            "true # test result: ok. 1 passed",
            "echo 'test result: ok'",
            "echo 'grep -F \"test result: ok. 1 passed;\" log'",
            "grep '^test result: ok' log",
            "grep -E '^test result: ok\\. [0-9]+ passed' log",
            "grep -E '^test result: ok\\. [1-9][0-9]* passed|ok' log",
            "grep -E '^test result: ok\\. [1-9][0-9]* passed' log || true",
            "grep -E '^test result: ok\\. [1-9][0-9]* passed' log | cat",
            "grep -v 'test result: ok. 1 passed;' log",
            "grep -c 'running 0 tests' log || true",
            "if grep -q '^running 0 tests' log; then echo empty; fi",
            "Select-String -LiteralPath $log -Pattern '^test result: ok\\. 1 passed;'",
            "$found.counted = Select-String -Path $log -Pattern 'test result: ok. 1 passed;'",
        ):
            with self.subTest(proof=proof):
                self.assertEqual(len(self.errors(f"{self.COMMAND}\n{proof}")), 1)

    def test_each_command_needs_its_own_count(self):
        proof = "grep -E '^test result: ok\\. [1-9][0-9]* passed' log"
        self.assertEqual(len(self.errors(self.COMMAND, f"cargo test --lib\n{proof}")), 1)
        self.assertEqual(len(self.errors(f"{proof}\n{self.COMMAND}")), 1)
        self.assertEqual(len(self.errors(f"{self.COMMAND}\n{self.COMMAND}\n{proof}")), 1)
        self.assertEqual(self.errors("\n".join([self.COMMAND, proof] * 2), "true"), [])

    def test_variables_that_hold_options_are_ignored(self):
        matrix = 'include:\n  - { features: "-F a", harness: "--ignored --test-threads=1" }\n'
        for command in (
            'cargo test "${features[@]}" --test arm',
            'cargo test --lib "${integrations[@]}" -- --test-threads=1',
            'flag="--release"\ncargo test $flag --lib',
            "cargo test ${{ matrix.features }} --lib -- ${{ matrix.harness }}",
            'skips=(--skip vm::)\ncargo test --lib -- "${skips[@]}"',
            'cargo test --lib --target "$target" vm::',
            'cargo test --lib --no-run "$tests"',
        ):
            with self.subTest(command=command):
                self.assertEqual(self.errors(command, matrix=matrix), [])


class TargetTests(unittest.TestCase):
    targets = {"boot": [], "fuzz": ["suite"], "jit": ["guest"], "tooling": []}
    features = {"default": ["guest"], "guest": [], "suite": []}

    def run_by(self, *scripts, **options):
        return self.selected(test_commands(workflow(*scripts, **options)))

    def selected(self, commands):
        return repository.run_targets(
            self.targets, self.features, commands, ["rax", "rax-vm"]
        )

    def test_names_come_from_commands_variables_and_matrices(self):
        options = {"env": 'SUITES: "--test boot"\n', "matrix": "test: [jit, fuzz]\n"}
        scripts = (
            "cargo test $SUITES",
            "cargo test --test ${{ matrix.test }} -- --test-threads=1",
        )
        self.assertEqual(self.run_by(*scripts, **options), {"boot", "fuzz", "jit"})

        embedded = repository.embedding_commands([("--test", "tooling")])
        self.assertEqual(self.selected(embedded), {"tooling"})

    def test_a_name_outside_a_test_command_of_the_package_does_not_count(self):
        options = {"env": 'SUITES: "--test boot"\n', "matrix": 'tests: ["--test boot"]\n'}
        for script in (
            "true",
            "echo --test boot",
            "echo cargo test --test boot",
            "# cargo test --test boot",
            "cargo test -p rax --lib # --test boot",
            "cargo build --test boot",
            "cargo test --test boot --no-run",
            "cargo test -p rax-capi --test boot",
            "cargo test --workspace --exclude rax --test boot",
            "cargo test --manifest-path tools/x/Cargo.toml --test boot",
        ):
            with self.subTest(script=script):
                self.assertEqual(self.run_by(script, **options), set())

    def test_broad_selections_run_targets_with_enabled_features(self):
        defaults = {"boot", "jit", "tooling"}
        for arguments in ("--locked", "-p rax", "--workspace -- --skip slow", "-j 2"):
            with self.subTest(arguments=arguments):
                self.assertEqual(self.run_by(f"cargo test {arguments}"), defaults)

        for features in ("--features suite", "-Fsuite", "--features=suite"):
            with self.subTest(features=features):
                minimal = f"cargo test -p rax --no-default-features {features}"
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
                self.assertEqual(self.run_by(command), set())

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
