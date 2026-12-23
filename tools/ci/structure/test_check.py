"""Regression tests for the per-file source and workspace checks."""

import unittest

from check import (
    GENERATED,
    device_dependency_paths,
    review_warnings,
    source_errors,
    workspace_errors,
)


def file_stats(*, lines=10, size=100, overrides=0, fragment=False):
    return {
        "lines": lines,
        "bytes": size,
        "path_attributes": overrides,
        "fragment": fragment,
    }


class SourceTests(unittest.TestCase):
    def test_exact_limits_fail_even_when_another_file_disappears(self):
        before = {"removed.rs": file_stats(lines=3000)}
        after = {
            "lines.rs": file_stats(lines=2000),
            "bytes.rs": file_stats(size=150000),
            "below.rs": file_stats(lines=1999, size=149999),
        }
        errors = list(source_errors(before, after, {}))
        self.assertEqual(len(errors), 2)
        self.assertIn("bytes.rs", errors[0])
        self.assertIn("lines.rs", errors[1])

    def test_rename_preserves_existing_debt_but_cannot_increase_it(self):
        before = {"old.rs": file_stats(lines=2100, overrides=1)}
        after = {"new.rs": file_stats(lines=2099, overrides=1)}
        renamed = {"new.rs": "old.rs"}
        self.assertEqual(list(source_errors(before, after, renamed)), [])

        after["new.rs"] = file_stats(lines=2101, overrides=2)
        self.assertEqual(len(list(source_errors(before, after, renamed))), 2)

    def test_fragment_and_override_checks_are_independent(self):
        after = {"part1.rs": file_stats(fragment=True, overrides=1)}
        self.assertEqual(len(list(source_errors({}, after, {}))), 2)

    def test_generated_tables_only_skip_size_checks(self):
        path = min(GENERATED)
        after = {path: file_stats(lines=5000, size=200000, overrides=1)}
        errors = list(source_errors({}, after, {}))
        self.assertEqual(len(errors), 1)
        self.assertIn("#[path]", errors[0])

    def test_crossing_the_review_ceiling_only_warns(self):
        before = {
            "grown.rs": file_stats(lines=1499),
            "large.rs": file_stats(lines=1500),
            "old.rs": file_stats(lines=1600),
            "split.rs": file_stats(lines=3000),
        }
        after = {
            "below.rs": file_stats(lines=1499),
            "grown.rs": file_stats(lines=1500),
            "large.rs": file_stats(lines=1900),
            "moved.rs": file_stats(lines=1700),
            "new.rs": file_stats(lines=1999),
            "split.rs": file_stats(lines=1600),
            min(GENERATED): file_stats(lines=1800),
        }
        renamed = {"moved.rs": "old.rs"}
        self.assertEqual(
            list(review_warnings(before, after, renamed)),
            [
                "grown.rs: 1500 lines, previously 1499, passes the 1500 line review ceiling",
                "new.rs: 1999 lines, previously 0, passes the 1500 line review ceiling",
            ],
        )
        self.assertEqual(list(source_errors(before, after, renamed)), [])

        # The hard limit already fails here.
        after = {"grown.rs": file_stats(lines=2000)}
        self.assertEqual(list(review_warnings(before, after, {})), [])
        self.assertEqual(len(list(source_errors(before, after, {}))), 1)


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        members = ["rax", "rax-smir", "rax-model-arm", "rax-capi"]
        self.metadata = {
            "packages": [
                {"id": name, "name": name, "dependencies": []}
                for name in members
            ],
            "workspace_members": members,
            "workspace_default_members": members[:-1],
        }

    def test_lowerer_and_oracle_cannot_depend_on_a_direct_cpu(self):
        package = self.metadata["packages"][1]
        package["dependencies"] = [{"name": "rax-isa-x86_64", "optional": True}]
        for name in ("rax-smir-x86_64", "rax-oracle"):
            with self.subTest(package=name):
                package["name"] = name
                self.assertEqual(
                    list(workspace_errors(self.metadata)),
                    [f"{name}: depend on the guest model instead of rax-isa-x86_64"],
                )

    def test_backends_cannot_reach_back_into_the_vm(self):
        package = self.metadata["packages"][1]
        package["name"] = "rax-backend"
        self.metadata["packages"][0]["dependencies"] = [{"name": "rax-vm"}]
        self.assertEqual(list(workspace_errors(self.metadata)), [])

        package["dependencies"] = [{"name": "rax-vm", "optional": True}]
        self.assertEqual(
            list(workspace_errors(self.metadata)),
            ["rax-backend: only the public package may assemble virtual machines"],
        )

    def test_platform_descriptions_only_use_core_services(self):
        package = self.metadata["packages"][1]
        package["name"] = "rax-platform"
        package["dependencies"] = [{"name": "rax-core"}, {"name": "vm-memory"}]
        self.assertEqual(list(workspace_errors(self.metadata)), [])

        package["dependencies"].append({"name": "rax-devices", "optional": True})
        self.assertEqual(
            list(workspace_errors(self.metadata)),
            ["rax-platform: firmware descriptions cannot depend on rax-devices"],
        )

    def test_interpreter_cannot_link_a_direct_cpu(self):
        name = "rax-smir-interpreter"
        package = {"id": name, "name": name, "dependencies": [{"name": "rax-model-hexagon"}]}
        self.metadata["packages"].append(package)
        self.metadata["workspace_members"].append(name)
        self.metadata["workspace_default_members"].append(name)
        self.assertEqual(list(workspace_errors(self.metadata)), [])

        package["dependencies"].append({"name": "rax-isa-hexagon", "optional": True})
        self.assertEqual(
            list(workspace_errors(self.metadata)),
            [f"{name}: depend on the guest model instead of rax-isa-hexagon"],
        )

    def test_cpus_cannot_link_each_other_through_any_dependency_kind(self):
        arm = self.metadata["packages"][2]
        arm["name"] = "rax-isa-arm"
        for edge in ({}, {"optional": True}, {"kind": "dev"}, {"kind": "build"}):
            arm["dependencies"] = [{"name": "rax-isa-riscv", **edge}]
            self.assertEqual(
                list(workspace_errors(self.metadata)),
                ["rax-isa-arm: CPU crates cannot depend on rax-isa-riscv"],
            )

    def test_only_c_api_is_separate(self):
        self.assertEqual(list(workspace_errors(self.metadata)), [])
        self.metadata["workspace_default_members"] = ["rax", "rax-capi"]
        self.assertEqual(len(list(workspace_errors(self.metadata))), 3)

    def test_optional_dependencies_also_obey_boundaries(self):
        for package in self.metadata["packages"][1:3]:
            package["dependencies"] = [
                {"name": "rax-isa-arm", "optional": True},
                {"name": "rax"},
            ]
        self.assertEqual(len(list(workspace_errors(self.metadata))), 4)

    def test_smir_and_models_exclude_transitive_device_library_dependencies(self):
        _, smir, arm, _ = self.metadata["packages"]
        smir["dependencies"].append({"name": "rax-model-arm"})
        arm["dependencies"].append({"name": "rax-devices-hexagon"})
        self.assertEqual(list(workspace_errors(self.metadata)), [])

        arm["dependencies"].append({"name": "rax-devices", "optional": True})
        errors = list(workspace_errors(self.metadata))
        self.assertEqual(len(errors), 2)
        self.assertIn("rax-smir -> rax-model-arm -> rax-devices", errors[0])
        self.assertIn("rax-model-arm -> rax-devices", errors[1])

    def test_checkpoint_cannot_pull_platform_buses_into_cpu_execution(self):
        packages = [
            {
                "name": "rax-isa-hexagon",
                "dependencies": [{"name": "rax-checkpoint", "optional": True}],
            },
            {
                "name": "rax-checkpoint",
                "dependencies": [{"name": "rax-devices-arm"}],
            },
        ]
        self.assertEqual(list(device_dependency_paths(packages)), [])

        packages[-1]["dependencies"].append({"name": "rax-devices"})
        self.assertCountEqual(
            device_dependency_paths(packages),
            [
                "rax-isa-hexagon -> rax-checkpoint -> rax-devices",
                "rax-checkpoint -> rax-devices",
            ],
        )

    def test_vcpu_contracts_cannot_reintroduce_the_device_library(self):
        packages = [
            {"name": "rax-isa-hexagon", "dependencies": [{"name": "rax-contracts"}]},
            {"name": "rax-isa-arm", "dependencies": [{"name": "rax-contracts"}]},
            {"name": "rax-contracts", "dependencies": [{"name": "rax-devices"}]},
        ]
        self.assertEqual(
            list(device_dependency_paths(packages)),
            [
                "rax-isa-hexagon -> rax-contracts -> rax-devices",
                "rax-isa-arm -> rax-contracts -> rax-devices",
                "rax-contracts -> rax-devices",
            ],
        )

        packages[0]["dependencies"].append({"name": "rax-devices"})
        self.assertIn("rax-isa-hexagon -> rax-devices", device_dependency_paths(packages))

    def test_personalities_can_share_core_but_cannot_import_each_other(self):
        packages = self.metadata["packages"]
        for name in ("rax-user-core", "rax-user-cpu", "rax-user-linux", "rax-user-darwin"):
            packages.append({"id": name, "name": name, "dependencies": []})
            self.metadata["workspace_members"].append(name)
            self.metadata["workspace_default_members"].append(name)

        core, cpu, linux, darwin = packages[-4:]
        cpu["dependencies"].append({"name": core["name"]})
        darwin["dependencies"].append({"name": cpu["name"]})
        linux["dependencies"].append({"name": core["name"]})
        darwin["dependencies"].append({"name": core["name"]})
        self.assertEqual(list(workspace_errors(self.metadata)), [])

        core["dependencies"].append({"name": cpu["name"]})
        cpu["dependencies"].append({"name": darwin["name"]})
        darwin["dependencies"].append({"name": linux["name"], "optional": True})
        self.assertEqual(len(list(workspace_errors(self.metadata))), 3)
