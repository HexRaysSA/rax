"""CI jobs and test requirements that the baseline comparison must report."""

import unittest

from ownership import HOST_GATE, job_commands, losses, owners, reviews, skipped
from repository import embedding_commands


def survey(*, targets=(), owned=(), skips=()):
    return {
        "targets": dict(targets),
        "owners": {name: set(jobs) for name, jobs in dict(owned).items()},
        "skips": {job: set(names) for job, names in dict(skips).items()},
    }


def needs(*features, host=()):
    return {"features": list(features), "host": list(host)}


class OwnerTests(unittest.TestCase):
    root = {
        "features": {"default": ["guest"], "guest": [], "suite": []},
        "targets": {"boot": needs("guest"), "fuzz": needs("suite"), "jit": needs()},
    }
    libraries = ["rax", "rax-capi", "rax-vm"]

    def commands(self, jobs, embedding=()):
        workflow = 'name: CI\nenv:\n  SUITES: "--test boot"\n  OTHER: "--test fuzz"\njobs:\n' + jobs
        return job_commands({"ci.yml": workflow}, embedding_commands(embedding))

    def owned(self, jobs, embedding=()):
        commands = self.commands(jobs, embedding)
        return owners(self.root, self.libraries, commands, ["rax", "rax-vm"])

    def test_each_job_owns_what_it_runs(self):
        jobs = (
            "  first: # Comment\n    steps:\n      - run: cargo test --test jit\n"
            "  second:\n    steps:\n      - run: cargo test $SUITES\n"
            "      - run: cargo test -p rax-vm --lib\n"
        )
        self.assertEqual(
            self.owned(jobs),
            {
                "--test boot": {"ci/second"},
                "--test jit": {"ci/first"},
                "rax-vm library": {"ci/second"},
            },
        )

    def test_filtered_libraries_are_marked(self):
        jobs = (
            "  names:\n    steps:\n      - run: cargo test -p rax --lib vm::\n"
            '  array:\n    steps:\n      - run: cargo test -p rax --lib -- "${filters[@]}"\n'
        )
        self.assertEqual(
            self.owned(jobs),
            {"rax library": {"ci/names (filtered)", "ci/array (filtered)"}},
        )

    def test_every_partial_run_is_marked(self):
        for arguments in ("-- --skip vm::", "-- --skip=vm::", "-- --ignored", "vm::", "-- vm::"):
            for selected, name in (
                ("-p rax --lib", "rax library"),
                ("-p rax --test jit", "--test jit"),
            ):
                with self.subTest(selected=selected, arguments=arguments):
                    command = f"cargo test {selected} {arguments}"
                    job = f"  job:\n    steps:\n      - run: {command}\n"
                    self.assertEqual(self.owned(job), {name: {"ci/job (filtered)"}})

        complete = "cargo test -p rax --test jit -- --include-ignored --test-threads=1"
        job = f"  job:\n    steps:\n      - run: {complete}\n      - run: {complete} one_case\n"
        self.assertEqual(self.owned(job), {"--test jit": {"ci/job", "ci/job (filtered)"}})

    def test_skipped_names_are_listed_by_job(self):
        jobs = (
            "  first:\n    steps:\n"
            "      - run: cargo test --test jit -- --skip a --skip=b\n"
            "      - run: |\n          skips=(--skip c)\n"
            '          cargo test --lib -- "${skips[@]}"\n'
            "  second:\n    steps:\n      - run: cargo test --lib\n"
        )
        self.assertEqual(skipped(self.commands(jobs)), {"ci/first": {"a", "b", "c"}})

    def test_broad_commands_own_every_default_library(self):
        found = self.owned("  all:\n    steps:\n      - run: cargo test --locked\n")
        self.assertEqual(
            found.keys(), {"--test boot", "--test jit", "rax library", "rax-vm library"}
        )
        found = self.owned("  all:\n    steps:\n      - run: cargo test --workspace --lib\n")
        self.assertEqual(found.keys(), {f"{name} library" for name in self.libraries})

    def test_other_targets_and_builds_own_no_library(self):
        for command in (
            "cargo test --test jit",
            'cargo test "${tests[@]}"',
            "cargo test --doc",
            "cargo test --lib --no-run",
            "cargo build --lib",
        ):
            with self.subTest(command=command):
                found = self.owned(f"  job:\n    steps:\n      - run: {command}\n")
                self.assertFalse(any(name.endswith("library") for name in found))

    def test_arrays_expressions_and_scripts_are_followed(self):
        asan = (
            "  asan:\n    steps:\n      - run: |\n"
            "          asan=(cargo +nightly test -Z build-std\n                --locked)\n"
            '          "${asan[@]}" -p rax-vm --lib -- --test-threads=1\n'
        )
        self.assertEqual(self.owned(asan), {"rax-vm library": {"ci/asan"}})

        choice = "${{ runner.os == 'Linux' && '--lib' || '' }}"
        core = f"  core:\n    steps:\n      - run: cargo test -p rax {choice} --test jit\n"
        self.assertEqual(
            self.owned(core), {"--test jit": {"ci/core"}, "rax library": {"ci/core"}}
        )

        script = "  embed:\n    steps:\n      - run: python tools/ci/process_embedding.py\n"
        self.assertEqual(
            self.owned(script, [["-p", "rax", "--test", "jit"]]), {"--test jit": {"ci/embed"}}
        )


class ComparisonTests(unittest.TestCase):
    def test_lost_targets_and_jobs_fail(self):
        before = survey(
            targets={"boot": needs(), "jit": needs()},
            owned={"--test boot": ["ci/core"], "--test jit": ["ci/core", "kvm/kvm"]},
        )
        self.assertEqual(list(losses(before, before)), [])

        after = survey(targets={"jit": needs()}, owned={"--test jit": ["kvm/kvm"]})
        self.assertEqual(
            list(losses(before, after)),
            ["boot: test target no longer exists", "--test jit: ci/core no longer runs it"],
        )

    def test_new_engine_libraries_inherit_the_jobs_of_the_root_library(self):
        before = survey(owned={"rax library": ["ci/core", "win/all", "kvm/kvm (filtered)"]})
        after = survey(
            owned={"rax library": ["ci/core", "win/all"], "rax-vm library": ["ci/core", "new/job"]}
        )
        self.assertEqual(
            list(losses(before, after)), ["rax-vm library: win/all no longer runs it"]
        )

        # A partial run does not replace a complete one.
        after["owners"]["rax-vm library"].add("win/all (filtered)")
        self.assertEqual(
            list(losses(before, after)), ["rax-vm library: win/all runs only selected tests"]
        )
        after["owners"]["rax-vm library"].add("win/all")
        self.assertEqual(list(losses(before, after)), [])

    def test_a_library_without_any_job_fails(self):
        before = survey(owned={"rax library": ["ci/core"]})
        after = survey(owned={"rax library": ["ci/core"], "rax-vm library": []})
        self.assertEqual(
            list(losses(before, after)), ["rax-vm library: ci/core no longer runs it"]
        )

    def test_changed_requirements_and_filtered_runs_are_only_reviewed(self):
        linux = ['target_os = "linux"']
        before = survey(
            targets={"arm": needs(), "diff": needs(), "jit": needs(), "same": needs("suite")},
            owned={"rax library": ["ci/core", "kvm/kvm (filtered)"]},
        )
        after = survey(
            targets={
                "arm": needs("guest-arm"),
                "diff": needs(host=linux),
                "jit": needs("guest-arm"),
                "new": needs("guest-arm"),
                "same": needs("suite"),
            },
            owned={"rax library": ["ci/core"]},
        )
        self.assertEqual(list(losses(before, after)), [])
        self.assertEqual(
            list(reviews(before, after)),
            [
                "Features none -> guest-arm: arm, jit",
                'Host any -> target_os = "linux": diff',
                "rax library: kvm/kvm no longer runs selected tests",
            ],
        )

    def test_changed_skips_are_reviewed(self):
        before = survey(skips={"ci/core": ["a", "b"], "ci/old": ["c"], "ci/same": ["d"]})
        after = survey(skips={"ci/core": ["b", "x", "y"], "ci/same": ["d"]})
        self.assertEqual(list(losses(before, after)), [])
        self.assertEqual(
            list(reviews(before, after)),
            ["ci/core: now skips x, y", "ci/core: no longer skips a", "ci/old: no longer skips c"],
        )

    def test_host_gates_come_from_the_crate_attribute(self):
        source = (
            '//! #![cfg(windows)]\n#![cfg(all(unix, feature = "kvm"))]\n#![allow(dead_code)]\n'
            "#[cfg(windows)]\nmod a;\n"
        )
        self.assertEqual(HOST_GATE.findall(source), ['all(unix, feature = "kvm")'])


if __name__ == "__main__":
    unittest.main()
