"""Workflow and shell forms that the test selection checks must understand."""

import textwrap
import unittest

from workflows import expand, selection, steps, test_commands as parse


def workflow(*scripts, env="", matrix="", step_env="", job="test"):
    """Write a workflow whose single job runs each script in its own step."""
    entries = "".join(
        "      - name: step\n"
        + (f"        env:\n{textwrap.indent(step_env, ' ' * 10)}" if step_env else "")
        + f"        run: |\n{textwrap.indent(script, ' ' * 10)}\n"
        for script in scripts
    )
    return (
        f"name: CI\nenv:\n{textwrap.indent(env, '  ')}jobs:\n  {job}:\n"
        f"    strategy:\n      matrix:\n{textwrap.indent(matrix, ' ' * 8)}"
        f"    steps:\n{entries}"
    )


def inline(value):
    """Write a workflow with one `run` value, which may continue on more lines."""
    return f"jobs:\n  test:\n    steps:\n      - run: {value}\n      - uses: a/b@c\n"


class CommandTests(unittest.TestCase):
    def names(self, script, **options):
        return [chosen.names for chosen in parse(workflow(script, **options))]

    def test_every_command_of_a_line_is_read(self):
        for script in (
            "cargo test a && cargo test b",
            "cargo test a; cargo test b",
            "cargo test a || cargo test b",
            "if cargo test a; then cargo test b; fi",
            "for x in 1 2; do cargo test a; cargo test b; done",
            "( cargo test a ) & cargo test b",
        ):
            with self.subTest(script=script):
                self.assertEqual(self.names(script), [["a"], ["b"]])

    def test_prefixes_and_aliases_are_read(self):
        for script in (
            "cargo test a",
            "cargo +nightly test a",
            "cargo --locked --config x=1 test a",
            "cargo t a",
            "RUST_LOG=debug cargo test a",
            "env RUST_LOG=debug timeout 60 cargo test a",
            "! cargo test a",
            "cargo test a > log 2>&1",
            "cargo test a 2>&1 | tee log",
            "cargo test \\\n  a",
            "output=$(cargo test a)",
        ):
            with self.subTest(script=script):
                self.assertEqual(self.names(script), [["a"]])

    def test_other_text_is_no_command(self):
        for script in (
            "# cargo test a",
            "true # cargo test a",
            "echo cargo test a",
            "printf '%s' 'cargo test a'",
            "cargo build test",
            "suite=(cargo test --locked\n  a)",
        ):
            with self.subTest(script=script):
                self.assertEqual(self.names(script), [])

        # A comment ends at its line, even with a backslash.
        self.assertEqual(self.names("# note \\\ncargo test a"), [["a"]])
        self.assertEqual(self.names("cargo test a \\\n  # note\n  b"), [["a"]])

    def test_scalars_of_every_style_are_read(self):
        for value in (
            "cargo test --lib a",
            "cargo test --lib a # b",
            '"cargo test --lib a"',
            "cargo test --lib\n          a",
            ">\n          cargo test\n          --lib a",
            ">-\n          cargo test\n          --lib\n          a\n\n          true",
            "|-\n          cargo test --lib a\n          b",
        ):
            with self.subTest(value=value):
                [chosen] = parse(inline(value))
                self.assertEqual((chosen.names, chosen.options), (["a"], {"--lib"}))

    def test_a_workflow_without_jobs_fails(self):
        with self.assertRaises(ValueError):
            list(steps("on: push\n"))


class SelectionTests(unittest.TestCase):
    def test_option_values_are_no_test_names(self):
        for arguments in (
            "-j 2", "-j2", "--jobs 2", "--jobs=2", "-F smir-jit", "--features smir-jit",
            "--target-dir out", "--color never", "--config x=1", "--profile release",
            "-Z build-std", "-Zbuild-std", "--message-format json",
        ):
            with self.subTest(arguments=arguments):
                chosen = selection(f"{arguments} --lib vm::a".split())
                self.assertEqual((chosen.names, chosen.packages), (["vm::a"], []))

    def test_short_options_may_hold_their_value(self):
        for arguments in ("-prax-vm", "-p=rax-vm", "-p rax-vm", "--package=rax-vm"):
            with self.subTest(arguments=arguments):
                self.assertEqual(selection(arguments.split()).packages, ["rax-vm"])
        self.assertEqual(selection(["-Fa,b", "--features=c"]).features, ["a,b", "c"])

    def test_harness_arguments_follow_the_separator(self):
        arguments = "--lib a -- b --skip c --skip=d --test-threads 1 --color never --ignored"
        chosen = selection(arguments.split())
        self.assertEqual((chosen.names, chosen.skips), (["a", "b"], ["c", "d"]))
        self.assertIn("--ignored", chosen.options)

    def test_manifests_name_their_package(self):
        for path, packages in (
            ("capi/Cargo.toml", ["rax-capi"]),
            ("./Cargo.toml", []),
            ("tools/x/Cargo.toml", ["tools/x/Cargo.toml"]),
        ):
            with self.subTest(path=path):
                self.assertEqual(selection(["--manifest-path", path]).packages, packages)


class ValueTests(unittest.TestCase):
    """Variables are followed to every literal value that they may have."""

    def test_words_expand_to_every_alternative(self):
        values = {
            "list": [["a", "$x"], []],
            "x": [["1"], ["2"]],
            "self": [["${self[@]}", "b"]],
        }
        self.assertEqual(expand("${list[@]}", values), [["a", "1"], ["a", "2"], []])
        self.assertEqual(expand("m::$x::$y", values), [["m::1::$y"], ["m::2::$y"]])
        self.assertEqual(expand("${self[@]}", values), [["${self[@]}", "b"]])
        self.assertEqual(expand("${x%%:*}", values), [["${x%%:*}"]])

    def chosen(self, script, **options):
        [chosen] = parse(workflow(script, **options))
        return chosen

    def test_workflow_and_step_variables_are_followed(self):
        options = {"env": 'SUITES: "--test boot" # Comment\n', "matrix": "arch: [arm, riscv]\n"}
        for script in (
            "cargo test $SUITES",
            "cargo test ${{ env.SUITES }}",
            'read -r -a suites <<< "$SUITES"\ncargo test "${suites[@]}"',
        ):
            with self.subTest(script=script):
                self.assertEqual(self.chosen(script, **options).targets, ["boot"])

        # The array shares its name with the expression, apart from the dot.
        step_env = "SUITES: --test ${{ matrix.arch }}_diff\n"
        script = 'read -r -a matrix_arch <<< "$SUITES"\ncargo test "${matrix_arch[@]}"'
        chosen = self.chosen(script, step_env=step_env, **options)
        self.assertEqual(chosen.targets, ["arm_diff", "riscv_diff"])

    def test_matrix_values_are_followed(self):
        for matrix, expression in (
            ("test: [boot, 'jit']\n", "--test ${{ matrix.test }}"),
            ("test:\n  - boot\n  - jit\n", "--test ${{ matrix.test }}"),
            (
                'include:\n  - arch: arm\n    tests: "--test boot"\n'
                '  - tests: "--test jit"\n    arch: riscv\n',
                "${{ matrix.tests }}",
            ),
            (
                'os:\n  - { name: a, tests: "--lib" }\nshard:\n'
                '  - { name: b, tests: "--test boot" }\n  # - { name: c, tests: "--test gone" }\n'
                '  - { name: d, tests: "--test jit", harness: "--ignored" }\n',
                "${{ matrix.shard.tests }}",
            ),
        ):
            with self.subTest(matrix=matrix):
                chosen = self.chosen(f"cargo test {expression}", matrix=matrix)
                self.assertEqual(chosen.targets, ["boot", "jit"])
                self.assertNotIn("--lib", chosen.options)

    def test_choices_and_step_outputs_are_followed(self):
        chosen = self.chosen("cargo test ${{ runner.os == 'Linux' && '--lib' || '' }}")
        self.assertEqual(chosen.options, {"--lib"})

        steps_text = (
            "jobs:\n  test:\n    steps:\n      - id: probe\n        run: |\n"
            "          if llvm-mc; then echo 'tests=--test boot' >> \"$GITHUB_OUTPUT\"\n"
            "          else echo 'tests=' >> \"$GITHUB_OUTPUT\"; fi\n"
            "      - env:\n          TESTS: ${{ steps.probe.outputs.tests }}\n"
            "        run: cargo test $TESTS\n"
        )
        [chosen] = parse(steps_text)
        self.assertEqual(chosen.targets, ["boot"])

    def test_shell_assignments_and_loops_are_followed(self):
        chosen = self.chosen(
            "owner=kvm::tests\n"
            "for group in $owner::a b; do\n"
            '  name="x::$group"\n'
            '  cargo test --lib "$name"\n'
            "done"
        )
        self.assertEqual(chosen.names, ["x::kvm::tests::a", "x::b"])
        self.assertEqual(chosen.indirect, ["$name"])

        chosen = self.chosen(
            "# heavy=(gone::)\n"
            "heavy=(\n  a:: # Slow (see b)\n  b::\n)\n"
            "filters=()\n"
            'for group in "${heavy[@]}"; do filters+=(--skip "$group"); done\n'
            'flag=""\n'
            'if [ "$PROFILE" = release ]; then flag="--release"; fi\n'
            'cargo test $flag --lib -- "${filters[@]}"'
        )
        self.assertEqual((chosen.names, chosen.skips), ([], ["a::", "b::"]))
        self.assertEqual((chosen.indirect, chosen.variables), ([], []))
        self.assertIn("--release", chosen.options)

    def test_an_array_may_hold_the_start_of_a_command(self):
        chosen = self.chosen(
            "asan=(cargo +nightly test -Z build-std\n      --locked)\n"
            '"${asan[@]}" -p rax-vm --lib'
        )
        self.assertEqual((chosen.packages, chosen.names), (["rax-vm"], []))
        self.assertEqual(chosen.options, {"-Z", "--locked", "--package", "--lib"})

    def test_unknown_scalars_may_hold_test_names(self):
        for script in (
            "cargo test --lib $FILTER",
            "cargo test --lib -- $FILTER",
            "cargo test $FILTER",
            "cargo test -- ${{ inputs.filter }}",
        ):
            with self.subTest(script=script):
                chosen = self.chosen(script)
                self.assertEqual(len(chosen.names), 1)
                self.assertEqual(chosen.names, chosen.indirect)

        chosen = self.chosen('cargo test "${features[@]}" --lib -- "${filters[@]}"')
        self.assertEqual(chosen.variables, ["${features[@]}"])
        self.assertEqual(chosen.indirect, ["${filters[@]}"])


if __name__ == "__main__":
    unittest.main()
