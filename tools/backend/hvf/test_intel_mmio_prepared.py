import contextlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import intel_mmio_prepared as prepared
from intel_mmio_native_probe import PROFILE_CASES


class PreparedConsumerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="rax-prepared-test-", dir="/tmp")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.artifact = self.root / "artifact"
        self.artifact.mkdir()
        self.inputs = {"src/lib.rs": "a" * 64}
        # Admission-only fixture; this byte string is never executed or treated
        # as a Mach-O signature/SDK/guest-execution witness.
        (self.artifact / prepared.EXECUTABLE).write_bytes(b"metadata fixture only")
        self.report = {"success": True, "compile_only": True, "export_guest": True,
                       "owned_build_removed": True,
                       "profile": "entry-irq", "expected_cases": 2,
                       "executable_sha256": prepared.sha(self.artifact / prepared.EXECUTABLE),
                       "engine_source_digest": prepared.digest(self.inputs),
                       "consumer_sha256": "b" * 64, "script_sha256": "c" * 64,
                       "libraries": {"rax": {"sha256": "d" * 64}}, "build_environment": {}}
        prepared.save(self.artifact / "engine-source.json", self.inputs)
        prepared.save(self.artifact / "result.json", self.report)
        prepared.export_description(self.artifact, self.report)

    def admit(self, inputs=None, consumer=None, script=None, profile="entry-irq", cases=2):
        return prepared.admit(self.artifact, self.inputs if inputs is None else inputs,
                              consumer or "b" * 64, script or "c" * 64, profile, cases)

    def modify_manifest(self, **changes):
        path = self.artifact / "prepared.json"
        value = json.loads(path.read_text())
        value.update(changes)
        prepared.save(path, value)

    def test_exact_metadata_roundtrip(self):
        executable, metadata = self.admit()
        self.assertEqual(executable, (self.artifact / prepared.EXECUTABLE).resolve())
        self.assertEqual(metadata["expected_cases"], 2)
        self.assertEqual(metadata["profile"], "entry-irq")

    def test_executable_modification_rejects(self):
        (self.artifact / prepared.EXECUTABLE).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.admit()

    def test_added_source_rejects(self):
        with self.assertRaisesRegex(ValueError, "source"):
            self.admit(inputs={**self.inputs, "src/new.rs": "e" * 64})

    def test_consumer_and_driver_and_support_versions_must_match(self):
        for options in ({"consumer": "e" * 64}, {"script": "f" * 64}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "tooling"):
                self.admit(**options)
        self.modify_manifest(support_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "tooling"):
            self.admit()

    def test_incomplete_compilation_reports_cannot_admit(self):
        for key in ("success", "compile_only", "export_guest", "owned_build_removed"):
            report = dict(self.report, **{key: False})
            prepared.save(self.artifact / "result.json", report)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "compilation"):
                self.admit()

    def test_unknown_version_and_boolean_version_reject(self):
        for version in (1, 2, 4, True, "3"):
            self.modify_manifest(version=version)
            with self.subTest(version=version), self.assertRaisesRegex(ValueError, "version"):
                self.admit()

    def test_consumer_digest_binds_every_compiled_rust_input(self):
        directory = self.root / 'source/tools/backend/hvf'
        directory.mkdir(parents=True)
        for name in prepared.CONSUMER_SOURCES:
            (directory / name).write_text('original ' + name)
        inputs = prepared.consumer_inputs(self.root / 'source')
        original = prepared.digest(inputs)
        for name in prepared.CONSUMER_SOURCES:
            path = directory / name
            before = path.read_bytes()
            path.write_bytes(before + b'changed')
            self.assertNotEqual(prepared.digest(prepared.consumer_inputs(self.root / 'source')),
                                original, name)
            path.write_bytes(before)
        self.assertEqual(prepared.digest(prepared.consumer_inputs(self.root / 'source')), original)

    def test_cargo_libraries_include_split_transitive_and_host_macro_directories(self):
        files = {
            "rax": ["target/debug/librax.rlib"],
            "vm_memory": ["cargo/debug/build/vm-memory/hash/out/libvm_memory.rlib"],
            "libc": ["cargo/debug/build/libc/hash/out/liblibc.rlib",
                     "cargo/debug/build/libc/hash/out/liblibc.rmeta"],
            "serde_derive": ["host/debug/build/serde-derive/hash/out/libserde_derive.dylib"],
            "build-script-build": ["host/debug/build/hash/build-script-build"],
        }
        messages = [json.dumps({"reason": "compiler-artifact", "target": {"name": name},
                                "filenames": paths}) for name, paths in files.items()]
        messages.append(json.dumps({"reason": "build-finished", "success": True}))
        libraries, directories = prepared.cargo_libraries(messages)
        self.assertEqual(libraries, {name: Path(files[name][0]) for name in ("rax", "vm_memory")})
        self.assertEqual(directories, sorted(Path(files[name][0]).parent for name in (
            "rax", "vm_memory", "libc", "serde_derive")))
        with self.assertRaisesRegex(ValueError, "missing Cargo libraries"):
            prepared.cargo_libraries(messages[1:])

    def test_non_object_metadata_rejects(self):
        for filename in ("prepared.json", "result.json"):
            path = self.artifact / filename
            original = path.read_bytes()
            try:
                for value in ([], None, True):
                    prepared.save(path, value)
                    with self.subTest(filename=filename, value=value), self.assertRaises(ValueError):
                        self.admit()
            finally:
                path.write_bytes(original)

    def test_profile_and_executable_path_must_be_exact(self):
        self.modify_manifest(expected_cases=True)
        with self.assertRaisesRegex(ValueError, "profile"):
            self.admit()
        self.modify_manifest(expected_cases=2, executable="../outside")
        with self.assertRaisesRegex(ValueError, "executable"):
            self.admit()

    def test_native_profiles_cannot_admit_each_others_prepared_artifacts(self):
        for exported, count in PROFILE_CASES.items():
            report = dict(self.report, profile=exported, expected_cases=count)
            prepared.save(self.artifact / "result.json", report)
            prepared.export_description(self.artifact, report)
            for requested, requested_count in PROFILE_CASES.items():
                with self.subTest(exported=exported, requested=requested):
                    if requested == exported:
                        self.admit(profile=requested, cases=requested_count)
                    else:
                        with self.assertRaisesRegex(ValueError, "profile"):
                            self.admit(profile=requested, cases=requested_count)

    def test_compile_report_must_match_the_requested_profile_and_count(self):
        for changes in ({"profile": "movnti"}, {"expected_cases": 8}, {"expected_cases": True}):
            prepared.save(self.artifact / "result.json", dict(self.report, **changes))
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "compilation"):
                self.admit()

    def test_artifact_symlink_rejects_without_changing_its_target(self):
        outside = self.root / "outside"
        outside.write_bytes(b"preserve")
        executable = self.artifact / prepared.EXECUTABLE
        executable.unlink()
        executable.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "regular file"):
            self.admit()
        self.assertEqual(outside.read_bytes(), b"preserve")

    def test_only_complete_ordered_boolean_pass_records_qualify(self):
        path = self.root / "observations.jsonl"
        valid = [{"case": 0, "passed": True}, {"case": 1, "passed": True}]
        path.write_text("\n".join(json.dumps(row) for row in valid) + "\n")
        self.assertEqual(prepared.observations(path, 2), valid)
        invalid = [valid[:1], valid[::-1], [{"case": False, "passed": True}, valid[1]],
                   [{"case": 0, "passed": 1}, valid[1]], ["invalid", valid[1]], []]
        for rows in invalid:
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                prepared.observations(path, 2)

    def test_zero_and_boolean_expected_counts_cannot_qualify(self):
        path = self.root / "observations.jsonl"
        path.write_text("")
        for expected in (0, True):
            with self.subTest(expected=expected), self.assertRaises(ValueError):
                prepared.observations(path, expected)

    def test_command_failure_retains_raw_error_and_phase(self):
        output = self.root / "command"
        output.mkdir()
        result = {"commands": []}
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaisesRegex(RuntimeError, "status 7"):
            prepared.execute("fixture", [sys.executable, "-c",
                                         "import sys;sys.stderr.write('expected error\\n');sys.exit(7)"],
                             root=self.root, environment=os.environ.copy(), output=output, result=result)
        self.assertEqual((output / "fixture.stderr").read_text(), "expected error\n")
        saved = json.loads((output / "result.json").read_text())
        self.assertEqual(saved["commands"][0]["exit_code"], 7)

    def test_streamed_unicode_keeps_raw_bytes_and_decoded_text(self):
        output = self.root / "unicode"
        output.mkdir()
        text = "split \u20ac \U0001f600\n"
        command = ("import os,sys,time\n"
                   "for byte in sys.argv[1].encode('utf-8'):\n"
                   " os.write(2,bytes([byte]));time.sleep(0.01)\n")
        relay = io.StringIO()
        with contextlib.redirect_stderr(relay):
            prepared.execute("fixture", [sys.executable, "-c", command, text],
                             root=self.root, environment=os.environ.copy(), output=output,
                             result={"commands": []})
        self.assertEqual((output / "fixture.stderr").read_bytes(), text.encode("utf-8"))
        self.assertIn(text, relay.getvalue())

    def test_timeout_stops_the_owned_descendant_group(self):
        output = self.root / "timeout"
        output.mkdir()
        ready, marker = self.root / "ready", self.root / "escaped"
        descendant = "import pathlib,sys,time;time.sleep(4);pathlib.Path(sys.argv[1]).write_text('escaped')"
        parent = ("import subprocess,pathlib,sys,time;"
                  "subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2]]);"
                  "pathlib.Path(sys.argv[3]).write_text('started');time.sleep(60)")
        result = {"commands": []}
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(subprocess.TimeoutExpired):
            prepared.execute("fixture", [sys.executable, "-c", parent, descendant,
                                         str(marker), str(ready)], root=self.root,
                             environment=os.environ.copy(), output=output, result=result, timeout=2)
        self.assertTrue(ready.exists(), "the descendant must have actually been spawned")
        time.sleep(2.3)
        self.assertFalse(marker.exists(), "the child must not escape its timed-out parent")
        self.assertTrue(json.loads((output / "result.json").read_text())["commands"][0]["timed_out"])

    def test_exited_parent_cannot_leave_stderr_descendant_unbounded(self):
        output = self.root / "orphan"
        output.mkdir()
        descendant = "import time;time.sleep(60)"
        parent = "import subprocess,sys;subprocess.Popen([sys.executable,'-c',sys.argv[1]])"
        started = time.monotonic()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(subprocess.TimeoutExpired):
            prepared.execute("fixture", [sys.executable, "-c", parent, descendant],
                             root=self.root, environment=os.environ.copy(), output=output,
                             result={"commands": []}, timeout=1)
        self.assertLess(time.monotonic() - started, 5)

    def test_unread_live_stderr_cannot_block_capture_or_the_deadline(self):
        output = self.root / "backpressure"
        output.mkdir()
        command = "import sys,time;sys.stderr.write('x' * (2 ** 21));sys.stderr.flush();time.sleep(60)"
        harness = (
            "import os,pathlib,subprocess,sys;sys.path.insert(0,sys.argv[1]);"
            "import intel_mmio_prepared as prepared\n"
            "output=pathlib.Path(sys.argv[3])\n"
            "try:\n"
            " prepared.execute('fixture',[sys.executable,'-c',sys.argv[2]],root=output,"
            " environment=os.environ.copy(),output=output,result={'commands':[]},timeout=2)\n"
            "except subprocess.TimeoutExpired: pass\n"
            "else: raise AssertionError('the sleeping child must exceed its deadline')\n"
        )
        supervisor = subprocess.Popen(
            [sys.executable, "-c", harness, str(Path(prepared.__file__).parent),
             command, str(output)], stderr=subprocess.PIPE)
        try:
            # Keep the inherited log pipe full through the deadline.
            self.assertEqual(supervisor.wait(timeout=8), 0)
            saved = json.loads((output / "result.json").read_text())["commands"][0]
            self.assertTrue(saved["timed_out"])
            self.assertEqual(saved["exit_code"], -signal.SIGKILL)
            self.assertEqual((output / "fixture.stderr").read_bytes(), b"x" * (2 ** 21))
        finally:
            if supervisor.poll() is None:
                supervisor.kill()
                result = output / "result.json"
                if result.exists():
                    pid = json.loads(result.read_text())["commands"][0].get("pid")
                    if pid is not None:
                        with contextlib.suppress(ProcessLookupError):
                            os.killpg(pid, signal.SIGKILL)
            supervisor.communicate(timeout=3)

    def test_separate_session_stderr_cannot_block_timeout_cleanup(self):
        output = self.root / "separate-session"
        output.mkdir()
        pid_file = output / "fixture.pid"
        descendant = ("import sys,time;sys.stderr.write('held stderr');"
                      "sys.stderr.flush();time.sleep(60)")
        parent = ("import pathlib,subprocess,sys;"
                  "p=subprocess.Popen([sys.executable,'-c',sys.argv[1]],"
                  "start_new_session=True);pathlib.Path(sys.argv[2]).write_text(str(p.pid))")
        harness = (
            "import os,pathlib,subprocess,sys;sys.path.insert(0,sys.argv[1]);"
            "import intel_mmio_prepared as prepared\n"
            "try:\n"
            " prepared.execute('fixture',[sys.executable,'-c',sys.argv[2],sys.argv[3],"
            "sys.argv[4]],root=pathlib.Path(sys.argv[5]),environment=os.environ.copy(),"
            "output=pathlib.Path(sys.argv[5]),result={'commands':[]},timeout=1)\n"
            "except subprocess.TimeoutExpired: pass\n"
            "else: raise AssertionError('the held stderr must exceed its deadline')\n"
        )
        supervisor = subprocess.Popen(
            [sys.executable, "-c", harness, str(Path(prepared.__file__).parent),
             parent, descendant, str(pid_file), str(output)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        try:
            stdout, stderr = supervisor.communicate(timeout=5)
            self.assertEqual(supervisor.returncode, 0, (stdout, stderr))
            saved = json.loads((output / "result.json").read_text())
            self.assertTrue(saved["commands"][0]["timed_out"])
            self.assertEqual((output / "fixture.stderr").read_text(), "held stderr")
        finally:
            if supervisor.poll() is None:
                os.killpg(supervisor.pid, signal.SIGKILL)
                supervisor.communicate(timeout=3)
            if pid_file.exists():
                # This fixture owns a separate session and sleeps for 60 s;
                # release it explicitly after the bounded supervisor check.
                try:
                    os.killpg(int(pid_file.read_text()), signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def test_interrupt_stops_the_owned_command_before_propagating(self):
        output = self.root / "interrupt"
        output.mkdir()
        ready = output / "ready.pid"
        command = ("import os,pathlib,sys,time;"
                   "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()));time.sleep(60)")
        harness = (
            "import os,pathlib,sys;sys.path.insert(0,sys.argv[1]);"
            "import intel_mmio_prepared as prepared;"
            "prepared.execute('fixture',[sys.executable,'-c',sys.argv[2],sys.argv[3]],"
            "root=pathlib.Path(sys.argv[4]),environment=os.environ.copy(),"
            "output=pathlib.Path(sys.argv[4]),result={'commands':[]},timeout=30)"
        )
        supervisor = subprocess.Popen(
            [sys.executable, "-c", harness, str(Path(prepared.__file__).parent),
             command, str(ready), str(output)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        try:
            deadline = time.monotonic() + 5
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(ready.exists(), "the owned command must actually start")
            os.kill(supervisor.pid, signal.SIGINT)
            supervisor.communicate(timeout=5)
            self.assertNotEqual(supervisor.returncode, 0)
            saved = json.loads((output / "result.json").read_text())
            self.assertIn("KeyboardInterrupt", saved["commands"][0]["error"])
            with self.assertRaises(ProcessLookupError):
                os.kill(int(ready.read_text()), 0)
        finally:
            if supervisor.poll() is None:
                os.killpg(supervisor.pid, signal.SIGKILL)
                supervisor.communicate(timeout=3)
            if ready.exists():
                try:
                    os.killpg(int(ready.read_text()), signal.SIGKILL)
                except ProcessLookupError:
                    pass


if __name__ == "__main__":
    unittest.main()
