#!/usr/bin/env python3
"""Build and execute the actual RAX Intel HVF MMIO and MSR guest controls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import tempfile

import intel_mmio_prepared as prepared

PROFILE_CASES = {"mmio": 952, "coherence": 16, "combined": 968, "vmm-startup": 9,
                 "adx": 32, "bmi1": 48, "bmi1-compat": 384, "bmi2-bit-selection": 40, "bmi2-shifts": 32, "mulx": 24, "crc32": 20, "cmov": 12, "popcnt": 12, "movbe": 12,
                 "cmpxchg8b": 12, "cmpxchg16b": 16, "entry-irq": 2, "bit-scan": 36, "bit-count": 48,
                 "implicit-multiply": 32, "implicit-divide": 80, "mxcsr": 14, "f16c": 20, "x87-control": 8, "irq-window": 3, "nmi-window": 3,
                 "packed-i32": 86, "packed-double-i32": 134, "packed-precision": 103, "packed-i32-to-fp": 73,
                 "scalar-vector-convert": 212, "scalar-fp-to-integer": 512,
                 "port-debug": 446, "halted-nmi-return": 10, "level-irq": 2, "irq-vectoring": 2, "real-mode-gp": 2,
                 "long-mode-events": 4, "long-mode-event-stack": 8,
                 "movnti": 8, "nmi-baseline": 1, "legacy-xmm": 50, "nmi-hot-entry": 1, "vex-xmm": 80,
                 "legacy-ntstore": 9, "vex-ntstore": 36, "legacy-ntload": 3, "vex-ntload": 12,
                 "xmm-lanes": 48, "vector-logic": 132,
                 "vector-compare": 104, "vector-add-sub": 328, "vector-saturating": 328,
                 "vector-min-max": 364, "vector-uniform-shifts": 792, "vector-variable-shifts": 140,
                 "vector-bit-test": 73, "packed-string": 256, "vector-unpack": 88, "vector-multiply": 229, "compat-mmio": 20,
                 "compat16-mmio": 16, "string-mmio": 60, "vector-shuffle": 11,
                 "vector-immediate-shuffle": 54, "vector-immediate-blend": 105,
                 "vector-register-blend": 513, "vector-permute-halves": 100,
                 "vector-full-permutation": 96, "vector-lane-permutation": 128,
                 "vector-narrow": 108, "vector-horizontal": 126,
                 "vector-unsigned": 87, "vector-sign": 63, "vector-absolute": 63,
                 "vector-widening": 240, "vector-aes-rounds": 68, "vector-vaes-rounds": 32,
                 "vector-aes-unary": 130, "vector-pclmul": 33, "vector-vpclmul": 16,
                 "vector-duplicate": 98, "vector-broadcast": 26, "xmm-elements": 240,
                 "control-projection": 2}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--output", type=Path, required=True, help="new report directory")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compile-only", action="store_true",
                       help="cross-build and sign; do not claim native guest execution")
    modes.add_argument("--execute-prepared", type=Path,
                       help="verify and execute the prepared report from this workflow run")
    parser.add_argument("--export-guest", action="store_true",
                        help="with --compile-only, retain the signed consumer in the report")
    parser.add_argument("--opt-level", choices=("0", "1"), default="1")
    parser.add_argument("--profile", choices=PROFILE_CASES, default="mmio")
    args = parser.parse_args()
    expected_cases = PROFILE_CASES[args.profile]
    if args.export_guest and not args.compile_only:
        parser.error("--export-guest requires --compile-only")
    root = args.repo.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    consumer = Path(__file__).with_name("intel_mmio_native_guest.rs")
    result = {"scope": __doc__, "compile_only": args.compile_only,
              "export_guest": args.export_guest, "expected_cases": expected_cases,
              "profile": args.profile, "commands": [],
              "success": False, "guest_execution_qualified": False, "error": None,
              "consumer_sha256": prepared.digest(prepared.consumer_inputs(root)),
              "consumer_sources": prepared.consumer_inputs(root),
              "script_sha256": sha(Path(__file__)),
              "support_sha256": sha(Path(prepared.__file__)),
              "github": {name: os.environ.get(name) for name in (
                  "GITHUB_REPOSITORY", "GITHUB_SHA", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT")}}
    inputs = prepared.engine_inputs(root)
    (output / "engine-source.json").write_text(json.dumps(inputs, indent=2) + "\n")
    result["engine_source_digest"] = hashlib.sha256(
        json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    environment = os.environ.copy()
    for name in list(environment):
        if name.startswith("RAX_") or name in {
                "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC_WRAPPER",
                "RUSTC_WORKSPACE_WRAPPER"}:
            environment.pop(name)
    scratch = None

    def guest_command(executable):
        output_path = str(output / "observations.jsonl")
        if args.profile not in {"mmio", "combined"}:
            return [str(executable), f"--{args.profile}", output_path]
        suffix = ["--with-coherence"] if args.profile == "combined" else []
        return [str(executable), output_path, *suffix]

    def run(label, command, timeout=60):
        return prepared.execute(label, command, root=root, environment=environment,
                                output=output, result=result, timeout=timeout)

    try:
        executable = None
        if args.execute_prepared:
            executable, description = prepared.admit(
                args.execute_prepared, inputs, result["consumer_sha256"],
                result["script_sha256"], args.profile, expected_cases)
            result["prepared"] = description
            result["executable_sha256"] = description["executable_sha256"]
            # Artifact transport does not retain executable permission.
            executable.chmod(executable.stat().st_mode | 0o100)
            run("verify-signature", ["codesign", "--verify", "--strict", str(executable)])
        run("os", ["sw_vers"])
        run("kernel", ["uname", "-a"])
        run("sdk", ["xcrun", "--sdk", "macosx", "--show-sdk-version"])
        if not args.execute_prepared:
            run("rustc", ["rustc", "+stable", "-vV"])
        run("commit", ["git", "rev-parse", "HEAD"])
        if not args.compile_only:
            run("availability", ["python3", str(root / "tools/backend/hvf/native_intel_availability.py"),
                                 "--output", str(output / "availability")], timeout=300)
            available = json.loads((output / "availability/result.json").read_text())
            assert available["hvf_vm_available"]
            assert available["probe"]["native_intel_process"]
            result["native_host"] = available["probe"]
        if not args.execute_prepared:
            with tempfile.TemporaryDirectory(prefix="rax-hvf-intel-mmio-",
                                             dir=os.environ.get("RUNNER_TEMP") or "/tmp") as tmp:
                scratch = Path(tmp)
                target = scratch / "build"
                environment.update(CARGO_TARGET_DIR=str(target), CARGO_BUILD_JOBS="2",
                                   CARGO_INCREMENTAL="0", CARGO_PROFILE_DEV_DEBUG="0",
                                   CARGO_PROFILE_DEV_OPT_LEVEL=args.opt_level,
                                   CARGO_PROFILE_DEV_OVERFLOW_CHECKS="true",
                                   CARGO_PROFILE_DEV_DEBUG_ASSERTIONS="true")
                result["build_environment"] = {name: environment[name] for name in (
                    "CARGO_BUILD_JOBS", "CARGO_INCREMENTAL", "CARGO_PROFILE_DEV_DEBUG",
                    "CARGO_PROFILE_DEV_OPT_LEVEL", "CARGO_PROFILE_DEV_OVERFLOW_CHECKS",
                    "CARGO_PROFILE_DEV_DEBUG_ASSERTIONS")}
                triple = "x86_64-apple-darwin"
                messages = run("library", ["cargo", "+stable", "build", "--locked",
                                           "--no-default-features", "--features",
                                           "all-guests,all-personalities,x86_64-suite,smir-jit,hvf,debug", "--target", triple,
                                           "--lib", "--message-format=json"], timeout=1800)
                with messages.open() as entries:
                    artifacts, dependency_dirs = prepared.cargo_libraries(entries)
                result["libraries"] = {name: {"sha256": sha(path), "bytes": path.stat().st_size}
                                       for name, path in artifacts.items()}
                result["rustc_dependency_dirs"] = [str(path) for path in dependency_dirs]
                executable = scratch / "native-mmio"
                run("consumer-build", ["rustc", "+stable", "--edition=2024", "--target", triple,
                                       str(consumer), "--extern", "rax=" + str(artifacts["rax"]),
                                       "--extern", "vm_memory=" + str(artifacts["vm_memory"]),
                                       *(f"-Ldependency={path}" for path in dependency_dirs),
                                       "-o", str(executable)], timeout=180)
                entitlements = scratch / "entitlements.plist"
                entitlements.write_bytes(plistlib.dumps({"com.apple.security.hypervisor": True}))
                run("sign", ["codesign", "--force", "--sign", "-", "--entitlements",
                             str(entitlements), "--timestamp=none", str(executable)])
                run("verify-signature", ["codesign", "--verify", "--strict", str(executable)])
                result["executable_sha256"] = sha(executable)
                assert prepared.digest(prepared.consumer_inputs(root)) == result["consumer_sha256"]
                assert sha(Path(__file__)) == result["script_sha256"]
                if args.export_guest:
                    shutil.copy2(executable, output / prepared.EXECUTABLE)
                elif not args.compile_only:
                    run("guest", guest_command(executable), timeout=900)
                    observations = prepared.observations(output / "observations.jsonl", expected_cases)
                    result["cases"] = len(observations)
                    result["guest_execution_qualified"] = True
        else:
            if sha(executable) != result["executable_sha256"]:
                raise ValueError("prepared executable changed before execution")
            run("guest", guest_command(executable), timeout=900)
            result["cases"] = len(prepared.observations(output / "observations.jsonl", expected_cases))
            result["guest_execution_qualified"] = True
        assert prepared.engine_inputs(root) == inputs
        assert prepared.digest(prepared.consumer_inputs(root)) == result["consumer_sha256"]
        assert sha(Path(__file__)) == result["script_sha256"]
        assert sha(Path(prepared.__file__)) == result["support_sha256"]
        if args.export_guest:
            prepared.export_description(output, result)
        result["engine_inputs_unchanged"] = len(inputs)
        result["success"] = True
    except (OSError, ValueError, KeyError, TypeError, AssertionError, RuntimeError, subprocess.TimeoutExpired) as error:
        result["success"] = False
        result["error"] = repr(error)
    finally:
        result["owned_build_removed"] = scratch is None or not scratch.exists()
        prepared.save(output / "result.json", result)
    print(json.dumps({name: result[name] for name in (
        "success", "guest_execution_qualified", "owned_build_removed", "error")}))
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
