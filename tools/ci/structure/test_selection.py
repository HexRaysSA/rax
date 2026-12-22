"""Regression tests for comparing isolated builds with their selectors."""

import unittest

from selection import problems, selections


def arm_build():
    return {
        "rax-isa-arm": set(),
        "rax-model-arm": {"decoder"},
        "rax-model-riscv": set(),
        "rax-smir": {"guest-arm"},
        "rax-user-core": set(),
        "rax-vm": {"guest-arm"},
    }


class SelectionTests(unittest.TestCase):
    def test_matching_build_has_no_problems(self):
        self.assertEqual(problems(arm_build(), {"arm"}, set()), [])

    def test_unrequested_cpu_is_reported(self):
        packages = arm_build() | {"rax-isa-hexagon": set()}
        self.assertEqual(
            problems(packages, {"arm"}, set()), ["CPUs: missing [], unexpected ['hexagon']"]
        )

    def test_unrequested_decoder_is_reported(self):
        packages = arm_build() | {"rax-model-riscv": {"decoder"}}
        self.assertEqual(
            problems(packages, {"arm"}, set()), ["decoders: missing [], unexpected ['riscv']"]
        )

    def test_unrequested_personality_is_reported(self):
        packages = arm_build() | {"rax-user-linux": set()}
        self.assertEqual(
            problems(packages, {"arm"}, set()),
            ["personalities: missing [], unexpected ['linux']"],
        )

    def test_selector_must_reach_each_engine_crate(self):
        packages = arm_build() | {"rax-vm": set(), "rax-smir": {"guest-arm", "guest-x86_64"}}
        self.assertEqual(
            problems(packages, {"arm"}, set()),
            [
                "rax-smir guests: missing [], unexpected ['x86_64']",
                "rax-vm guests: missing ['arm'], unexpected []",
            ],
        )

    def test_every_selector_combination_is_covered(self):
        selected = {features: (guests, names) for features, guests, names in selections()}
        self.assertEqual(len(selected), 256)
        self.assertEqual(
            selected[("guest-ebpf", "user-darwin")], ({"ebpf", "arm", "x86_64"}, {"darwin"})
        )


if __name__ == "__main__":
    unittest.main()
