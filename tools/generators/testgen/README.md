# Test generators

Generator programs live outside `tests/` so generated output, executable test
suites, and generator implementation have distinct ownership.

`arm_structure.py` is the historical handwritten ARM tree generator. Its
required `structure.json` input in `tests/suites/isa/arm/` is not tracked, so it
is retained for provenance but is not currently a complete regeneration command.

The other programs correct or check single expectations of that tree. None of
them regenerates it or calls RAX to get expected values:

| Program | Expectations | Record |
|---|---|---|
| `a64_conversion_expectations.py` | Two conversion cases | [Half-precision admission](../../../docs/development/a64-half-admission/README.md) |
| `a64_signed_pac_expectations.py` | `LDRAA` and `LDRAB` with a reserved size; only checks | [Signed PAC size](../../../docs/development/a64-signed-pac-size/README.md) |
| `a64_sve_dot_expectations.py` | A subset of SVE `SDOT` and `UDOT` | [SVE profile](../../../docs/development/a64-sve-profile/README.md) |
| `a64_sysreg_expectations.py` | Two writes of read-only ID registers | [EL0 ID policy](../../../docs/development/a64-el0-id-policy/README.md) |
| `a64_tag_offset_expectations.py` | `ADDG` and `SUBG` with a nonzero `op3` | [Tag offset `op3`](../../../docs/development/a64-tag-offset-op3/README.md) |

`test_a64_sysreg_expectations.py` tests the system-register program.
