#!/usr/bin/env python3
"""Extract Hexagon issue slots and HVX resource requirements from pinned LLVM instruction itineraries.

Inputs are the llvm/lib/Target/Hexagon directories of llvmorg-7.1.0
(University of Illinois/NCSA) and llvmorg-22.1.8 (Apache-2.0 WITH
LLVM-exception). Only the former has V4 scheduling definitions.
Generation is offline and independent of installed LLVM tools.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import re
import textwrap

HERE = Path(__file__).resolve().parent
REVISIONS = (4, 5, 55, 60, 62, 65, 66, 67, 68, 69)
PINS = {
    (7, "InstrInfo"): "ac5192a3e5f5c6290bdf15990824a176dcf17f89e9aa1e5f80e7da2d514cab13",
    (7, "IICScalar"): "7fab92c4623f5405688fa1292bf3c78a3633362879d4bb8d59ad8e18fb5b50a7",
    (22, "InstrInfo"): "ba4c4403610b83161abc786a47d84a2dce92cd4199fd7aabf8996a24209caddf",
    (22, "IICScalar"): "bd66529f1a315606691a14ac06549354650f05d0136b5af5e204414c453468dc",
    (22, "IICHVX"): "a5f746dd11561782af1d62b9db6d75cefead5fb4cc59f64af9d8eac93bc8ccf5",
}


def source(directory: Path, release: int, name: str) -> str:
    path = directory / f"HexagonDep{name}.td"
    data = path.read_bytes()
    if sha256(data).hexdigest() != PINS[release, name]:
        raise SystemExit(f"unexpected LLVM {release} input: {path}")
    return data.decode()


def inventory(kind: str) -> dict[str, int]:
    versions = {}
    for line in (HERE / f"{kind}_versions.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        version, *tags = line.split()
        for tag in tags:
            if tag in versions:
                raise SystemExit(f"duplicate {kind} instruction {tag}")
            versions[tag] = int(version)
    return versions


def itineraries(definitions: str) -> dict[str, str]:
    result = {}
    for tag, body in re.findall(r"(?ms)^def (\w+) : HInst<(.*?)^\}", definitions):
        if match := re.search(r"\b(tc_\w+),\s*Type\w+", body):
            result[tag] = match[1]
    return result


def stages(table: str, kind: str, revision: int) -> dict[str, tuple[tuple[str, ...], ...]]:
    marker = f"class Dep{kind}ItinV{revision} {{"
    if marker not in table:
        raise SystemExit(f"missing {marker}")
    body = table.split(marker, 1)[1].split("}", 1)[0]
    rows = re.split(r"InstrItinData\s*<(tc_\w+),", body)
    result = {}
    for name, row in zip(rows[1::2], rows[2::2], strict=True):
        units = re.findall(r"InstrStage<\s*1\s*,\s*\[([^\]]+)\]", row)
        result[name] = tuple(tuple(unit.strip() for unit in stage.split(",")) for stage in units)
    return result


def read_profiles(old: Path, current: Path):
    info = {7: itineraries(source(old, 7, "InstrInfo")),
            22: itineraries(source(current, 22, "InstrInfo"))}
    for kind in ("Scalar", "HVX"):
        tables = {22: source(current, 22, "IIC" + kind)}
        if kind == "Scalar":
            tables[7] = source(old, 7, "IICScalar")
        schedules = {
            v: stages(tables[7 if v == 4 else 22], kind, v)
            for v in REVISIONS if kind == "Scalar" or v >= 60
        }
        for tag, minimum in inventory(kind.lower()).items():
            # The two V73 forms remain represented in the decoder enum but
            # have no legal slots in any of the public CPU profiles.
            profile = {}
            for v, schedule in schedules.items():
                if v < minimum:
                    continue
                tc = info[7 if v == 4 else 22].get(tag)
                if not schedule.get(tc):
                    raise SystemExit(f"missing V{v} itinerary for {tag} ({tc})")
                profile[v] = schedule[tc]
            if not profile and minimum <= REVISIONS[-1]:
                raise SystemExit(f"no issue information for {tag}")
            yield tag, profile


def core_mask(stage: tuple[str, ...]) -> int:
    if any(not re.fullmatch("SLOT[0-3]", resource) for resource in stage):
        raise SystemExit(f"invalid core stage {stage}")
    return sum(1 << int(resource[-1]) for resource in stage)


def arms(groups) -> str:
    lines = []
    for value, tags in sorted(groups.items()):
        # Keep names as an exhaustive match. A new opcode will not compile
        # until it has an itinerary, independent of enum numbering.
        pattern = textwrap.fill(" | ".join(sorted(tags)), width=96,
                                initial_indent="        ", subsequent_indent="        ",
                                break_long_words=False, break_on_hyphens=False)
        lines.append(f"{pattern}\n            => {value},")
    return "\n".join(lines)


def vector_issue(stages: tuple[tuple[str, ...], ...]) -> str:
    """Check all issue stages, including VMEMU's extra core slot."""
    port = "None"
    if stages and stages[0] == ("SLOT1",):
        if stages[1:] not in ((("CVI_LD",), ("CVI_XLANE",)),
                              (("CVI_ST",), ("CVI_XLANE",))):
            raise SystemExit(f"unknown unaligned itinerary {stages}")
        port, stages = "Unaligned", stages[2:]
    elif stages and stages[0] in (("CVI_LD",), ("CVI_ST",)):
        port = "Load" if stages[0] == ("CVI_LD",) else "Store"
        stages = stages[1:]
    choices = {
        (): "Free",
        ("CVI_MPY0", "CVI_MPY1", "CVI_SHIFT", "CVI_XLANE"): "Any",
        ("CVI_MPY01", "CVI_XLSHF"): "EitherPair",
        ("CVI_SHIFT",): "Shift",
        ("CVI_XLANE",): "Permute",
        ("CVI_XLSHF",): "ShiftPermute",
        ("CVI_MPY0", "CVI_MPY1"): "Multiply",
        ("CVI_MPY01",): "BothMultiply",
        ("CVI_ALL",): "All",
    }
    if len(stages) > 1 or (stages and stages[0] not in choices):
        raise SystemExit(f"unknown HVX compute itinerary {stages}")
    unit = choices[stages[0] if stages else ()]
    return f"(Compute::{unit}, Port::{port})"


def vector_arms(profiles) -> str:
    groups = defaultdict(list)
    for tag in inventory("hvx"):
        previous = expression = None
        for revision, resources in profiles[tag].items():
            value = vector_issue(resources[1:])
            if value != previous:
                expression = (value if previous is None else
                              f"if revision >= {revision} {{ {value} }} else {{ {expression} }}")
                previous = value
        groups[expression].append(tag)
    return arms(groups)


def narrow_companions(definitions: str) -> str:
    """V69 HVX p.259. Check instruction classes, not allocated units.

    A VMEM operation can occupy an ALU or permute unit without itself
    being an ALU or permute instruction. For ALU operations count source
    operands, including an accumulator but excluding a scalar guard.
    isHVXALU2SRC is also set on unary vabs/vnot, so use the operand list.
    """
    bodies = dict(re.findall(r"(?ms)^def (\w+) : HInst<(.*?)^\}", definitions))
    groups = defaultdict(list)
    for tag in inventory("hvx"):
        body = bodies[tag]
        if "let hasUnaryRestriction = 1;" in body:
            groups["NarrowPeer::Shift"].append(tag)
        elif re.search(r"\bTypeCVI_VP(?:_VS)?>", body):
            groups["NarrowPeer::Conflict"].append(tag)
        elif re.search(r"\bTypeCVI_VA(?:_DV)?>", body):
            inputs = re.search(r"\(ins (.*?)\)", body)[1]
            count = len(re.findall(r"\bHvx[WQV]R:", inputs))
            if count == 0:
                raise SystemExit(f"unknown HVX ALU operand shape in {tag}")
            if count > 1:
                groups["NarrowPeer::Conflict"].append(tag)
    if len(groups["NarrowPeer::Shift"]) != 4 or len(groups["NarrowPeer::Conflict"]) != 199:
        raise SystemExit("unexpected V69 narrowing shift restrictions")
    return arms(groups)


def vector_dependencies(definitions: str) -> str:
    """V69 HVX §§4.2, 6.2 and 6.7. Score actual Q writes and V accumulators.

    TableGen marks conditional += as accumulating but omits conditional
    -=. Both belong to the same conditional accumulate class (p.81).
    Ordinary read/modify instructions such as vinsert are not accumulators.
    """
    bodies = dict(re.findall(r"(?ms)^def (\w+) : HInst<(.*?)^\}", definitions))
    groups = defaultdict(list)
    for tag in inventory("hvx"):
        body = bodies[tag]
        outputs = body.split("(ins", 1)[0]
        if "HvxQR:" in outputs:
            field = re.search(r"HvxQR:\$Q([dxe])4\b", outputs)
            if field is None:
                raise SystemExit(f"unknown Q output in {tag}")
            groups[f"Dependency::Predicate(b'{field[1]}')"].append(tag)
        elif "let isAccumulator = 1;" in body or re.search(r"\$Vx32\.[bhw] -= ", body):
            if "HvxWR:$Vxx32" in outputs:
                groups["Dependency::Pair"].append(tag)
            elif "HvxVR:$Vx32" in outputs:
                groups["Dependency::Single"].append(tag)
            elif not tag.startswith("V6_vscatter"):
                raise SystemExit(f"unknown accumulator in {tag}")
    if sorted(map(len, groups.values())) != [2, 22, 35, 36, 44]:
        raise SystemExit("unexpected HVX predicate or accumulator output counts")
    return arms(groups)


def store_restrictions(legacy: str, current: str) -> str:
    """Cross-check scalar slot-one exclusions in the two pinned scheduling inputs."""
    scalar = inventory("scalar")

    def restricted(definitions: str) -> set[str]:
        bodies = dict(re.findall(r"(?ms)^def (\w+) : HInst<(.*?)^\}", definitions))
        return {tag for tag in scalar
                if "isRestrictNoSlot1Store = 1;" in bodies.get(tag, "")}

    old, new = restricted(legacy), restricted(current)
    if old != new or len(new) != 159:
        raise SystemExit(f"unexpected scalar slot-one store restrictions: "
                         f"LLVM 7 {len(old)}, LLVM 22 {len(new)}, changed {sorted(old ^ new)}")
    return arms({"true": new})


def generate(profiles, definitions: str, legacy: str) -> str:
    groups = defaultdict(list)
    for tag, profile in profiles.items():
        changes = []
        for revision, resources in profile.items():
            mask = core_mask(resources[0])
            if not changes or changes[-1][1] != mask:
                changes.append((revision, mask))
        expression = f"0b{changes[0][1]:04b}" if changes else "0"
        for revision, mask in changes[1:]:
            expression = f"if revision >= {revision} {{ 0b{mask:04b} }} else {{ {expression} }}"
        groups[expression].append(tag)
    return f"""// Generated by tools/generators/hexagon/gen_issue.py. Do not edit by hand.
// LLVM 7.1.0 and 22.1.8 core issue units, after revision admission.
// Bit n permits slot n. Extenders are handled before slot assignment.
fn core_slots(opcode: Opcode, revision: u16) -> u8 {{
    use Opcode::*;
    match opcode {{
{arms(groups)}
    }}
}}

// LLVM isRestrictNoSlot1Store on scalar opcodes. The HVX memory
// port table separately describes vector and mixed pairs.
fn excludes_slot_one_store(opcode: Opcode) -> bool {{
    use Opcode::*;
    match opcode {{
{store_restrictions(legacy, definitions)}
        _ => false,
    }}
}}

// One alternative per compute class must fit alongside the memory ports.
fn vector_issue(opcode: Opcode, revision: u16) -> Option<(Compute, Port)> {{
    use Opcode::*;
    Some(match opcode {{
{vector_arms(profiles)}
        _ => return None,
    }})
}}

// V69 HVX p.259. Three-input shifts exclude permutes and non-unary ALUs.
fn narrow_peer(opcode: Opcode) -> NarrowPeer {{
    use Opcode::*;
    match opcode {{
{narrow_companions(definitions)}
        _ => NarrowPeer::Other,
    }}
}}

fn vector_dependency(opcode: Opcode) -> Dependency {{
    use Opcode::*;
    match opcode {{
{vector_dependencies(definitions)}
        _ => Dependency::None,
    }}
}}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llvm7", required=True, type=Path)
    parser.add_argument("--llvm22", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    profiles = dict(read_profiles(args.llvm7, args.llvm22))
    data = generate(profiles, source(args.llvm22, 22, "InstrInfo"),
                    source(args.llvm7, 7, "InstrInfo"))
    args.out.write_text(data)
    print(f"{len(profiles)} opcodes, {sum(map(len, profiles.values()))} available revision/opcode combinations")


if __name__ == "__main__":
    main()
