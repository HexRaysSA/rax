#!/usr/bin/env python3
import argparse
import ast
import dataclasses
import hashlib
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import urllib.request

QEMU_REF_DEFAULT = "v9.0.0"
QEMU_BASE = "https://raw.githubusercontent.com/qemu/qemu/{ref}/target/hexagon/"

IMPORT_FILES = [
    "allidefs.def",
    "branch.idef",
    "ldst.idef",
    "compare.idef",
    "mpy.idef",
    "alu.idef",
    "float.idef",
    "shift.idef",
    "system.idef",
    "subinsns.idef",
    "allext.idef",
    "macros.def",
    "allext_macros.def",
    "allextenc.def",
    "encode.def",
    "encode_pp.def",
    "encode_subinsn.def",
]

MMVEC_FILES = [
    "mmvec/encode_ext.def",
    "mmvec/ext.idef",
    "mmvec/macros.def",
]

ROOT_FILES = [
    "gen_semantics.c",
]

ISA_ATTRS = {
    "A_ARCHV2": 4,
    "A_ARCHV3": 4,
    "A_ARCHV4": 4,
    "A_ARCHV5": 5,
    "A_ARCHV55": 55,
    "A_ARCHV60": 60,
    "A_ARCHV62": 62,
    "A_ARCHV65": 65,
    "A_ARCHV66": 66,
    "A_ARCHV67": 67,
    "A_ARCHV68": 68,
    "A_ARCHV69": 69,
}

ENC_MACRO_HEADER = """\
#define DEF_ENC32(TAG, ENCSTR) ENC32(TAG, ENCSTR)
#define DEF_ENC_SUBINSN(TAG, CLASS, ENCSTR) ENCSUB(TAG, CLASS, ENCSTR)
#define DEF_EXT_ENC(TAG, CLASS, ENCSTR) ENCEXT(TAG, CLASS, ENCSTR)
"""


@dataclasses.dataclass(frozen=True)
class EncodingDef:
    tag: str
    enc: str
    enc_class: str
    bits_len: int
    mask: int
    value: int
    fields: dict


def fetch_file(url: str, dest: pathlib.Path, force: bool) -> None:
    if dest.exists() and not force:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as resp:
        dest.write_bytes(resp.read())


def ensure_qemu_files(ref: str, out_dir: pathlib.Path, force: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_path = out_dir / "REF"
    if ref_path.exists() and not force:
        existing = ref_path.read_text().strip()
        if existing != ref:
            raise SystemExit(
                f"qemu ref mismatch: have {existing}, want {ref}. Use --force to refresh."
            )
    ref_path.write_text(ref)

    base = QEMU_BASE.format(ref=ref)
    for name in ROOT_FILES:
        fetch_file(base + name, out_dir / name, force)

    imported = out_dir / "imported"
    for name in IMPORT_FILES:
        fetch_file(base + "imported/" + name, imported / name, force)
    for name in MMVEC_FILES:
        fetch_file(base + "imported/" + name, imported / name, force)


def run_gen_semantics(qemu_dir: pathlib.Path, out_dir: pathlib.Path) -> pathlib.Path:
    gen_semantics_c = qemu_dir / "gen_semantics.c"
    gen_semantics_bin = out_dir / "gen_semantics"
    cmd = [
        "cc",
        "-O2",
        "-I",
        str(qemu_dir),
        "-o",
        str(gen_semantics_bin),
        str(gen_semantics_c),
    ]
    subprocess.run(cmd, check=True)
    semantics_path = out_dir / "semantics_generated.pyinc"
    subprocess.run([str(gen_semantics_bin), str(semantics_path)], check=True)
    return semantics_path


def parse_quoted(line: str) -> str:
    start = line.find('"')
    if start < 0:
        return ""
    end = line.find('"', start + 1)
    if end < 0:
        return ""
    return line[start + 1 : end]


def parse_attributes(semantics_path: pathlib.Path) -> dict:
    attrs = {}
    lines = semantics_path.read_text().splitlines()
    idx = 0
    while idx < len(lines):
        if lines[idx].lstrip().startswith("ATTRIBUTES("):
            if idx + 2 >= len(lines):
                break
            tag_line = lines[idx + 1].strip()
            attr_line = lines[idx + 2].strip()
            tag = parse_quoted(tag_line)
            attr_blob = parse_quoted(attr_line)
            attr_blob = (
                attr_blob.replace("ATTRIBS", "")
                .replace("(", "")
                .replace(")", "")
                .strip()
            )
            if attr_blob:
                attr_list = [part.strip() for part in attr_blob.split(",") if part.strip()]
            else:
                attr_list = []
            attrs[tag] = attr_list
        idx += 1
    return attrs


def scalar_result_fields(semantics_path: pathlib.Path, *, pair: bool = False) -> dict[str, str]:
    """Get scalar register destinations from the assignment, never an address update.

    V68 PRM §§5.6, 10.10 exclude pair results and address writeback. The
    imported syntax uses Rd32 for ordinary destinations and Rx32 or Ry32
    for read/modify/write destinations. Paired names have doubled letters.
    The Python parser concatenates adjacent strings emitted by the C macros.
    """
    letters = r"([dxy])\1" if pair else r"([dxy])"
    lhs = re.compile(r"(?:if \([^)]+\) )?R" + letters + r"(?:\.[LH])?32(?=,|[-+^&|]?=)")
    fields = {}
    for statement in ast.parse(semantics_path.read_text()).body:
        call = statement.value
        if call.func.id != "SEMANTICS":
            continue
        tag, syntax = (ast.literal_eval(arg) for arg in call.args[:2])
        result = lhs.match(syntax)
        if result:
            fields[tag] = result[1]
    return fields


def hvx_pair_fields(semantics_path: pathlib.Path) -> dict[str, str]:
    """Collect every double-vector operand, including accumulator and offset pairs."""
    pairs = {}
    for statement in ast.parse(semantics_path.read_text()).body:
        call = statement.value
        if call.func.id != "SEMANTICS":
            continue
        tag, syntax = (ast.literal_eval(arg) for arg in call.args[:2])
        fields = set(re.findall(r"V([a-z])\1\d+", syntax))
        if fields:
            pairs[tag] = "".join(sorted(fields))
    return pairs


def hvx_result_fields(semantics_path: pathlib.Path) -> dict[str, str]:
    """Decode single, paired and two independent HVX output registers."""
    result = {}
    lhs = re.compile(r"^(?:if \([^)]*\) )?V(dd|d|xx|x)32")
    for statement in ast.parse(semantics_path.read_text()).body:
        call = statement.value
        if call.func.id != "SEMANTICS":
            continue
        tag, syntax = (ast.literal_eval(arg) for arg in call.args[:2])
        if match := lhs.match(syntax):
            result[tag] = match[1]
        elif syntax.startswith(("vdeal(Vy32,Vx32,", "vshuff(Vy32,Vx32,")):
            # Os bit zero selects Vx (0) or Vy (1).
            result[tag] = "xy"
    return result


def scalar_predicate_producers(semantics_path: pathlib.Path) -> dict[str, str]:
    """Predicate-only assignments that can feed another slot (V68 §6.1.4).

    Excludes multi-output instructions, store-conditional, implicit writes
    (decbin and loop setup), and tlbmatch per its instruction restrictions.
    Compound and duplex compares are represented explicitly by the decoder.
    """
    fields = {}
    for statement in ast.parse(semantics_path.read_text()).body:
        call = statement.value
        if call.func.id == "SEMANTICS":
            tag, syntax = (ast.literal_eval(arg) for arg in call.args[:2])
            if syntax.startswith("Pd4=") and tag != "A4_tlbmatch":
                fields[tag] = "d"
    return fields


def scalar_predicate_data_fields(semantics_path: pathlib.Path) -> dict[str, str]:
    """Ordinary predicate bytes used as data, not as assignment guards.

    V68 §3.3.1. Only classify explicit RHS inputs of unguarded assignments.
    In particular, do not infer an old read from an unknown .new form.
    """
    sources = {}
    for statement in ast.parse(semantics_path.read_text()).body:
        call = statement.value
        if call.func.id != "SEMANTICS":
            continue
        tag, syntax = (ast.literal_eval(arg) for arg in call.args[:2])
        if syntax.startswith("if ") or ".new" in syntax:
            continue
        rhs = syntax.partition("=")[2]
        fields = sorted(set(re.findall(r"\bP([stuv])4\b", rhs)))
        if fields:
            sources[tag] = "".join(fields)
    return sources


def scalar_alu_predicates(semantics_path: pathlib.Path) -> dict[str, tuple[bool, bool]]:
    """Extract Pu guards for ALU writes, including pairs and .new consumers.

    The memory decoder supplies Pt/Pv itself. Pu guards come from the complete
    assignment syntax, independent of how the lifter computes the result.
    """
    lhs = re.compile(r"if \((!?)Pu4(\.new)?\) R(?:d|dd|x|xx|y|yy)32(?=[,=])")
    guards = {}
    for statement in ast.parse(semantics_path.read_text()).body:
        call = statement.value
        if call.func.id == "SEMANTICS":
            tag, syntax = (ast.literal_eval(arg) for arg in call.args[:2])
            match = lhs.match(syntax)
            if match:
                guards[tag] = (not match[1], bool(match[2]))
    return guards


def preprocess_encodings(imported_dir: pathlib.Path) -> str:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        macro_path = tmp / "enc_macros.h"
        macro_path.write_text(ENC_MACRO_HEADER)
        enc_def = imported_dir / "encode.def"
        cmd = [
            "cc",
            "-E",
            "-P",
            "-x",
            "c",
            "-I",
            str(imported_dir),
            "-include",
            str(macro_path),
            str(enc_def),
        ]
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        return proc.stdout


def iter_macro_calls(text: str, macro: str, has_class: bool):
    needle = macro + "("
    idx = 0
    while True:
        start = text.find(needle, idx)
        if start < 0:
            break
        idx = start + len(needle)
        while idx < len(text) and text[idx].isspace():
            idx += 1
        tag_start = idx
        while idx < len(text) and text[idx] != ",":
            idx += 1
        tag = text[tag_start:idx].strip()
        if idx >= len(text) or text[idx] != ",":
            continue
        idx += 1
        enc_class = None
        if has_class:
            while idx < len(text) and text[idx].isspace():
                idx += 1
            cls_start = idx
            while idx < len(text) and text[idx] != ",":
                idx += 1
            enc_class = text[cls_start:idx].strip()
            if idx >= len(text) or text[idx] != ",":
                continue
            idx += 1
        parts = []
        while idx < len(text):
            while idx < len(text) and text[idx].isspace():
                idx += 1
            if idx >= len(text):
                break
            if text[idx] == ")":
                idx += 1
                break
            if text[idx] == '"':
                idx += 1
                lit_start = idx
                while idx < len(text) and text[idx] != '"':
                    if text[idx] == "\\":
                        idx += 2
                        continue
                    idx += 1
                parts.append(text[lit_start:idx])
                if idx < len(text) and text[idx] == '"':
                    idx += 1
                continue
            idx += 1
        enc = "".join(parts)
        if enc:
            yield tag, enc, enc_class


def parse_encoding_defs(text: str) -> list[EncodingDef]:
    encs = []
    for tag, enc, _cls in iter_macro_calls(text, "ENC32", has_class=False):
        encs.append(build_encoding(tag, enc, "NORMAL"))
    for tag, enc, cls in iter_macro_calls(text, "ENCSUB", has_class=True):
        encs.append(build_encoding(tag, enc, cls))
    for tag, enc, cls in iter_macro_calls(text, "ENCEXT", has_class=True):
        encs.append(build_encoding(tag, enc, cls))
    return encs


def build_encoding(tag: str, enc: str, enc_class: str) -> EncodingDef:
    pattern = enc.replace(" ", "")
    bits_len = len(pattern)
    if bits_len not in (32, 13):
        raise SystemExit(f"unexpected pattern length {bits_len} for {tag}: {enc}")
    mask = 0
    value = 0
    fields: dict[str, list[int]] = {}
    for idx, ch in enumerate(pattern):
        bit = bits_len - 1 - idx
        if ch == "0" or ch == "1":
            mask |= 1 << bit
            if ch == "1":
                value |= 1 << bit
        elif ch == "-" or ch == ".":
            continue
        else:
            if ch == "P":
                continue
            fields.setdefault(ch, []).append(bit)
    return EncodingDef(
        tag=tag,
        enc=enc,
        enc_class=enc_class,
        bits_len=bits_len,
        mask=mask,
        value=value,
        fields=fields,
    )


def sanitize_tag(tag: str) -> str:
    # Rust enum variants can't include '.' or '-' etc. Replace invalid chars with '_'.
    sanitized = re.sub(r"[^A-Za-z0-9_]", "_", tag)
    if not sanitized[0].isalpha() and sanitized[0] != "_":
        sanitized = "_" + sanitized
    return sanitized


def revision_inventory(
    family: str, expected: set[str], allowed: set[int],
) -> tuple[dict[str, int], list[str]]:
    """Every imported tag must have one explicit minimum, including V4."""
    lines = pathlib.Path(__file__).with_name(f"{family}_versions.txt").read_text().splitlines()
    versions = {}
    valid = {str(version) for version in allowed}
    for line in lines:
        if not line or line.startswith("#"):
            continue
        version, *tags = line.split()
        if not tags or version not in valid:
            raise SystemExit(f"bad {family} version row: {line}")
        for tag in tags:
            if tag in versions:
                raise SystemExit(f"duplicate {family} version for {tag}")
            versions[tag] = int(version)
    if versions.keys() != expected:
        delta = sorted(versions.keys() ^ expected)
        raise SystemExit(f"{family} version inventory mismatch: {delta}")
    return versions, lines


def scalar_overflow_writers(semantics_path: pathlib.Path, encs: list[EncodingDef]) -> set[str]:
    """V69 §3.3.5. Include implicit saturation and saturating shift helpers.

    Some scalar operations (satb, vcrotate, vacsh, etc.) set USR.OVF
    without spelling :sat. Conversely an HVX :sat never sets scalar OVF.
    Verify the resulting set independently against LLVM's USR_OVF defs.
    """
    scalar = {enc.tag for enc in encs if enc.enc_class != "EXT_mmvec"}
    writers = set()
    for statement in ast.parse(semantics_path.read_text()).body:
        call = statement.value
        if call.func.id != "SEMANTICS":
            continue
        tag, syntax, body = (ast.literal_eval(arg) for arg in call.args[:3])
        if tag in scalar and (":sat" in syntax or "fSAT" in body):
            writers.add(tag)
    return writers


def scalar_fp_operation(tag: str) -> bool:
    # Immediate constructors assemble bits, and the two partial products
    # are integer operations. None of these issue on the floating-point unit.
    return tag.startswith("F2_") and tag not in {
        "F2_sfimm_p", "F2_sfimm_n", "F2_dfimm_p", "F2_dfimm_n",
        "F2_dfmpyll", "F2_dfmpylh",
    }


def extension_fields(
    semantics_path: pathlib.Path, encs: list[EncodingDef],
) -> dict[str, tuple[str, bool]]:
    """Identify the one extendable operand, even for two-immediate forms."""
    encodings = {enc.tag: enc for enc in encs}
    result = {}
    for statement in ast.parse(semantics_path.read_text()).body:
        call = statement.value
        if call.func.id != "SEMANTICS":
            continue
        tag, _, semantics = (ast.literal_eval(arg) for arg in call.args)
        if tag not in encodings or "IMMEXT(" not in semantics:
            continue
        targets = re.findall(r"f(MUST_)?IMMEXT\(([rsuRSU])iV\)", semantics)
        if len(targets) != 1:
            raise SystemExit(f"{tag}: ambiguous extension target {targets}")
        required, target = targets[0]
        field = "i" if target.islower() else "I"
        if len(encodings[tag].fields.get(field, [])) < 6:
            raise SystemExit(f"{tag}: missing low six bits of {field}")
        result[tag] = (field, bool(required))
    return result


def llvm_extension_target(tag: str, definition: str) -> tuple[str, bool] | None:
    # V69 §10.9. LLVM uses a separate absolute spelling for the same
    # GP-relative bits. Its GP definition names the operand but leaves
    # isExtendable clear so a prefix cannot silently discard GP in source.
    gp = tag.endswith("gp") and "(gp+#$Ii)" in definition
    if "let isExtendable = 1;" not in definition and not gp:
        return None
    operands = re.search(r"\(outs(.*?)\),\s*\(ins(.*?)\)", definition, re.S)
    index = re.search(r"let opExtendable = (\d+);", definition)
    if not operands or not index:
        raise SystemExit(f"{tag}: missing LLVM extension operand")
    names = re.findall(r"\$(\w+)", ",".join(operands.groups()))
    name = names[int(index[1])]
    if name not in ("Ii", "II"):
        raise SystemExit(f"{tag}: unexpected LLVM extension field {name}")
    return name[1], "let isExtended = 1;" in definition


def scalar_minimum_versions(
    encs: list[EncodingDef], tables: list[pathlib.Path] | None, overflow: set[str],
    extensions: dict[str, tuple[str, bool]],
) -> dict[str, int]:
    """The oldest retained LLVM predicates and the current ones are complementary."""
    expected = {enc.tag for enc in encs if enc.enc_class != "EXT_mmvec"}
    versions, lines = revision_inventory("scalar", expected, set(ISA_ATTRS.values()) | {73})
    if tables is None:
        return versions

    sources = []
    for path, release in zip(tables, ("7.1.0", "22.1.8"), strict=True):
        source = path.read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        if f"# {release} SHA-256 {digest}" not in lines:
            raise SystemExit(f"unexpected LLVM {release} HexagonDepInstrInfo.td SHA-256: {digest}")
        sources.append(dict(re.findall(r"(?ms)^def (\w+) : HInst<(.*?)^\}", source.decode())))
    old, current = sources
    for tag, version in versions.items():
        if tag not in current:
            raise SystemExit(f"{tag}: missing LLVM instruction")
        if (tag in overflow) != ("let Defs = [USR_OVF];" in current[tag]):
            raise SystemExit(f"{tag}: scalar overflow classification differs from LLVM")
        if scalar_fp_operation(tag) != ("let isFP = 1;" in current[tag]):
            raise SystemExit(f"{tag}: floating-point classification differs from LLVM")
        minimum = 4
        for definitions in sources:
            if tag in definitions and llvm_extension_target(tag, definitions[tag]) != extensions.get(tag):
                raise SystemExit(f"{tag}: extension field or requirement differs from LLVM")
            for predicates in re.findall(r"Requires<\[(.*?)\]>", definitions.get(tag, "")):
                for predicate in predicates.split(","):
                    predicate = predicate.strip()
                    # These optional extensions have no separate RAX selector.
                    if predicate in {"UseAudio", "UseCompound", "UseCabac"}:
                        continue
                    match = re.fullmatch(r"HasV(\d+)", predicate)
                    if not match:
                        raise SystemExit(f"{tag}: unknown LLVM feature {predicate}")
                    minimum = max(minimum, int(match[1]))
        if tag not in old and minimum < 66:
            raise SystemExit(f"{tag}: unverified pre-V66 minimum")
        if minimum != version:
            raise SystemExit(f"{tag}: inventory requires V{version}, LLVM requires V{minimum}")
    return versions


def add_hvx_float(
    encs: list[EncodingDef], results: dict[str, str], pairs: dict[str, str],
    source: pathlib.Path | None,
) -> list[str]:
    """Supplement QEMU 9's integer-only map with the vendor HVX FP map."""
    rows = pathlib.Path(__file__).with_name("hvx_float.txt").read_text().splitlines()
    if source is not None:
        data = source.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if f"# SHA-256 {digest}" not in rows:
            raise SystemExit(f"unexpected encode_ext.def SHA-256: {digest}")
        # V6_vunpackob uses ICLASS_CJ instead of spelling out bits 31:28.
        # The pinned encode_pp.def defines that class as binary 0001.
        definitions = data.decode().replace('ICLASS_CJ"', '"0001')
        vendor = dict(re.findall(r'DEF_ENC\(\s*(V6_\w+),\s*"([^"]+)"', definitions))
    index = {enc.tag: i for i, enc in enumerate(encs)}
    added = []
    for row in rows:
        if not row or row.startswith("#"):
            continue
        tag, pattern, result, pair = row.split()
        if source is not None and vendor.get(tag, "").replace(" ", "") != pattern:
            raise SystemExit(f"{tag}: encoding differs from Qualcomm encode_ext.def")
        enc = build_encoding(tag, pattern, "EXT_mmvec")
        if result == "legacy":
            # QEMU 9 left the FP selector unused. Retain all original fields
            # and fix only bit 18, the only discriminator for these shapes.
            old = encs[index[tag]]
            if (old.mask ^ enc.mask != 1 << 18 or old.value != enc.value
                    or old.fields != enc.fields or old.enc_class != enc.enc_class):
                raise SystemExit(f"{tag}: invalid legacy selector refinement")
            encs[index[tag]] = enc
            continue
        if tag in index or tag in added or result not in ("-", "d", "dd", "x", "xx"):
            raise SystemExit(f"{tag}: duplicate or invalid HVX FP result")
        if result != "-":
            results[tag] = result
        if pair != "-":
            pairs[tag] = pair
        added.append(tag)
        encs.append(enc)
    for enc in encs[-len(added):]:
        for other in encs:
            if other is enc or other.bits_len != 32:
                continue
            if (other.value ^ enc.value) & (other.mask & enc.mask) == 0:
                raise SystemExit(f"{enc.tag}: ambiguous encoding with {other.tag}")
    return added


def hvx_minimum_versions(
    encs: list[EncodingDef], tablegen: pathlib.Path | None, results: dict[str, str],
) -> dict[str, int]:
    """The imported mmvec definitions omit their minimum HVX revisions."""
    expected = {enc.tag for enc in encs if enc.enc_class == "EXT_mmvec"}
    versions, lines = revision_inventory("hvx", expected, {60, 62, 65, 66, 67, 68, 69})
    for enc in encs:
        if enc.tag in results:
            if enc.tag not in expected or any(
                len(enc.fields.get(letter, [])) != 5 for letter in results[enc.tag]
            ):
                raise SystemExit(f"{enc.tag}: invalid HVX output fields")
    if tablegen is not None:
        source = tablegen.read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        if f"# SHA-256 {digest}" not in lines:
            raise SystemExit(f"unexpected HexagonDepInstrInfo.td SHA-256: {digest}")
        definitions = dict(re.findall(r"(?ms)^def (V6_\w+) : HInst<(.*?)^\}", source.decode()))
        for tag, version in versions.items():
            outputs = re.search(r"\(outs([^)]*)\)", definitions.get(tag, ""))
            if not outputs:
                raise SystemExit(f"{tag}: missing LLVM outputs")
            registers = re.findall(r"Hvx[WV]R:\$V([a-z]+)32", outputs[1])
            fields = "".join(reversed(registers))
            if results.get(tag, "") != fields:
                raise SystemExit(f"{tag}: HVX outputs {results.get(tag)} differ from LLVM {fields}")
            requirements = re.findall(r"Requires<\[UseHVXV(\d+)", definitions.get(tag, ""))
            if requirements != [str(version)]:
                raise SystemExit(f"{tag}: expected V{version}, LLVM requires {requirements}")
    return versions


def write_rust(
    out_path: pathlib.Path,
    encs: list[EncodingDef],
    attrs: dict,
    result_fields: dict[str, str],
    pair_fields: dict[str, str],
    alu_predicates: dict[str, tuple[bool, bool]],
    predicate_data: dict[str, str],
    predicate_producers: dict[str, str],
    vector_pairs: dict[str, str],
    vector_results: dict[str, str],
    minimum_versions: dict[str, int],
    overflow: set[str],
    extensions: dict[str, tuple[str, bool]],
    supplement: list[str],
) -> None:
    # Preserve the numeric order of the original imported opcodes.
    tags = sorted({enc.tag for enc in encs} - set(supplement)) + supplement
    variant_map = {}
    variants = []
    for tag in tags:
        var = sanitize_tag(tag)
        if var in variant_map:
            raise SystemExit(f"enum variant collision for {tag} -> {var}")
        variant_map[tag] = var
        variants.append(var)

    # Min ISA version per opcode
    min_versions = []
    for tag in tags:
        v = minimum_versions[tag]
        for attr in attrs.get(tag, []):
            if attr in ISA_ATTRS:
                v = max(v, ISA_ATTRS[attr])
        min_versions.append(v)

    # Dedup bit arrays
    bits_pool = {}
    bits_defs = []

    def bits_name(bits: list[int]) -> str:
        key = tuple(bits)
        if key in bits_pool:
            return bits_pool[key]
        name = f"BITS_{len(bits_pool)}"
        bits_pool[key] = name
        bits_defs.append((name, bits))
        return name

    # Build field pool and enc data
    field_pool = []
    enc_data = []

    for enc in encs:
        result = result_fields.get(enc.tag)
        if result and (enc.bits_len != 32 or len(enc.fields.get(result, [])) != 5):
            raise SystemExit(f"{enc.tag}: invalid scalar destination field {result!r}")
        fields = []
        for letter in sorted(enc.fields.keys()):
            bits = enc.fields[letter]
            name = bits_name(bits)
            fields.append((letter, name))
        start = len(field_pool)
        for letter, name in fields:
            field_pool.append((letter, name))
        enc_data.append((enc, start, len(fields)))

    # Group encodings
    word_encs = []
    sub_encs = []
    for enc, start, length in enc_data:
        if enc.bits_len == 32:
            word_encs.append((enc, start, length))
        else:
            sub_encs.append((enc, start, length))

    def fixed_bits(enc: EncodingDef) -> int:
        return bin(enc.mask).count("1")

    # Group word encs by iclass
    iclass_groups: dict[int, list] = {i: [] for i in range(16)}
    misc_group = []
    for enc, start, length in word_encs:
        if enc.mask & 0xF0000000 == 0xF0000000:
            iclass = (enc.value >> 28) & 0xF
            iclass_groups[iclass].append((enc, start, length))
        else:
            misc_group.append((enc, start, length))

    for group in iclass_groups.values():
        group.sort(key=lambda item: (-fixed_bits(item[0]), item[0].tag))
    misc_group.sort(key=lambda item: (-fixed_bits(item[0]), item[0].tag))

    # Group sub encs by class
    sub_groups: dict[str, list] = {}
    for enc, start, length in sub_encs:
        sub_groups.setdefault(enc.enc_class, []).append((enc, start, length))
    for group in sub_groups.values():
        group.sort(key=lambda item: (-fixed_bits(item[0]), item[0].tag))

    def rust_class(name: str) -> str:
        if name == "NORMAL":
            return "EncClass::Normal"
        if name == "SUBINSN_A":
            return "EncClass::SubinsnA"
        if name == "SUBINSN_L1":
            return "EncClass::SubinsnL1"
        if name == "SUBINSN_L2":
            return "EncClass::SubinsnL2"
        if name == "SUBINSN_S1":
            return "EncClass::SubinsnS1"
        if name == "SUBINSN_S2":
            return "EncClass::SubinsnS2"
        if name == "EXT_mmvec":
            return "EncClass::ExtMmvec"
        raise SystemExit(f"unknown encoding class {name}")

    lines = []
    lines.append("// AUTO-GENERATED. DO NOT EDIT BY HAND.\n")
    lines.append("// Generated by tools/generators/hexagon/gen_iset.py\n\n")

    lines.append("#[allow(non_camel_case_types)]\n")
    lines.append("#[derive(Clone, Copy, Debug, PartialEq, Eq)]\n")
    lines.append("pub enum Opcode {\n")
    for var in variants:
        lines.append(f"    {var},\n")
    lines.append("}\n\n")

    lines.append("pub const OPCODE_NAMES: [&str; ")
    lines.append(str(len(tags)))
    lines.append("] = [\n")
    for tag in tags:
        lines.append(f"    \"{tag}\",\n")
    lines.append("];\n\n")

    # Only a single GPR can be a .new producer. Pair destinations also
    # participate in the packet-wide multiple-write check.
    for name, mapping in [
        ("SCALAR_RESULT_FIELD", result_fields),
        ("SCALAR_PAIR_RESULT_FIELD", pair_fields),
    ]:
        lines.append(f"pub const {name}: [u8; {len(tags)}] = [\n")
        for start in range(0, len(tags), 16):
            row = tags[start : start + 16]
            fields = [f"b'{mapping[tag]}'" if tag in mapping else "0" for tag in row]
            lines.append("    " + ", ".join(fields) + ",\n")
        lines.append("];\n\n")

    for name, mapping, doc in [
        ("scalar_predicate_result", predicate_producers, "Explicit predicate-only results eligible for .new forwarding."),
        ("scalar_predicate_data_fields", predicate_data, "Ordinary packet-entry predicate operands used as data."),
        ("hvx_pair_fields", vector_pairs, "Raw field letters for all vector-pair operands of an opcode."),
        ("hvx_result_fields", vector_results, "Encoded vector result fields, ordered by new-value store selector."),
    ]:
        lines.append(f"/// {doc}\n")
        lines.append(f"pub fn {name}(op: Opcode) -> &'static [u8] {{\n")
        lines.append("    match op {\n")
        for fields in sorted(set(mapping.values())):
            cases = [variant_map[tag] for tag in tags if mapping.get(tag) == fields]
            if cases:
                arms = "\n        | ".join(f"Opcode::{case}" for case in cases)
                lines.append(f'        {arms} => b"{fields}",\n')
        lines.append('        _ => b"",\n    }\n}\n\n')

    lines.append("/// (operand field, mandatory) for full-width and duplex constant extenders.\n")
    lines.append("pub(crate) fn extension_field(op: Opcode) -> Option<(u8, bool)> {\n")
    lines.append("    match op {\n")
    for field, required in sorted(set(extensions.values())):
        cases = [variant_map[tag] for tag in tags if extensions.get(tag) == (field, required)]
        arms = "\n        | ".join(f"Opcode::{case}" for case in cases)
        lines.append(f"        {arms} => Some((b'{field}', {str(required).lower()})),\n")
    lines.append("        _ => None,\n    }\n}\n\n")

    lines.append("/// May set USR.OVF, even if the operation does not spell :sat.\n")
    lines.append("pub(crate) fn writes_overflow(op: Opcode) -> bool {\n")
    lines.append("    matches!(op,\n")
    cases = [variant_map[tag] for tag in tags if tag in overflow]
    lines.append("        " + "\n        | ".join(f"Opcode::{case}" for case in cases))
    lines.append("\n    )\n}\n\n")

    lines.append("/// Uses the scalar floating-point unit, including flag-suppressing forms.\n")
    lines.append("pub(crate) fn is_fp_operation(op: Opcode) -> bool {\n")
    lines.append("    matches!(op,\n")
    cases = [variant_map[tag] for tag in tags if scalar_fp_operation(tag)]
    lines.append("        " + "\n        | ".join(f"Opcode::{case}" for case in cases))
    lines.append("\n    )\n}\n\n")

    lines.append("/// (sense, read_new) for predicated scalar ALU assignments.\n")
    lines.append("pub fn scalar_alu_predicate(op: Opcode) -> Option<(bool, bool)> {\n")
    lines.append("    match op {\n")
    for guard in sorted(set(alu_predicates.values())):
        cases = [variant_map[tag] for tag in tags if alu_predicates.get(tag) == guard]
        if cases:
            arms = "\n        | ".join(f"Opcode::{case}" for case in cases)
            value = str(guard).lower()
            lines.append(f"        {arms} => Some({value}),\n")
    lines.append("        _ => None,\n    }\n}\n\n")

    lines.append("pub const OPCODE_MIN_VERSION: [u16; ")
    lines.append(str(len(tags)))
    lines.append("] = [\n")
    for v in min_versions:
        lines.append(f"    {v}u16,\n")
    lines.append("];\n\n")

    lines.append("#[derive(Clone, Copy, Debug, PartialEq, Eq)]\n")
    lines.append("pub enum EncClass {\n")
    lines.append("    Normal,\n")
    lines.append("    SubinsnA,\n")
    lines.append("    SubinsnL1,\n")
    lines.append("    SubinsnL2,\n")
    lines.append("    SubinsnS1,\n")
    lines.append("    SubinsnS2,\n")
    lines.append("    ExtMmvec,\n")
    lines.append("}\n\n")

    lines.append("#[derive(Clone, Copy, Debug, PartialEq, Eq)]\n")
    lines.append("pub struct FieldDesc {\n")
    lines.append("    pub letter: u8,\n")
    lines.append("    pub bits: &'static [u8],\n")
    lines.append("}\n\n")

    lines.append("#[derive(Clone, Copy, Debug, PartialEq, Eq)]\n")
    lines.append("pub struct Encoding {\n")
    lines.append("    pub opcode: Opcode,\n")
    lines.append("    pub mask: u32,\n")
    lines.append("    pub value: u32,\n")
    lines.append("    pub class: EncClass,\n")
    lines.append("    pub fields_start: u32,\n")
    lines.append("    pub fields_len: u32,\n")
    lines.append("}\n\n")

    for name, bits in bits_defs:
        lines.append(f"const {name}: [u8; {len(bits)}] = [")
        lines.append(", ".join(str(b) for b in bits))
        lines.append("];\n")

    lines.append("\npub const FIELD_POOL: &[FieldDesc] = &[\n")
    for letter, bits_name_ref in field_pool:
        lines.append(
            f"    FieldDesc {{ letter: b'{letter}', bits: &{bits_name_ref} }},\n"
        )
    lines.append("];\n\n")

    for iclass in range(16):
        group = iclass_groups[iclass]
        lines.append(f"pub const ENCODINGS_ICLASS_{iclass:X}: &[Encoding] = &[\n")
        for enc, start, length in group:
            lines.append(
                f"    Encoding {{ opcode: Opcode::{variant_map[enc.tag]}, mask: 0x{enc.mask:08x}, value: 0x{enc.value:08x}, class: {rust_class(enc.enc_class)}, fields_start: {start}u32, fields_len: {length}u32 }},\n"
            )
        lines.append("];\n\n")

    lines.append("pub const ENCODINGS_MISC: &[Encoding] = &[\n")
    for enc, start, length in misc_group:
        lines.append(
            f"    Encoding {{ opcode: Opcode::{variant_map[enc.tag]}, mask: 0x{enc.mask:08x}, value: 0x{enc.value:08x}, class: {rust_class(enc.enc_class)}, fields_start: {start}u32, fields_len: {length}u32 }},\n"
        )
    lines.append("];\n\n")

    lines.append("pub const ENCODINGS_BY_ICLASS: [&[Encoding]; 16] = [\n")
    for iclass in range(16):
        lines.append(f"    ENCODINGS_ICLASS_{iclass:X},\n")
    lines.append("];\n\n")

    sub_class_map = {
        "SUBINSN_A": "SUBINSN_A",
        "SUBINSN_L1": "SUBINSN_L1",
        "SUBINSN_L2": "SUBINSN_L2",
        "SUBINSN_S1": "SUBINSN_S1",
        "SUBINSN_S2": "SUBINSN_S2",
    }

    for cls_key, const_name in sub_class_map.items():
        group = sub_groups.get(cls_key, [])
        lines.append(f"pub const {const_name}: &[Encoding] = &[\n")
        for enc, start, length in group:
            lines.append(
                f"    Encoding {{ opcode: Opcode::{variant_map[enc.tag]}, mask: 0x{enc.mask:08x}, value: 0x{enc.value:08x}, class: {rust_class(enc.enc_class)}, fields_start: {start}u32, fields_len: {length}u32 }},\n"
            )
        lines.append("];\n\n")

    out_path.write_text("".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Hexagon opcode tables from QEMU defs")
    parser.add_argument("--ref", default=QEMU_REF_DEFAULT, help="QEMU git ref")
    parser.add_argument(
        "--qemu-dir",
        default="tools/generators/hexagon/qemu",
        help="Directory for fetched QEMU files",
    )
    parser.add_argument(
        "--out",
        default="crates/isa/hexagon/model/src/generated/opcodes.rs",
        help="Rust output path",
    )
    parser.add_argument("--force", action="store_true", help="Refetch QEMU files")
    parser.add_argument(
        "--verify-hvx-float", type=pathlib.Path, metavar="PATH",
        help="Verify supplementary HVX encodings against Qualcomm mmvec/encode_ext.def",
    )
    parser.add_argument(
        "--verify-hvx-tablegen", type=pathlib.Path, metavar="PATH",
        help="Verify every HVX minimum against LLVM 22.1.8 HexagonDepInstrInfo.td",
    )
    parser.add_argument(
        "--verify-scalar-tablegen", type=pathlib.Path, nargs=2, metavar=("LLVM7", "LLVM22"),
        help="Verify scalar minima against LLVM 7.1.0 and 22.1.8 HexagonDepInstrInfo.td",
    )
    args = parser.parse_args()

    qemu_dir = pathlib.Path(args.qemu_dir)
    ensure_qemu_files(args.ref, qemu_dir, args.force)

    build_dir = qemu_dir / "build"
    if build_dir.exists() and args.force:
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    semantics_path = run_gen_semantics(qemu_dir, build_dir)
    attrs = parse_attributes(semantics_path)

    enc_text = preprocess_encodings(qemu_dir / "imported")
    encs = parse_encoding_defs(enc_text)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vector_results = hvx_result_fields(semantics_path)
    pairs = hvx_pair_fields(semantics_path)
    supplement = add_hvx_float(encs, vector_results, pairs, args.verify_hvx_float)
    overflow = scalar_overflow_writers(semantics_path, encs)
    extensions = extension_fields(semantics_path, encs)
    versions = scalar_minimum_versions(encs, args.verify_scalar_tablegen, overflow, extensions)
    versions.update(hvx_minimum_versions(encs, args.verify_hvx_tablegen, vector_results))
    write_rust(
        out_path, encs, attrs, scalar_result_fields(semantics_path),
        scalar_result_fields(semantics_path, pair=True),
        scalar_alu_predicates(semantics_path), scalar_predicate_data_fields(semantics_path),
        scalar_predicate_producers(semantics_path), pairs,
        vector_results, versions, overflow, extensions, supplement,
    )


if __name__ == "__main__":
    main()
