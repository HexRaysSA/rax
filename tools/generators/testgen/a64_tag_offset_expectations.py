#!/usr/bin/env python3
"""Correct the historical expectations of ADDG and SUBG with a nonzero op3.

The inputs and revision of the full corpus remain unknown. This tool never
calls RAX, and changes only the assertions of the tests listed in its record.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / 'docs/development/a64-tag-offset-op3/legacy-tags-correction.json'
MANIFEST = ROOT / 'tests/generated/manifest.toml'
OLD = '''!matches!(exit, Ok(CpuExit::Undefined(_)))
            && !matches!(exit, Err(ArmError::UndefinedInstruction(_))),
        "expected allocated encoding'''
NEW = '''matches!(exit, Ok(CpuExit::Undefined(_)))
            || matches!(exit, Err(ArmError::UndefinedInstruction(_))),
        "expected Undefined for nonzero op3'''


def digest(data):
    return hashlib.sha256(data).hexdigest()


def is_reserved_tag_offset(word):
    """Whether `word` is ADDG or SUBG with a set bit in op3."""
    return word & 0xbfc0_0000 == 0x9180_0000 and word & 0xc000 != 0


def qualified_input():
    record = json.loads(INPUT.read_text())
    primary = ROOT / record['primary_source']
    if digest(primary.read_bytes()) != record['primary_sha256']:
        raise ValueError('changed primary source')
    encodings = (ROOT / record['encoding_source']).read_text()
    for name in ('ADDG', 'SUBG'):
        entry = re.search(rf'(?ms)^ENCODING {name}_64_addsub_immtags => \{{.*?^\}};', encodings)
        if entry is None or record['encoding_field'] not in entry.group():
            raise ValueError('changed encoding diagram')
    if len({test['name'] for test in record['tests']}) != 8:
        raise ValueError('changed historical case set')
    if not all(is_reserved_tag_offset(int(test['word'], 16)) for test in record['tests']):
        raise ValueError('historical case outside the reserved encodings')
    return record


def corrected_source(record):
    output = ROOT / record['output']
    source = output.read_text()
    if digest(source.encode()) not in {record['original_sha256'], record['corrected_sha256']}:
        raise ValueError('unknown revision of the historical output')
    for test in record['tests']:
        matches = list(re.finditer(r'(?ms)^fn ' + re.escape(test['name']) + r'\(\) \{.*?^\}', source))
        if len(matches) != 1:
            raise ValueError('missing or duplicate historical case')
        match = matches[0]
        body = match.group()
        if f"let encoding: u32 = {test['word']};" not in body:
            raise ValueError('changed historical word')
        if body.count(OLD) == 1:
            body = body.replace(OLD, NEW, 1)
        elif body.count(NEW) != 1:
            raise ValueError('changed historical assertion')
        source = source[:match.start()] + body + source[match.end():]
    if digest(source.encode()) != record['corrected_sha256']:
        raise ValueError('correction changed bytes outside the listed cases')
    return output, source


def corrected_manifest(source):
    entries = {
        'tag_offset_correction': str(Path(__file__).resolve().relative_to(ROOT)),
        'tag_offset_correction_input': str(INPUT.relative_to(ROOT)),
        'tag_offset_correction_sha256': digest(source.encode()),
    }
    manifest = MANIFEST.read_text()
    for key, value in entries.items():
        entry = f'{key} = "{value}"'
        pattern = rf'(?m)^{key} = "[^"\n]*"$'
        if re.search(pattern, manifest):
            manifest = re.sub(pattern, entry, manifest)
            continue
        anchor = '\n[corpora.arm_aarch32_oracle_cases]'
        if manifest.count(anchor) != 1:
            raise ValueError('changed corpus manifest structure')
        manifest = manifest.replace(anchor, entry + '\n' + anchor, 1)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    record = qualified_input()
    output, source = corrected_source(record)
    manifest = corrected_manifest(source)
    if args.write:
        output.write_text(source)
        MANIFEST.write_text(manifest)
    elif output.read_text() != source or MANIFEST.read_text() != manifest:
        raise ValueError('stale op3 expectations; use --write')
    print(json.dumps({
        'tests': len(record['tests']),
        'output': record['output'],
        'sha256': digest(source.encode()),
    }))


if __name__ == '__main__':
    main()
