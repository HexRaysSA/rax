#!/usr/bin/env python3
"""Correct the historical expectations of ERET and DRPS.

ERET with another register than 31 in Rn is Undefined, and so is DRPS outside of debug
state.

The inputs and revision of the full corpus remain unknown. This tool never
calls RAX, and changes only the assertions of the tests with the recorded words.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / 'docs/development/a64-exception-return/legacy-branch-correction.json'
MANIFEST = ROOT / 'tests/generated/manifest.toml'
CASE = '''    let encoding: u32 = {word};
    let mut cpu = create_test_cpu();
    write_insn(&mut cpu, 0, encoding);
    let exit = cpu.step();
    assert!(
        {assertion}'''
OLD = '''!matches!(exit, Ok(CpuExit::Undefined(_)))
            && !matches!(exit, Err(ArmError::UndefinedInstruction(_))),
        "expected allocated encoding for'''
NEW = '''matches!(exit, Ok(CpuExit::Undefined(_)))
            || matches!(exit, Err(ArmError::UndefinedInstruction(_))),
        "expected Undefined for'''
DRPS = 0xd6bf_03e0


def digest(data):
    return hashlib.sha256(data).hexdigest()


def is_undefined(word):
    """Whether `word` is DRPS, or ERET with another register than 31."""
    return word == DRPS or (word & 0xffff_fc1f == 0xd69f_0000 and word >> 5 & 31 != 31)


def qualified_input():
    record = json.loads(INPUT.read_text())
    source = (ROOT / record['source']).read_bytes()
    if digest(source) != record['sha256']:
        raise ValueError('changed pseudocode')
    text = source.decode()
    for name, rule in record['rules'].items():
        entry = re.search(rf'(?ms)^__instruction {name}$.*?^    __execute$', text)
        if entry is None or rule not in entry.group():
            raise ValueError(f'changed decoding of {name}')
    if not all(is_undefined(int(entry['word'], 16)) for entry in record['words']):
        raise ValueError('historical case outside the undefined encodings')
    return record


def corrected_source(record):
    output = ROOT / record['output']
    source = output.read_text()
    if digest(source.encode()) not in {record['original_sha256'], record['corrected_sha256']}:
        raise ValueError('unknown revision of the historical output')
    for entry in record['words']:
        old, new = (CASE.format(word=entry['word'], assertion=text) for text in (OLD, NEW))
        source = source.replace(old, new)
        if source.count(new) != entry['tests']:
            raise ValueError('changed historical case set')
    if digest(source.encode()) != record['corrected_sha256']:
        raise ValueError('correction changed bytes outside the listed cases')
    return output, source


def corrected_manifest(source):
    entries = {
        'exception_return_correction': str(Path(__file__).resolve().relative_to(ROOT)),
        'exception_return_correction_input': str(INPUT.relative_to(ROOT)),
        'exception_return_correction_sha256': digest(source.encode()),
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
        raise ValueError('stale expectations of exception returns; use --write')
    print(json.dumps({
        'tests': sum(entry['tests'] for entry in record['words']),
        'output': record['output'],
        'sha256': digest(source.encode()),
    }))


if __name__ == '__main__':
    main()
