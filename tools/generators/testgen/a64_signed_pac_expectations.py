#!/usr/bin/env python3
"""Check the corrected expectations of LDRAA and LDRAB with a reserved size.

The inputs and revision of the full corpus remain unknown. This tool never
calls RAX and writes no file. It takes the correction back in memory, which has
to give the historical bytes, so only the listed assertions are different.
"""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / 'docs/development/a64-signed-pac-size/legacy-memory-correction.json'
MANIFEST = ROOT / 'tests/generated/manifest.toml'
TEST = re.compile(r'(?ms)^fn (\w+)\(\)\s*\{.*?^\}')
WORD = re.compile(r'let encoding: u32 = (0x[0-9A-F]{8});')
UNDEFINED = '''    let exit = cpu.step();
    assert!(
        matches!(exit, Ok(CpuExit::Undefined(_)))
            || matches!(exit, Err(ArmError::UndefinedInstruction(_))),
        "expected Undefined with this size for 0x{:08X}: {:?}",
        encoding,
        exit
    );
'''
ALLOCATED = '''    let exit = cpu.step();
    assert!(
        !matches!(exit, Ok(CpuExit::Undefined(_)))
            && !matches!(exit, Err(ArmError::UndefinedInstruction(_))),
        "expected allocated encoding for 0x{:08X}: {:?}",
        encoding,
        exit
    );
'''
COMPLETED = '''    let exit = cpu.step().unwrap();
    assert_eq!(exit, CpuExit::Continue, "instruction should execute");
'''


def digest(data):
    return hashlib.sha256(data).hexdigest()


def has_reserved_size(word):
    """Whether `word` is LDRAA or LDRAB with a size other than 0b11."""
    return word & 0x3f20_0400 == 0x3820_0400 and word >> 30 != 3


def qualified_input():
    record = json.loads(INPUT.read_text())
    primary = (ROOT / record['primary_source']).read_bytes()
    if digest(primary) != record['primary_sha256']:
        raise ValueError('changed primary source')
    if record['primary_condition'] not in primary.decode():
        raise ValueError('changed condition of the primary source')
    if not all(has_reserved_size(int(word, 16)) for word in record['tests_by_word']):
        raise ValueError('historical case outside the reserved encodings')
    return record


def historical_source(record, source):
    """`source` without the correction."""
    completed = set(record['tests_that_expected_completion'])
    counts = Counter()

    def take_back(match):
        name, body = match.group(1), match.group()
        encoding = WORD.search(body)
        reserved = encoding is not None and has_reserved_size(int(encoding.group(1), 16))
        if body.count(UNDEFINED) != int(reserved):
            raise ValueError(f'wrong expectation in {name}')
        if not reserved:
            return body
        counts[encoding.group(1)] += 1
        return body.replace(UNDEFINED, COMPLETED if name in completed else ALLOCATED)

    historical = TEST.sub(take_back, source)
    if counts != Counter(record['tests_by_word']):
        raise ValueError('changed historical case set')
    return historical


def check_manifest(record):
    entries = {
        'signed_pac_correction': str(Path(__file__).resolve().relative_to(ROOT)),
        'signed_pac_correction_input': str(INPUT.relative_to(ROOT)),
        'signed_pac_correction_sha256': record['corrected_sha256'],
    }
    lines = MANIFEST.read_text().splitlines()
    for key, value in entries.items():
        if lines.count(f'{key} = "{value}"') != 1:
            raise ValueError(f'stale manifest entry {key}')


def main():
    record = qualified_input()
    source = (ROOT / record['output']).read_text()
    if digest(source.encode()) != record['corrected_sha256']:
        raise ValueError('unknown revision of the corrected output')
    if digest(historical_source(record, source).encode()) != record['original_sha256']:
        raise ValueError('correction changed bytes outside the listed cases')
    check_manifest(record)
    print(json.dumps({
        'tests': sum(record['tests_by_word'].values()),
        'output': record['output'],
        'sha256': record['corrected_sha256'],
    }))


if __name__ == '__main__':
    main()
