#!/usr/bin/env python3
"""Check licensing metadata, notice propagation and Cargo file boundaries."""
import argparse
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tomllib

ROOT = Path(__file__).resolve().parents[2]
LEGAL_FILES = ('LICENSE', 'THIRD_PARTY_NOTICES.md')
COMMON = {*LEGAL_FILES, 'Cargo.toml', 'Cargo.toml.orig', 'Cargo.lock', 'README.md', '.cargo_vcs_info.json'}

# Matches both `include_str!("x")` and `include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/x"))`.
EMBEDDED = re.compile(
    r'include_(?:str|bytes)!\(\s*'
    r'(?P<manifest>concat!\(\s*env!\(\s*"CARGO_MANIFEST_DIR"\s*\)\s*,\s*)?'
    r'"(?P<path>[^"]+)"'
)


def embedded_assets(directory):
    """Find non-Rust files under `src/` that the package embeds at compile time.

    Fixtures outside the package root are repository test inputs and cannot be
    part of its archive.
    """
    directory = directory.resolve()
    assets = set()
    for source in (directory / 'src').rglob('*.rs'):
        for match in EMBEDDED.finditer(source.read_text(encoding='utf-8')):
            base = directory if match['manifest'] else source.parent
            target = Path(os.path.normpath(base / match['path'].lstrip('/')))
            if target.suffix != '.rs' and target.is_relative_to(directory / 'src'):
                assets.add(target.relative_to(directory).as_posix())
    return assets


def package_paths(listing, separator=os.sep):
    """Return `cargo package --list` entries as archive-relative POSIX paths.

    Cargo prints each entry with the host path separator, so Windows lists
    `src\\lib.rs` for the archive member `src/lib.rs`.
    """
    return [line.replace(separator, '/') for line in listing.splitlines()]


def validate_payload(package, paths, *, internal=False, embedded=frozenset()):
    paths = set(paths)
    missing = set(LEGAL_FILES) - paths
    if missing and not internal:
        raise ValueError(f'{package}: missing legal files: {sorted(missing)}')
    absent = set(embedded) - paths
    if absent:
        raise ValueError(f'{package}: embedded files are not packaged: {sorted(absent)}')
    unexpected = []
    for path in paths:
        p = PurePosixPath(path)
        allowed = path in COMMON or path in embedded or (path.startswith('src/') and p.suffix == '.rs')
        if package == 'rax-capi':
            allowed |= path in {'build.rs', 'CMakeLists.txt', 'Makefile', 'rax.pc.in'}
            allowed |= (bool(p.parts) and p.parts[0] in {'include', 'tests', 'examples', 'cmake'}
                        and p.suffix in {'.h', '.hpp', '.c', '.cpp', '.rs', '.in'})
            allowed |= path == 'tests/consumer/CMakeLists.txt'
        if p.is_absolute() or '..' in p.parts or not allowed:
            unexpected.append(path)
    if unexpected:
        raise ValueError(f'{package}: unexpected package files: {sorted(unexpected)}')


def check_notices(root):
    for name in LEGAL_FILES:
        if (root / name).read_bytes() != (root / 'capi' / name).read_bytes():
            raise ValueError(f'capi/{name} differs from root {name}')
    table_path = 'crates/smir/interpreter/src/interpret/mod.rs'
    source = (root / table_path).read_text()
    start = source.index('// Copyright (c) 2015, Intel Corporation')
    end = source.index('\nconst X86_EXP2_23_COEFFICIENTS', start)
    notice = '\n'.join(line.removeprefix('//').removeprefix(' ')
                       for line in source[start:end].splitlines())
    notices = (root / 'THIRD_PARTY_NOTICES.md').read_text()
    if table_path not in notices or notice not in notices:
        raise ValueError('Intel notice differs from the source notice')
    for package, relative, license_id in (
        ('rax', '.', 'MIT AND BSD-3-Clause'), ('rax-capi', 'capi', 'MIT')
    ):
        manifest = tomllib.loads((root / relative / 'Cargo.toml').read_text())['package']
        if manifest.get('license') != license_id or not manifest.get('include'):
            raise ValueError(f'{package}: missing license expression or explicit include list')


def internal_packages(root):
    workspace = tomllib.loads((root / 'Cargo.toml').read_text())['workspace']
    for member in workspace['members']:
        if not member.startswith('crates/'):
            continue

        manifest = root / member / 'Cargo.toml'
        package = tomllib.loads(manifest.read_text())['package']
        if package.get('publish') is not False:
            raise ValueError(f'{manifest}: internal crates must disable publishing')
        license_id = 'MIT AND BSD-3-Clause' if member == 'crates/smir/interpreter' else 'MIT'
        if package.get('license') != license_id or not package.get('include'):
            raise ValueError(f'{manifest}: expected {license_id} license and explicit include list')
        yield package['name'], root / member


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    check_notices(root)
    internal = dict(internal_packages(root))
    directories = {'rax': root, 'rax-capi': root / 'capi', **internal}
    for package, directory in directories.items():
        result = subprocess.run(
            ['cargo', 'package', '-p', package, '--list', '--locked', '--allow-dirty'],
            cwd=root, check=True, stdout=subprocess.PIPE, text=True)
        paths = package_paths(result.stdout)
        validate_payload(package, paths, internal=package in internal,
                         embedded=embedded_assets(directory))
        print(f'{package}: {len(paths)} package files; notices and boundaries verified')


if __name__ == '__main__':
    main()
