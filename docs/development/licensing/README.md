[← Documentation home](../../../README.md)

# Licensing tools and source records

## Distribution files

RAX is licensed under the MIT License in `LICENSE`.
`THIRD_PARTY_NOTICES.md` contains component attributions and third-party notices.
The matching files under `capi/` are kept byte-identical by
`tools/licensing/check.py`.

The root and C API manifests use explicit Cargo include lists. The engine crate
contains Rust source, Cargo metadata, README and legal files. Reference manuals,
guest fixtures, integration suites and examples remain in the repository.

Internal workspace members under `crates/` share the repository's legal files.
The checker verifies `publish = false`, explicit include lists, package contents
and license expressions. `rax-smir-interpreter` includes Intel approximation
tables and declares `MIT AND BSD-3-Clause`. Other internal crates declare `MIT`.

Files under `src/` that Rust code embeds with `include_str!` or
`include_bytes!` must appear in the package include list. The checker rejects
a missing embedded file and any other data file that is not embedded.

C API SDK and debug archives contain both legal files. Archive sealing checks
their contents before generating checksums. CMake installs them under
`${CMAKE_INSTALL_DATADIR}/licenses/rax`.

## Checks

Run from the repository root with Python 3.11 or later, Cargo and Git installed:

```sh
python3 tools/licensing/check.py
python3 -m unittest discover -s tools/licensing -p 'test_*.py' -v
python3 -m unittest discover -s tools/capi -p 'test_*.py' -v
```

The package checker compares the Intel notice against
`crates/smir/interpreter/src/interpret/mod.rs`, checks root/C API synchronization and validates
Cargo's package file lists. Cargo lists package files with host path
separators; the checker validates them as `/`-separated archive paths (see
[`cargo-package-list.md`](cargo-package-list.md)). The CI workflow runs these
checks on Linux, macOS and Windows.

## Source records

`sources.json` records retrieval URLs, dates and hashes for the GPL-2.0 and
LGPL-2.1 texts. `LICENSES/MIT-arm-js.txt` has no source record there.
Source and generator records for test corpora are in
`tests/generated/manifest.toml`.

The Hexagon generator reads QEMU v9.0.0 encoding definitions and attributes
from `tools/generators/hexagon/qemu/` and writes `crates/isa/hexagon/model/src/generated/opcodes.rs`.
The input headers specify GPL-2.0-or-later.

## Cargo registry packaging

The C API currently uses a path-only engine dependency without a version
requirement; Cargo rejects registry archive creation for that manifest.
Native SDK builds use the workspace dependency directly.

The engine has no registry archive for the same reason: its internal crates are
path-only dependencies, and their manifests set `publish = false`. An archive
would also lack the `vm-memory` patch, because Cargo removes workspace
dependency patches when it normalizes a source package. Validate platform
support with the workspace build.
