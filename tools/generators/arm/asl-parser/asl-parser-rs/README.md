# ASL Parser (Rust)

A native Rust parser for the ARM Architecture Specification Language (ASL).

Run `cargo test --locked` from this directory. The parser builds independently
of the root workspace and uses the engine to check AArch64 allocation. Its
manifest mirrors the engine's loader and guest memory patches because Cargo
resolves these dependencies from the standalone package.

This is a complete end-to-end Rust implementation that can:
1. Download ARM XML specification files from ARM's developer website
2. Extract ASL source code from the XML files
3. Parse the ASL into a structured AST
4. Generate instruction and system register tests from the AST

## Features

- **Full ASL grammar support**: Parses definitions, instructions, and registers
- **Indentation-aware lexer**: Handles Python-like significant whitespace with INDENT/DEDENT tokens
- **Comprehensive AST**: Rich type system mirroring the original Haskell implementation
- **Beautiful error messages**: Uses `miette` for rich diagnostic output
- **CLI tool**: Parse files and inspect results from the command line
- **Optional JSON output**: Serialize AST to JSON with the `serde` feature
- **XML extraction**: Download and parse ARM XML specs directly (with `xml-extract` feature)

## Usage

### As a Library

```rust
use asl_parser::{parse_definitions, parse_instructions, parse_registers};

// Parse function definitions
let source = r#"
bits(32) MyFunction(bits(32) x)
    return x;
"#;

match parse_definitions(source) {
    Ok(defs) => {
        for def in defs {
            println!("{:?}", def);
        }
    }
    Err(e) => eprintln!("Parse error: {}", e),
}
```

### As a CLI Tool

```bash
# Parse definitions
asl-parser definitions path/to/file.asl

# Parse instructions
asl-parser instructions path/to/instrs.asl

# Parse registers
asl-parser registers path/to/regs.asl

# Debug lexer output
asl-parser lex path/to/file.asl

# Get JSON output (with serde feature)
asl-parser definitions --format json path/to/file.asl
```

### Test Generation

```bash
# Generate Rust tests for A64 instructions (alias: tests)
asl-parser test-gen path/to/instrs.asl --output generated_tests --iset a64

# Generate system register tests (alias: sysreg-tests)
asl-parser sys-reg-gen path/to/regs.asl --output generated_tests
```

`--iset` also accepts `a32`, `t32`, `t16` and `all`. `test-gen` writes text with
`--format text`, and JSON with `--format json` in a build with the `serde`
feature. This tool generated the checked-in Arm corpus under
[`tests/generated/arm/`](../../../../../tests/generated/arm/), except the tables
in `oracle_cases/`, which have other generators. The
[corpus manifest](../../../../../tests/generated/manifest.toml) records the known
inputs and later corrections. The exact `asl-parser` command is not known, so
write new output to another directory and compare it before you replace a file.

### XML Extraction (with xml-extract feature)

```bash
# Download ARM XML specification files
asl-parser download --output xml --version 00bet9

# Extract ASL from downloaded XML
asl-parser extract --input xml --output asl --demangle

# Full pipeline: download, extract, and parse in one command
asl-parser pipeline --workdir . --version 00bet9 --demangle
```

## Building

```bash
cargo build --release
```

With JSON support:
```bash
cargo build --release --features serde
```

With XML extraction support (for downloading and extracting from ARM specs):
```bash
cargo build --release --features xml-extract
```

With all features:
```bash
cargo build --release --features serde,xml-extract
```

## Project Structure

```
src/
├── lib.rs          # Library entry point
├── main.rs         # CLI entry point
├── syntax.rs       # AST type definitions
├── lexer.rs        # Tokenizer with indentation handling
├── span.rs         # Source location utilities
├── error.rs        # Error types and diagnostics
├── parser.rs       # Parser core
├── parser/
│   ├── expr.rs     # Expression parsing
│   ├── stmt.rs     # Statement parsing
│   ├── types.rs    # Type parsing
│   ├── defs.rs     # Definition parsing
│   ├── instr.rs    # Instruction parsing
│   └── regs.rs     # Register parsing
├── testgen/        # Test generation
│   ├── mod.rs      # Generator entry points
│   ├── analysis/   # Instruction field and semantics analysis
│   ├── generator/  # Encoding and execution test cases
│   ├── oracle/     # Expected results from the ASL
│   ├── output/     # Rust, JSON and text output
│   ├── qemu.rs     # QEMU differential harness
│   ├── sysreg.rs   # System register tests
│   └── types.rs    # Shared types
└── xml/            # XML extraction (requires xml-extract feature)
    ├── mod.rs      # Module and common types
    ├── download.rs # HTTP download and archive extraction
    ├── shared.rs   # Shared pseudocode XML parsing
    ├── instrs.rs   # Instruction XML parsing
    └── regs.rs     # System register XML parsing
```

## AST Overview

The AST closely follows the structure of the original Haskell implementation:

- **Expressions**: Literals, variables, operators, function calls, slices, etc.
- **Statements**: Variable declarations, assignments, control flow, etc.
- **Types**: Named types, parameterized types (`bits(N)`), register types, etc.
- **Definitions**: Functions, procedures, getters, setters, type definitions
- **Instructions**: Encodings, decode/execute blocks
- **Registers**: Single registers and register arrays with fields

## Indentation Handling

ASL uses significant indentation like Python. The lexer handles this by:

1. Tracking indentation levels on a stack
2. Emitting synthetic `INDENT` tokens when indentation increases
3. Emitting synthetic `DEDENT` tokens when indentation decreases
4. Ignoring newlines inside bracketed expressions

## License

BSD-3-Clause (same as the original project)
