#!/usr/bin/env python3
"""External Linux assembler for the final LLVM release with a V4 target."""
import os
from pathlib import Path
import re
import subprocess
import sys


def assemble(argv):
    # Clang 22 invokes llvm-mc for both preprocessed .S and generated .s.
    # Only the assembly syntax is shared with the modern integer frontend.
    output = Path(argv[argv.index("-o") + 1])
    program = Path(argv[-1]).read_bytes() if argv[-1] != "-" else sys.stdin.buffer.read()
    # These are ELF metadata directives from the V5 frontend. LLVM 7 emits
    # its own machine flags and predates .hexagon.attributes.
    program = re.sub(rb"(?m)^[ \t]*\.attribute[ \t]+[^\n]*", b"", program)
    command = [
        os.environ["COMET_CLANG7"], "-cc1as", "-triple", "hexagon-unknown-linux-musl",
        "-filetype", "obj", "-target-cpu", "hexagonv4",
    ]
    if output.name == "memcpy_likely_aligned.o":
        # Linux includes one old-predicate jumpr:t spelling. The build
        # compares this entire object with a V4 assembly without the hint.
        command.extend(["-target-feature", "+v60"])
    command.extend(["-o", output, "-"])
    return subprocess.run(command, input=program).returncode


if __name__ == "__main__":
    sys.exit(assemble(sys.argv[1:]))
