"""Read the test commands of GitHub workflows.

The reader covers the YAML and shell forms that the workflows use, so it needs
no YAML library. Variables and expressions are followed to their literal values
through `env`, the job matrix, step outputs, arrays, assignments and loops. A
reference without a known value keeps its `$`.
"""

from itertools import islice, product
import posixpath
import re
import shlex
import textwrap
from typing import NamedTuple


# A quoted string or escaped character, or else a comment.
QUOTED_OR_COMMENT = re.compile(r"""('[^']*'|"(?:\\.|[^"\\])*"|\\.)|(?<!\S)#.*""")
EXPRESSION = re.compile(r"\$\{\{\s*(.*?)\s*\}\}")
# `condition && 'first' || 'second'`
CHOICE = re.compile(r"&& *'([^']*)' *\|\| *'([^']*)'$")
STEP_OUTPUT = re.compile(r"steps\.([\w-]+)\.outputs\.([\w-]+)")
WRITTEN_OUTPUT = re.compile(r"""\becho (['"])([\w-]+)=(.*?)\1 *>> *"?\$GITHUB_OUTPUT\b""")

ARRAY = re.compile(r"(?<![\w$])(\w+)\+?=\(([^()]*)(?:\)|\Z)")
READ_ARRAY = re.compile(r'\bread (?:-\w+ )*-\w*a (\w+) *<<< *"?(\$\{?[\w.]+\}?)"?')
LOOP = re.compile(r"\bfor (\w+) in ([^;]*)")
ASSIGNMENT = re.compile(r"(\w+)=(.*)", re.DOTALL)
# `$name`, `${name}` or `${name[@]}`. A name with a dot comes from an expression.
REFERENCE = re.compile(r"\$(?:(\w+)|\{([\w.]+)(?:\[@\])?\})")

OPERATOR = re.compile(r"[();<>|&]+")
KEYWORDS = {"!", "{", "do", "elif", "else", "export", "if", "then", "until", "while"}
PRINTERS = {"echo", "printf", "Write-Host", "Write-Output"}

# Options with a separate value, for Cargo and for the test harness.
CARGO_VALUES = {
    "--bench", "--bin", "--color", "--config", "--example", "--exclude", "--features", "--jobs",
    "--manifest-path", "--message-format", "--package", "--profile", "--target", "--target-dir",
    "--test", "-Z",
}
HARNESS_VALUES = {"--color", "--format", "--logfile", "--skip", "--test-threads", "-Z"}
SHORT_OPTIONS = {"-F": "--features", "-j": "--jobs", "-p": "--package", "-Z": "-Z"}


def uncommented(line):
    return QUOTED_OR_COMMENT.sub(lambda part: part[1] or "", line)


def unquoted(value):
    value = uncommented(value).strip()
    if len(value) > 1 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1].replace('\\"', '"')
    return value


def reference_name(expression):
    """Name the variable that stands for an expression. Its dots exclude shell names."""
    return re.sub(r"[^\w.]+", "_", expression)


def without_expressions(text):
    """Turn `${{ matrix.test }}` into `${matrix.test}`, a single word for the shell."""
    return EXPRESSION.sub(lambda part: f"${{{reference_name(part[1])}}}", text)


def words(value):
    return without_expressions(unquoted(value)).split()


def block(text, key):
    """Return the lines nested below the first `key:` of a mapping."""
    nested = r"(?:\1 .*\n|[ \t]*(?:#.*)?\n)*"
    found = re.search(rf"^( *)(?:- )?{key}: *(?:#.*)?\n({nested})", text, re.MULTILINE)
    return found[2] if found else ""


def jobs(workflow):
    """Yield the name and text of each job, with the text above all jobs."""
    shared, *rest = re.split(r"^jobs:.*\n", f"{workflow}\n", maxsplit=1, flags=re.MULTILINE)
    parts = re.split(r"^  ([\w-]+): *(?:#.*)?\n", "".join(rest), flags=re.MULTILINE)
    if len(parts) < 3:
        raise ValueError(f"No jobs found in {workflow[:80]!r}")
    for name, job in zip(parts[1::2], parts[2::2], strict=True):
        yield name, shared, job


def items(sequence):
    """Split a YAML sequence. The dash of each item becomes a space."""
    first = re.search(r"^( *)- ", sequence, re.MULTILINE)
    if not first:
        return []
    parts = re.split(rf"^{first[1]}- ", sequence, flags=re.MULTILINE)[1:]
    return [f"{first[1]}  {part}" for part in parts]


def run_value(step):
    """Return the `run` script of a step as the shell receives it."""
    key = re.search(r"^( *)run:(.*)\n", step, re.MULTILINE)
    if not key:
        return ""
    nested = []
    for line in step[key.end():].splitlines():
        if line.strip() and not line.startswith(f"{key[1]} "):
            break
        nested.append(line)

    text = textwrap.dedent("\n".join(nested))
    style = key[2].strip()
    if style.startswith("|"):
        return text
    if style.startswith(">"):
        return folded(text)
    return unquoted(folded(f"{style}\n{text}"))


def folded(text):
    """Join lines like YAML, which keeps breaks at blank and indented lines."""
    return re.sub(r"^(\S.*)\n(?=\S)", r"\1 ", text, flags=re.MULTILINE)


def script_text(step):
    """Return the script of a step without its comments and expressions."""
    lines = (uncommented(line).rstrip(" \t") for line in run_value(step).splitlines())
    return without_expressions("\n".join(lines))


class Step(NamedTuple):
    """A workflow step that runs a script."""

    job: str
    # Continued lines are joined. Comments and array assignments are removed.
    lines: list
    # Every value that a variable may have, each as a list of words.
    values: dict


def steps(workflow):
    """Yield every step of a workflow that runs a script."""
    for name, shared, job in jobs(workflow):
        header, *body = re.split(r"^ +steps:.*\n", job, maxsplit=1, flags=re.MULTILINE)
        sources = [(source, script_text(source)) for source in items("".join(body))]
        outputs = {}
        for source, script in sources:
            identity = re.search(r"^ *id: *([\w-]+)", source, re.MULTILINE)
            for _, output, value in WRITTEN_OUTPUT.findall(script):
                key = (identity and identity[1], output)
                outputs.setdefault(key, []).append(words(value))

        for source, script in sources:
            if script:
                known = inherited_values((shared, header, source), header, outputs)
                known |= script_values(script, known)
                yield Step(name, script_lines(ARRAY.sub("", script)), known)


def inherited_values(scopes, header, outputs):
    """Read the variables and expressions that a script receives from its workflow."""
    known = {}
    for scope in scopes:
        for name, value in re.findall(r"^ +(\w+): *(.+)$", block(scope, "env"), re.MULTILINE):
            known[name] = [words(value)]
        for expression in EXPRESSION.findall(scope):
            found = expression_values(expression, header, outputs)
            if found:
                known[reference_name(expression)] = found
    return known


def expression_values(expression, header, outputs):
    choice = CHOICE.search(expression)
    if choice:
        return [words(value) for value in choice.groups()]
    output = STEP_OUTPUT.fullmatch(expression)
    if output:
        return outputs.get(output.groups(), [])
    context, _, path = expression.partition(".")
    if not re.fullmatch(r"[\w.-]+", path):
        return []
    if context == "env":
        return [[f"${path}"]]
    return matrix_values(header, path) if context == "matrix" else []


def matrix_values(header, path):
    """Collect the values of one matrix key across all entries of the matrix."""
    matrix = "".join(f"{uncommented(line)}\n" for line in block(header, "matrix").splitlines())
    *parents, key = path.split(".")
    for parent in parents:
        matrix = block(matrix, parent) or matrix

    plain = r"""\[[^\]]*\]|"[^"]*"|'[^']*'|[^,}\n]*"""
    found = []
    for value in re.findall(rf"(?:^ *(?:- )?|[{{,] *){key}: *({plain})", matrix, re.MULTILINE):
        if value.startswith("["):
            found += value.strip("[]").split(",")
        elif value.strip():
            found.append(value)
        else:
            found += [item.strip() for item in items(block(matrix, key))]
    return [words(value) for value in found]


def split_words(text):
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


def script_values(script, known):
    """Read the arrays, assignments and loops of a script.

    A variable that is set more than once has every one of these values.
    """
    found = {}
    for name, value in ARRAY.findall(script):
        found.setdefault(name, []).append(split_words(value))
    lines = script_lines(ARRAY.sub("", script))
    for line in lines:
        for name, source in READ_ARRAY.findall(line):
            found.setdefault(name, []).append([source])
        for command in simple_commands(line):
            assigned = [ASSIGNMENT.fullmatch(word) for word in command if word not in KEYWORDS]
            if all(assigned):
                for name, value in (match.groups() for match in assigned):
                    found.setdefault(name, []).append(value.split())

    for line in lines:
        for name, values in LOOP.findall(line):
            for value in split_words(values):
                for expanded in expand(value, known | found):
                    found.setdefault(name, []).extend([word] for word in expanded)
    return found


def expand(word, values, active=frozenset()):
    """List what a word may stand for, each time as a list of words.

    `active` holds the variables under expansion, since an array may extend itself.
    """
    for reference in REFERENCE.finditer(word):
        name = reference[1] or reference[2]
        if name in values and name not in active:
            break
    else:
        return [[word]]

    active = active | {name}
    found = []
    for value in values[name]:
        for parts in product(*(expand(part, values, active) for part in value)):
            expanded = [[part for words in parts for part in words]]
            if reference[0] != word:
                joined = " ".join(expanded[0])
                around = f"{word[:reference.start()]}{joined}{word[reference.end():]}"
                expanded = expand(around, values, active)
            found += [words for words in expanded if words not in found]
    return found


def script_lines(script):
    """Join the continued lines of a shell or PowerShell script."""
    return re.sub(r"[\\`]\n[ \t]*", " ", script).split("\n")


def simple_commands(line):
    """Split a line at the shell operators and drop redirections."""
    # A digit before a redirection names a descriptor.
    line = re.sub(r"(?<!\S)\d(?=[<>])", "", line)
    lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        parts = list(lexer)
    except ValueError:
        parts = re.sub(r"([;|&]+)", r" \1 ", line).split()

    commands = [[]]
    redirected = False
    for part in parts:
        if redirected:
            redirected = False
        elif not OPERATOR.fullmatch(part):
            commands[-1].append(part)
        elif part[0] in "<>":
            redirected = True
        else:
            commands.append([])
    return [command for command in commands if command]


def cargo_tests(command, values):
    """Yield the arguments of `cargo test`, which a prefix or an array may start.

    A command that prints its arguments runs no test.
    """
    while command and command[0] in KEYWORDS:
        command = command[1:]
    if not command or command[0] in PRINTERS:
        return
    starts = [command[:1]] if "cargo" in command else expand(command[0], values)
    for start in starts:
        full = [*start, *command[1:]]
        if "cargo" not in full:
            continue
        arguments = []
        rest = iter(full[full.index("cargo") + 1:])
        for word in rest:
            if word in {"test", "t"}:
                yield [*arguments, *rest]
            elif word.startswith("-"):
                arguments.append(word)
                if word in CARGO_VALUES:
                    arguments.append(next(rest, ""))
            elif not word.startswith(("+", "$")):
                break


def line_tests(step, line):
    """Read the `cargo test` commands in one line of a step."""
    return [
        selection(arguments, step.values)
        for command in simple_commands(line)
        for arguments in cargo_tests(command, step.values)
    ]


def test_commands(workflow):
    """Yield the selection of every `cargo test` command."""
    for step in steps(workflow):
        for line in step.lines:
            yield from line_tests(step, line)


class Selection(NamedTuple):
    """The tests that a `cargo test` command asks for.

    With several values for a variable, it covers what any of them selects.
    """

    # Package names, or the manifest path of a standalone package.
    packages: list
    excluded: list
    features: list
    # Options of Cargo and the test harness in their long form.
    options: set
    # Values of `--test`.
    targets: list
    # Test names, including unknown variables that may hold them.
    names: list
    # Values of `--skip`.
    skips: list
    # Variables that supply test names.
    indirect: list
    # Unknown variables that hold options.
    variables: list


def selection(arguments, values=None):
    """Read the arguments of `cargo test`.

    An unknown scalar may hold a test name in any position. An unknown array
    does so only after the separator, because it holds options before it.
    """
    chosen = Selection([], [], [], set(), [], [], [], [], [])
    values = values or {}
    remaining = iter(arguments)

    def following():
        return [word for found in expand(next(remaining, ""), values) for word in found]

    for argument in remaining:
        for found in expand(argument, values):
            read_words(chosen, iter(found), argument, following)
    chosen.options.discard("--")
    return chosen


def read_words(chosen, found, argument, following):
    """Record the words of one argument. `following` consumes the next one."""
    recorded = {
        "--exclude": chosen.excluded,
        "--features": chosen.features,
        "--manifest-path": chosen.packages,
        "--package": chosen.packages,
        "--skip": chosen.skips,
        "--test": chosen.targets,
    }
    for word in found:
        harness = "--" in chosen.options
        if word == "--":
            chosen.options.add(word)
            continue
        if not word.startswith("-"):
            read_name(chosen, word, argument, harness)
            continue

        option, joined, value = split_option(word)
        chosen.options.add(option)
        if option not in (HARNESS_VALUES if harness else CARGO_VALUES):
            continue
        given = [value] if joined else list(islice(found, 1)) or following()
        if option == "--manifest-path":
            given = manifest_packages(given)
        recorded.get(option, []).extend(given)


def read_name(chosen, word, argument, harness):
    if "$" in word and "[@]" in word and not harness:
        chosen.variables.append(word)
        return
    chosen.names.append(word)
    if "$" in argument and argument not in chosen.indirect:
        chosen.indirect.append(argument)


def split_option(word):
    """Return the long name of an option, whether it holds its value, and the value."""
    short = SHORT_OPTIONS.get(word[:2])
    if short and not word.startswith("--"):
        value = word[2:].removeprefix("=")
        return short, bool(value), value
    option, joined, value = word.partition("=")
    return option, bool(joined), value


def manifest_packages(paths):
    """Name the packages of manifests. The root manifest selects the default members."""
    known = {"Cargo.toml": [], "capi/Cargo.toml": ["rax-capi"]}
    paths = map(posixpath.normpath, paths)
    return [package for path in paths for package in known.get(path, [path])]
