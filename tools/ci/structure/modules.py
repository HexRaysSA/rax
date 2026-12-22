"""Follow Rust module declarations from Cargo targets without compiling them.

The scan ignores `cfg`, so a module counts as reachable when any host or
feature selection could compile it.
"""

import os
import re


# Longer literals and comments may contain braces or text resembling items.
IGNORED = re.compile(
    r"//[^\n]*"
    r"|/\*.*?\*/"
    r'|r(?P<hashes>#*)".*?"(?P=hashes)'
    r'|b?"(?:\\.|[^"\\])*"'
    r"|'(?:\\.|[^'\\])'",
    re.DOTALL,
)
ATTRIBUTES = r"(?:#\[[^\]]*\]\s*)*"
# The lookahead rejects most characters without trying each alternative.
ITEM = re.compile(
    rf"(?=[#pmi{{}}])(?:(?P<attributes>{ATTRIBUTES})"
    r"(?:pub(?:\([^)]*\))?\s+)?mod\s+(?:r#)?(?P<module>\w+)\s*(?P<body>[;{])"
    r'|(?P<include>include!)\s*[(\[]\s*(?:"(?P<file>[^"]+)")?'
    rf"|#\[(?:\w+::)*test\]\s*{ATTRIBUTES}(?:pub\s+)?(?:async\s+)?fn\s+(?P<test>\w+)"
    r"|(?P<brace>[{}]))"
)
# `#[path = "file"]` or `#[cfg_attr(condition, path = "file")]`
OVERRIDE = re.compile(
    r'#\[\s*(?P<condition>cfg_attr\([^\]]*?,\s*)?path\s*=\s*(?:"(?P<path>[^"]+)")?'
)


def strip(source):
    """Blank comments and literals but keep the short strings that name files."""

    def replacement(match):
        text = match[0]
        keep = text[0] == '"' and not re.search(r"[{}\n]", text)
        return text if keep else " "

    return IGNORED.sub(replacement, source)


def locations(attributes):
    """List the files that the attributes of a module may select.

    `None` stands for the default file, which a conditional path leaves in use.
    """
    overrides = [match for match in OVERRIDE.finditer(attributes) if match["path"]]
    paths = [match["path"] for match in overrides]
    if all(match["condition"] for match in overrides):
        paths.append(None)
    return paths


def items(source):
    """List tests, includes and module declarations inside their inline modules.

    Each entry holds the kind, the enclosing inline modules, the name or included
    file, and the files that a module may use.
    """
    found = []
    # Inline modules contribute a name; every other brace contributes None.
    braces = []
    for item in ITEM.finditer(strip(source)):
        if item["brace"] == "{":
            braces.append(None)
        elif item["brace"] == "}":
            if braces:
                braces.pop()
        elif item["body"] == "{":
            braces.append(item["module"])
        else:
            inline = tuple(name for name in braces if name)
            kind = next(kind for kind in ("include", "test", "module") if item[kind])
            name = (item["file"] or "") if kind == "include" else item[kind]
            files = locations(item["attributes"]) if kind == "module" else []
            found.append((kind, inline, name, files))
    return found


class Scan:
    """Reachable files, and the tests of each library and integration target."""

    def __init__(self, read, files):
        self.read = read
        self.files = set(files)
        self.items = {}
        # Tests by package, and by package and integration target.
        self.libraries = {}
        self.integration = {}

    @property
    def reached(self):
        return self.items.keys()

    def target(self, package, root, *, library=False, test=None):
        names = set()
        self._visit(os.path.normpath(root), True, (), names, set())
        if library:
            self.libraries[package] = names
        if test:
            self.integration[package, test] = names

    def _visit(self, path, directory_module, scope, names, visited):
        if path not in self.files or path in visited:
            return
        visited.add(path)
        # Targets that share a source name its tests differently.
        if path not in self.items:
            self.items[path] = items(self.read(path))

        here, filename = os.path.split(path)
        base = here if directory_module else os.path.join(here, filename.removesuffix(".rs"))
        for kind, inline, name, places in self.items[path]:
            nested = (*scope, *inline, name)
            directory = os.path.join(base, *inline)
            if kind == "test":
                names.add("::".join(nested))
            elif kind == "include":
                included = os.path.normpath(os.path.join(here, name))
                self._visit(included, True, nested[:-1], names, visited)
            for override in filter(None, places):
                parent = directory if inline else here
                source = os.path.normpath(os.path.join(parent, override))
                self._visit(source, True, nested, names, visited)
            if None in places:
                self._visit(os.path.join(directory, f"{name}.rs"), False, nested, names, visited)
                self._visit(os.path.join(directory, name, "mod.rs"), True, nested, names, visited)
