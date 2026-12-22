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
ITEM = re.compile(
    rf'(?:#\[path\s*=\s*"(?P<path>[^"]+)"\]\s*{ATTRIBUTES})?'
    r"(?:pub(?:\([^)]*\))?\s+)?mod\s+(?:r#)?(?P<module>\w+)\s*(?P<body>[;{])"
    r'|include!\s*\(\s*"(?P<include>[^"]+)"'
    rf"|#\[(?:\w+::)*test\]\s*{ATTRIBUTES}(?:pub\s+)?(?:async\s+)?fn\s+(?P<test>\w+)"
    r"|(?P<brace>[{}])"
)


def strip(source):
    """Blank comments and literals but keep the short strings that name files."""

    def replacement(match):
        text = match[0]
        keep = text[0] == '"' and not re.search(r"[{}\n]", text)
        return text if keep else " "

    return IGNORED.sub(replacement, source)


class Scan:
    """Reachable files, and the tests declared by each package's library."""

    def __init__(self, read, files):
        self.read = read
        self.files = set(files)
        self.reached = set()
        self.tests = {}

    def target(self, package, root, *, library=False):
        names = self.tests.setdefault(package, set()) if library else None
        self._visit(os.path.normpath(root), True, (), names)

    def _visit(self, path, directory_module, scope, names):
        if path not in self.files or path in self.reached:
            return
        self.reached.add(path)

        here, filename = os.path.split(path)
        base = here if directory_module else os.path.join(here, filename.removesuffix(".rs"))
        # Inline modules contribute a name; every other brace contributes None.
        braces = []
        for item in ITEM.finditer(strip(self.read(path))):
            inline = [name for name in braces if name]
            if item["brace"] == "{":
                braces.append(None)
            elif item["brace"] == "}":
                if braces:
                    braces.pop()
            elif item["include"]:
                included = os.path.normpath(os.path.join(here, item["include"]))
                self._visit(included, True, (*scope, *inline), names)
            elif item["test"]:
                if names is not None:
                    names.add("::".join((*scope, *inline, item["test"])))
            elif item["body"] == "{":
                braces.append(item["module"])
            else:
                self._declared(item, here, base, (*scope,), inline, names)

    def _declared(self, item, here, base, scope, inline, names):
        module = item["module"]
        nested = (*scope, *inline, module)
        directory = os.path.join(base, *inline)
        if item["path"]:
            parent = directory if inline else here
            override = os.path.normpath(os.path.join(parent, item["path"]))
            self._visit(override, True, nested, names)
            return

        self._visit(os.path.join(directory, f"{module}.rs"), False, nested, names)
        self._visit(os.path.join(directory, module, "mod.rs"), True, nested, names)
