"""Find engine imports that go through a path kept only for downstream users.

`aliases.toml` registers those re-exports. The scan follows `use` declarations
and qualified names without compiling them. It ignores `cfg` and macro
expansion, and treats a `use` inside a function as one of its module. A name
that arrives through a glob import counts only where it starts a longer path.
It does not look through an ordinary re-export of a crate or module, so an alias
reached that way passes.
"""

import posixpath
import re
from typing import NamedTuple

from modules import IGNORED


ITEM = re.compile(
    r"(?P<public>\bpub\s+)?\b(?:use|extern\s+crate)\s+(?P<tree>[^;]+);"
    r"|\bmod\s+(?P<module>\w+)\s*\{"
    r"|(?P<brace>[{}])"
    r"|(?<![\w:$])(?P<path>(?:::\s*|\$)?[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)+)"
)
KEYWORDS = {"crate", "$crate", "self", "super"}


class Scope(NamedTuple):
    """What one module, written inline or as a file, imports and names."""

    # Each bound name with the paths it may stand for.
    bindings: dict
    # Names that a plain `pub use` binds.
    public: set
    globs: set
    # Qualified names outside `use` declarations.
    paths: set


def leaves(tree):
    """List the path and the bound name of every leaf of a `use` tree."""
    return list(branch(iter(re.findall(r"[$\w]+|[{},*]", tree)), ()))


def branch(tokens, prefix):
    path, name = prefix, None
    for token in tokens:
        if token == "{":
            yield from branch(tokens, path)
            path = prefix
        elif token in {",", "}"}:
            if path != prefix:
                yield leaf(path, name)
            path, name = prefix, None
            if token == "}":
                return
        elif token == "as":
            name = next(tokens)
        else:
            path = (*path, token)
    if path != prefix:
        yield leaf(path, name)


def leaf(path, name):
    if path[-1] == "self" and len(path) > 1:
        path = path[:-1]
    return path, name or path[-1]


def module_path(library, directory, path):
    """Name the module that a source file of a library holds."""
    name = posixpath.relpath(path, directory).removesuffix(".rs")
    parts = name.split("/")
    if parts[-1] == "mod" or name == "lib":
        parts.pop()
    return (library, *parts)


def scopes(source, module):
    """Map a module and each inline module below it to its scope."""
    found = {}
    # Inline modules contribute a name; every other brace contributes None.
    braces = []
    for item in ITEM.finditer(IGNORED.sub(" ", source).replace("r#", "")):
        if item["module"]:
            braces.append(item["module"])
        elif item["brace"] == "{":
            braces.append(None)
        elif item["brace"]:
            if braces:
                braces.pop()
        else:
            inner = (*module, *filter(None, braces))
            scope = found.setdefault(inner, Scope({}, set(), set(), set()))
            if item["path"]:
                scope.paths.add(tuple(re.findall(r"[$\w]+", item["path"])))
                continue
            for path, name in leaves(item["tree"]):
                if name == "*":
                    scope.globs.add(path[:-1])
                    continue
                scope.bindings.setdefault(name, set()).add(path)
                if item["public"]:
                    scope.public.add(name)
    return found


class Modules:
    """The scopes of all engine modules. Each source is scanned on first use."""

    def __init__(self, read, files, libraries):
        self.read = read
        self.sources = {
            module_path(library, directory, path): path
            for library, directory in libraries.items()
            for path in files
            if path.startswith(f"{directory}/") and path.endswith(".rs")
        }
        self.scanned = {}

    def of_source(self, module):
        """Map the modules in the source file of `module` to their scopes."""
        if module not in self.scanned:
            self.scanned[module] = scopes(self.read(self.sources[module]), module)
        return self.scanned[module]

    def scope(self, module):
        """Return the scope of a module, or None if it imports and names nothing."""
        for length in range(len(module), 0, -1):
            if module[:length] in self.sources:
                return self.of_source(module[:length]).get(module)
        return None


def resolve(path, module, scope, libraries, active=frozenset()):
    """List the absolute paths that a path may stand for in a module.

    `active` holds the names under resolution, since `use fs::fs` starts with the
    name that it binds. A name without a binding is an item of the module.
    """
    first, *rest = path
    if first == "super":
        parent = module[:-1]
        while rest and rest[0] == "super":
            parent, rest = parent[:-1], rest[1:]
        return [(*parent, *rest)]
    if first in KEYWORDS:
        return [(*(module if first == "self" else module[:1]), *rest)]
    if first in scope.bindings and first not in active:
        return [
            (*target, *rest)
            for bound in scope.bindings[first]
            for target in resolve(bound, module, scope, libraries, active | {first})
        ]
    return [tuple(path) if first in libraries else (*module, *path)]


def glob_targets(module, scope, libraries):
    """List the modules whose names a module imports with `*`."""
    return {
        target
        for path in scope.globs
        if path
        for target in resolve(path, module, scope, libraries)
    }


def inherited(path, module, scope, modules, libraries, seen=frozenset()):
    """List what a path may stand for if a glob import brings its first name."""
    for glob in glob_targets(module, scope, libraries) - seen:
        yield (*glob, *path)
        origin = modules.scope(glob)
        if origin is None:
            continue
        # A glob import from another crate brings only its public names.
        visible = origin.bindings if glob[0] == module[0] else origin.public
        if path[0] in visible:
            yield from resolve(path, glob, origin, libraries)
        else:
            yield from inherited(path, glob, origin, modules, libraries, seen | {glob})


def names(module, scope, modules, libraries):
    """Collect the absolute paths that a module imports or names."""
    imports = [
        (path, frozenset({name})) for name, bound in scope.bindings.items() for path in bound
    ]
    found = glob_targets(module, scope, libraries)
    for path, active in (*imports, *((path, frozenset()) for path in scope.paths)):
        found.update(resolve(path, module, scope, libraries, active))
        if path[0] not in KEYWORDS and path[0] not in libraries and path[0] not in scope.bindings:
            found.update(inherited(path, module, scope, modules, libraries))
    return found


def registered(register):
    """Map each alias to the path beside whose other items it may be used, if any."""
    return {
        path: tuple(group["beside"].split("::")) if "beside" in group else None
        for group in register.get("aliases", ())
        for tree in group["paths"]
        for path, _ in leaves(tree)
    }


def definition(alias, modules, libraries):
    """Follow the public re-export of an alias. There is none if it is stale."""
    *parent, name = alias
    parent = tuple(parent)
    scope = modules.scope(parent)
    if scope is None or name not in scope.public:
        return None
    return min(
        target
        for bound in scope.bindings[name]
        for target in resolve(bound, parent, scope, libraries, frozenset({name}))
    )


def alias_errors(register, read, files, libraries):
    """Require engine crates to import the definition behind each registered alias.

    `libraries` maps the Rust name of each engine library to its source directory.
    """
    for group in register.get("aliases", ()):
        if not group.get("reason"):
            yield f"aliases: {group['paths'][0]} needs a reason"

    aliases = registered(register)
    # Both an alias and its uses spell out the last name of the path.
    spelled = re.compile(rf"\b(?:{'|'.join(sorted({alias[-1] for alias in aliases}))})\b")
    modules = Modules(read, files, libraries)
    defined = {}
    for alias in sorted(aliases):
        target = definition(alias, modules, libraries)
        if target is None:
            yield f"aliases: {'::'.join(alias)} is no public re-export"
        else:
            defined[alias] = target

    for root, path in sorted(modules.sources.items(), key=lambda source: source[1]):
        if not spelled.search(read(path)):
            continue
        used = set().union(
            *(
                names(module, scope, modules, libraries)
                for module, scope in modules.of_source(root).items()
            )
        )
        for alias, target in defined.items():
            if not any(name[:len(alias)] == alias for name in used):
                continue
            if aliases[alias] and beside(aliases[alias], root[0], used, aliases):
                continue
            yield f"{path}: import {'::'.join(target)} instead of {'::'.join(alias)}"


def beside(parent, library, used, aliases):
    """Tell whether a source implements or uses the interface below `parent`.

    The packages `rax-smir-*` implement `rax-smir`, so they share its interface.
    Another package has to use an item that is no alias itself.
    """
    return library.startswith(parent[0]) or any(
        name[:len(parent)] == parent
        and not any(alias[:len(name)] == name or name[:len(alias)] == alias for alias in aliases)
        for name in used
    )
