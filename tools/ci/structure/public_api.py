"""Inventory downstream names from a directory of public rustdoc JSON files."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys


# Rustdoc reports the defining path for types in private modules, even
# when only the containing public field or function is nameable. The longest
# matching prefix gives the former path of such a type.
PRIVATE_OWNERS = {
    "rax_model_hexagon": "rax::isa::hexagon",
    "rax_observability": "rax::observability",
    "rax_user_core": "rax::user",
    "rax_user_darwin": "rax::user::darwin",
    "rax_user_linux": "rax::user::linux",
    "rax_user_linux::filesystem": "rax::user::linux::fs",
    "rax_user_windows": "rax::user::windows",
}

# The pre-extraction JSON omitted definition IDs for these parameter types.
LEGACY_TYPES = {
    "Reservation": "rax::memory::reservations::Reservation",
    "ShiftCount": "rax::smir::lower::x86_64::ShiftCount",
}


def former_path(path):
    """Return the facade path that held a private definition."""
    for length in range(len(path), 0, -1):
        owner = PRIVATE_OWNERS.get("::".join(path[:length]))
        if owner is not None:
            return (owner, *path[length:])
    return tuple(path)


class Library:
    def __init__(self, path):
        with path.open() as stream:
            doc = json.load(stream)

        self.root = doc["root"]
        self.items = {int(key): value for key, value in doc["index"].items()}
        self.paths = {int(key): value for key, value in doc["paths"].items()}
        self.definitions = {
            (tuple(item["path"]), item["kind"]): key
            for key, item in self.paths.items()
            if item["crate_id"] == 0 and key in self.items
        }


class PublicApi:
    def __init__(self, directory):
        self.directory = directory
        self.libraries = {}
        self.exports = defaultdict(set)
        self.names = defaultdict(set)
        self.signatures = []

    def library(self, name):
        if name not in self.libraries:
            self.libraries[name] = Library(self.directory / f"{name}.json")
        return self.libraries[name]

    def resolve(self, library, key):
        """Rustdoc IDs are local. Follow a re-export through its defining crate."""
        target = library.paths.get(key)
        if not target or target["crate_id"] == 0:
            return library, key

        path = tuple(target["path"])
        if not path[0].startswith("rax_"):
            return library, key

        owner = self.library(path[0])
        return owner, owner.definitions[path, target["kind"]]

    def walk(self, library, key, prefix, ancestors, alias=None, glob=False, siblings=()):
        library, key = self.resolve(library, key)
        if (library, key) in ancestors:
            return

        ancestors = ancestors | {(library, key)}
        item = library.items.get(key)
        if item is None:
            external = library.paths[key]
            if glob:
                raise ValueError(f"Unresolved public glob at {prefix}: {external}")
            self.exports[prefix + (alias,)].add(external["kind"])
            return

        kind, data = next(iter(item["inner"].items()))
        if kind == "use":
            target = data["id"]
            if target is None:
                # A module named like a built-in attribute (e.g. optimize)
                # can lose its import ID even though the sibling is present.
                matches = [
                    sibling for sibling in siblings
                    if library.items[sibling]["name"] == data["source"]
                ]
                if len(matches) != 1:
                    raise ValueError(f"Unresolved re-export at {prefix}: {data}")
                target = matches[0]

            self.walk(library, target, prefix, ancestors, data["name"], data["is_glob"])
            return

        path = prefix if glob else prefix + (alias or item["name"],)
        if not glob:
            self.exports[path].add(kind)
            self.names[library, key].add(path)
            if kind in {"struct", "enum", "union", "trait"}:
                self.signatures.append((library, path, kind, data["generics"]))
            elif kind in {"function", "type_alias", "assoc_type", "static"}:
                self.signatures.append((library, path, kind, data))
            elif kind in {"constant", "assoc_const"}:
                self.signatures.append((library, path, kind, data["type"]))

        if kind in {"module", "trait"}:
            for child in data["items"]:
                member = library.items[child]
                if kind == "trait" or member["visibility"] == "public":
                    self.walk(library, child, path, ancestors, siblings=data["items"])
        elif kind == "enum":
            for variant in data["variants"]:
                self.walk(library, variant, path, ancestors)
        elif kind in {"struct", "variant", "union"}:
            shape = data.get("kind", {})
            fields = data.get("fields", [])
            if isinstance(shape, dict):
                record = shape.get("plain", shape.get("struct", {}))
                fields = record.get("fields", shape.get("tuple", []))
            for position, field in enumerate(fields):
                if field is not None:
                    name = library.items[field]["name"] or str(position)
                    self.exports[path + (name,)].add("struct_field")
                    field_type = library.items[field]["inner"]["struct_field"]
                    self.signatures.append((library, path + (name,), "field", field_type))

        if kind in {"struct", "enum", "union", "primitive"}:
            for implementation in data["impls"]:
                block = library.items[implementation]["inner"]["impl"]
                if block["trait"] is not None:
                    continue
                for child in block["items"]:
                    if library.items[child]["visibility"] == "public":
                        self.walk(library, child, path, ancestors)

    def collect(self):
        root = self.library("rax")
        self.walk(root, root.root, (), frozenset())
        # A foreign type can gain a trait in the crate that defines the
        # trait. Rustdoc may also list From<T> for U among T's impls.
        # Attribute each implementation to its actual receiver.
        for library in list(self.libraries.values()):
            for item in library.items.values():
                block = item["inner"].get("impl")
                if not block or not block["trait"] or block["blanket_impl"] is not None:
                    continue
                receiver = block["for"].get("resolved_path")
                if receiver is None:
                    continue
                identity = self.resolve(library, receiver["id"])
                for path in self.names.get(identity, ()):
                    self.signatures.append((library, path, "impl", block["trait"]))

    def normalize(self, library, value, preferred):
        if isinstance(value, list):
            return [self.normalize(library, part, preferred) for part in value]
        if not isinstance(value, dict):
            return value

        if "id" in value and "path" in value:
            owner, key = self.resolve(library, value["id"])
            names = self.names.get((owner, key), set())
            if names:
                path = min(names & preferred or names)
            elif value["id"] in library.paths:
                path = library.paths[value["id"]]["path"]
                definition = owner.items.get(key, {}).get("inner", {})
                if "type_alias" in definition and value.get("args") is None:
                    underlying = definition["type_alias"]["type"]
                    if "resolved_path" in underlying:
                        return self.normalize(owner, underlying["resolved_path"], preferred)
                path = former_path(path)
            else:
                # Private parameter types can lack a public definition.
                path = (LEGACY_TYPES.get(value["path"], value["path"]),)
            value = dict(value, path="::".join(path))
            del value["id"]

        if "is_c_variadic" in value:
            value = dict(value, inputs=[ty for _, ty in value["inputs"]])
        return {
            key: self.normalize(library, part, preferred)
            for key, part in value.items()
            if key != "has_body"
        }

    def inventory(self, preferred):
        entries = {
            f"{kind} {'::'.join(path)}"
            for path, kinds in self.exports.items()
            for kind in kinds
        }
        for library, path, kind, signature in self.signatures:
            normalized = self.normalize(library, signature, preferred)
            details = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
            entries.add(f"{kind} {'::'.join(path)} {details}")
        return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()

    api = PublicApi(args.directory)
    api.collect()
    if args.baseline is None:
        for entry in sorted(api.inventory(set())):
            print(entry)
        return

    original = PublicApi(args.baseline)
    original.collect()
    shared = api.exports.keys() & original.exports.keys()
    baseline = original.inventory(shared)
    current = api.inventory(shared)
    missing = baseline - current
    print(
        f"{len(baseline)} baseline entries, {len(current)} current, "
        f"{len(missing)} missing, {len(current - baseline)} added",
        file=sys.stderr,
    )
    for entry in sorted(missing):
        print(entry)
    if missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
