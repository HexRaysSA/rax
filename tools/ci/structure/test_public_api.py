"""Small rustdoc graphs for facade paths and cross-crate implementations."""

from pathlib import Path
import unittest

from public_api import PublicApi, former_path


def item(name, kind, data):
    return {"name": name, "visibility": "public", "inner": {kind: data}}


class Fixture:
    def __init__(self, items):
        self.items = items
        self.root = 0
        self.paths = {}
        self.definitions = {}


def module(name, *children):
    return item(name, "module", {"items": children})


def facade():
    api = PublicApi(Path("."))
    api.libraries["rax"] = Fixture({
        0: module("rax", 1, 2),
        1: module("optimize", 3),
        2: item(None, "use", {
            "id": None,
            "source": "optimize",
            "name": "opt",
            "is_glob": False,
        }),
        3: item(None, "use", {"id": 4, "name": "engine", "is_glob": True}),
    })
    api.libraries["rax"].paths[4] = {
        "crate_id": 1,
        "kind": "module",
        "path": ["rax_engine"],
    }
    engine = Fixture({
        0: module("rax_engine", 1),
        1: item("run", "function", {"sig": {"output": {"primitive": "u32"}}}),
    })
    engine.definitions[("rax_engine",), "module"] = 0
    api.libraries["rax_engine"] = engine
    return api


class PublicApiTests(unittest.TestCase):
    def test_alias_and_glob_expand_to_both_public_names(self):
        api = facade()
        api.collect()
        entries = api.inventory(set())
        self.assertIn("function rax::opt::run", entries)
        self.assertIn("function rax::optimize::run", entries)

    def test_changed_return_type_removes_signature_on_both_paths(self):
        old = facade()
        old.collect()
        new = facade()
        new.libraries["rax_engine"].items[1] = item(
            "run", "function", {"sig": {"output": {"primitive": "u64"}}}
        )
        new.collect()
        missing = old.inventory(set()) - new.inventory(set())
        self.assertEqual(len(missing), 2)
        self.assertTrue(all("u32" in signature for signature in missing))

    def test_private_definitions_map_to_their_former_modules(self):
        cases = {
            "rax_user_linux::filesystem::locks::Waiting": "rax::user::linux::fs::locks::Waiting",
            "rax_user_linux::process::State": "rax::user::linux::process::State",
            "rax_user_linux::filesystems::Mount": "rax::user::linux::filesystems::Mount",
            "rax_state::snapshot::CpuState": "rax_state::snapshot::CpuState",
        }
        for current, former in cases.items():
            with self.subTest(current=current):
                self.assertEqual("::".join(former_path(current.split("::"))), former)

    def test_unresolved_alias_fails_closed(self):
        api = facade()
        api.libraries["rax"].items[2]["inner"]["use"]["source"] = "missing"
        with self.assertRaisesRegex(ValueError, "Unresolved re-export"):
            api.collect()

    def test_foreign_trait_is_recorded_on_the_receiver(self):
        api = facade()
        root = api.libraries["rax"]
        root.items[0] = module("rax", 1, 2, 5)
        root.items[5] = item(None, "use", {"id": 6, "name": "Engine", "is_glob": False})
        receiver = {"crate_id": 2, "path": ["rax_types", "Engine"], "kind": "struct"}
        root.paths[6] = receiver
        types = Fixture({
            0: module("rax_types", 1),
            1: item("Engine", "struct", {"generics": {}, "impls": []}),
        })
        types.definitions[("rax_types", "Engine"), "struct"] = 1
        api.libraries["rax_types"] = types

        engine = api.libraries["rax_engine"]
        engine.items[2] = item(None, "impl", {
            "trait": {"path": "Execute"},
            "for": {"resolved_path": {"id": 3}},
            "blanket_impl": None,
        })
        engine.paths[3] = receiver
        api.collect()
        self.assertIn('impl rax::Engine {"path":"Execute"}', api.inventory(set()))
