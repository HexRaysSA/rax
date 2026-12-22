import unittest

from aliases import alias_errors, leaves, scopes


LIBRARIES = {"rax_cpu": "crates/cpu/src", "rax_ir": "crates/ir/src", "rax_vm": "crates/vm/src"}
SOURCES = {
    "crates/cpu/src/lib.rs": "pub mod memory;\npub use memory::mmu;\n",
    "crates/cpu/src/memory/mod.rs": "pub mod mmu;\n",
    "crates/cpu/src/memory/mmu.rs": "pub struct Mmu;\n",
    "crates/ir/src/lib.rs": "pub mod ops;\npub mod types;\n",
    "crates/ir/src/ops.rs": "pub struct Op;\n",
    "crates/ir/src/types.rs": "pub use rax_cpu::memory::Width;\npub struct Address;\n",
    "crates/vm/src/lib.rs": "",
}
REGISTER = {"aliases": [{"reason": "Former path.", "paths": ["rax_cpu::mmu"]}]}
MMU = "import rax_cpu::memory::mmu instead of rax_cpu::mmu"


def errors(register=REGISTER, **changed):
    """Check the sources with some modules of the last crate replaced."""
    vm = {f"crates/vm/src/{name}.rs": text for name, text in changed.items()}
    sources = {**SOURCES, **vm}
    return list(alias_errors(register, sources.__getitem__, sorted(sources), LIBRARIES))


class AliasTests(unittest.TestCase):
    def test_use_trees_expand_to_paths_and_names(self):
        self.assertEqual(
            leaves("a::{self, b::{C as D, *}, r_e}"),
            [
                (("a",), "a"),
                (("a", "b", "C"), "D"),
                (("a", "b", "*"), "*"),
                (("a", "r_e"), "r_e"),
            ],
        )

    def test_definitions_and_canonical_imports_pass(self):
        self.assertEqual(errors(), [])
        self.assertEqual(errors(lib="use rax_cpu::memory::mmu::Mmu;\nuse rax_cpu::memory;\n"), [])

    def test_every_spelling_of_an_alias_fails(self):
        for source in (
            "use rax_cpu::mmu::Mmu;",
            "use rax_cpu::{memory, mmu::{self, Mmu}};",
            "pub(crate) use rax_cpu::mmu as translation;",
            "fn walk(mmu: &rax_cpu::mmu::Mmu) {}",
            "fn walk() { rax_cpu :: mmu :: walk(); }",
            "use rax_cpu as cpu;\nfn walk(mmu: &cpu::mmu::Mmu) {}",
            "use rax_cpu::*;\nfn walk(mmu: &mmu::Mmu) {}",
            "mod tests {\n    use rax_cpu::mmu::Mmu;\n}",
            "fn walk() { ::rax_cpu::mmu::walk(); }",
            "extern crate rax_cpu as cpu;\nfn walk() { cpu::mmu::walk(); }",
            "use rax_cpu::r#mmu::Mmu;",
        ):
            with self.subTest(source=source):
                self.assertEqual(errors(lib=source), [f"crates/vm/src/lib.rs: {MMU}"])

    def test_names_inherited_from_a_parent_module_are_followed(self):
        walk = "use super::*;\nfn walk(mmu: &cpu::mmu::Mmu) {}"
        child = {"run/mod": walk}
        grandchild = {"run/mod": "use super::*;", "run/step": walk}
        for sources, path in ((child, "run/mod"), (grandchild, "run/step")):
            with self.subTest(path=path):
                self.assertEqual(
                    errors(lib="use rax_cpu as cpu;", **sources),
                    [f"crates/vm/src/{path}.rs: {MMU}"],
                )
                self.assertEqual(errors(lib="use rax_cpu::memory as cpu;", **sources), [])

    def test_glob_imports_bring_only_public_names_of_another_crate(self):
        walk = "use rax_ir::*;\nfn walk(mmu: &cpu::mmu::Mmu) {}"
        for visibility, found in (("pub ", [f"crates/vm/src/lib.rs: {MMU}"]), ("", [])):
            sources = {**SOURCES, "crates/vm/src/lib.rs": walk}
            sources["crates/ir/src/lib.rs"] += f"{visibility}use rax_cpu as cpu;\n"
            with self.subTest(visibility=visibility):
                self.assertEqual(
                    list(alias_errors(REGISTER, sources.__getitem__, sources, LIBRARIES)), found
                )

    def test_comments_strings_and_local_names_are_no_use(self):
        for source in (
            "// rax_cpu::mmu::Mmu",
            'const NAME: &str = "rax_cpu::mmu::Mmu";',
            "mod mmu {\n    pub struct Mmu;\n}\nuse mmu::Mmu;",
            "fn walk(mmu: Mmu) { mmu.walk(); }",
        ):
            with self.subTest(source=source):
                self.assertEqual(errors(lib=source), [])

    def test_the_owning_crate_also_imports_the_definition(self):
        for path in ("crate::mmu", "super::super::mmu"):
            sources = {**SOURCES, "crates/cpu/src/memory/mmu.rs": f"use {path}::Mmu;\n"}
            with self.subTest(path=path):
                self.assertEqual(
                    list(alias_errors(REGISTER, sources.__getitem__, sources, LIBRARIES)),
                    [f"crates/cpu/src/memory/mmu.rs: {MMU}"],
                )

    def test_adapters_use_an_alias_beside_other_items_of_its_owner(self):
        group = {"reason": "Adapters.", "paths": ["rax_ir::types::Width"], "beside": "rax_ir"}
        register = {"aliases": [group]}
        error = (
            "crates/vm/src/lib.rs: import rax_cpu::memory::Width "
            "instead of rax_ir::types::Width"
        )
        self.assertEqual(errors(register, lib="use rax_ir::types::Width;"), [error])
        self.assertEqual(errors(register, lib="use rax_ir::types::{Address, Width};"), [])
        self.assertEqual(errors(register, lib="use rax_ir::{ops::Op, types::Width};"), [])

        implementation = {**SOURCES, "crates/ir/host/src/lib.rs": "use rax_ir::types::Width;"}
        libraries = {**LIBRARIES, "rax_ir_host": "crates/ir/host/src"}
        found = alias_errors(register, implementation.__getitem__, implementation, libraries)
        self.assertEqual(list(found), [])

    def test_the_register_lists_existing_re_exports_with_a_reason(self):
        register = {"aliases": [{"paths": ["rax_cpu::{mmu, memory, gone}", "rax_cpu::gone::mmu"]}]}
        self.assertEqual(
            errors(register),
            [
                "aliases: rax_cpu::{mmu, memory, gone} needs a reason",
                "aliases: rax_cpu::gone is no public re-export",
                "aliases: rax_cpu::gone::mmu is no public re-export",
                "aliases: rax_cpu::memory is no public re-export",
            ],
        )

    def test_inline_modules_have_their_own_scope(self):
        found = scopes("use a::B;\nmod tests {\n    fn f() {}\n    use super::B;\n}\n", ("x",))
        self.assertEqual(found[("x",)].bindings, {"B": {("a", "B")}})
        self.assertEqual(found[("x", "tests")].bindings, {"B": {("super", "B")}})


if __name__ == "__main__":
    unittest.main()
