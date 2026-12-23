"""Broken links, anchors and paths that the documentation checks must reject."""

import unittest

import documents


class DocumentTests(unittest.TestCase):
    def errors(self, pages, *files, exempt=()):
        """Check some pages in a repository that also tracks `files`."""
        return list(documents.link_errors(pages.__getitem__, [*pages, *files], exempt))


class LinkTests(DocumentTests):
    def test_broken_links_fail_only_in_maintained_documents(self):
        pages = {
            "docs/guide.md": "# Here\n[a](gone.md) [b](../src/) [c](#here) [d](https://x.y/z)",
            "docs/architecture/arm/README.md": "[a](gone.md)",
            "docs/development/testing/README.md": "[a](gone.md)",
            "docs/specifications/isa.md": "[a](gone.md)",
            "docs/development/testing/report-2026-10-15.md": "[a](gone.md)",
            "docs/example.md": "```\n[a](gone.md)\n```",
        }
        self.assertEqual(
            self.errors(pages, "src/lib.rs"),
            [
                "docs/architecture/arm/README.md: broken link to gone.md",
                "docs/development/testing/README.md: broken link to gone.md",
                "docs/guide.md: broken link to gone.md",
            ],
        )

    def test_every_form_of_a_link_is_resolved(self):
        for link in (
            "[a](%s)",
            "[a](\n%s)",
            '[a](%s "Title")',
            "[a](%s 'Title')",
            "[a](<%s>)",
            "[`a[0]`](%s)",
            "[![a](here.png)](%s)",
            "[![a](%s)](here.png)",
            '<img width="128" src="%s" alt="a" />',
            "<a\n  href='%s'>a</a>",
            "[a][1]\n\n[1]: %s",
            '[a b][]\n\n[A  B]: <%s> "Title"',
        ):
            with self.subTest(link=link):
                files = ("docs/here.md", "docs/here.png", "docs/a(1).png")
                for target in ("here.md", "a(1).png"):
                    pages = {"docs/guide.md": link % target, "docs/here.md": ""}
                    self.assertEqual(self.errors(pages, *files), [])
                self.assertEqual(
                    self.errors({"docs/guide.md": link % "gone.md"}, *files[1:]),
                    ["docs/guide.md: broken link to gone.md"],
                )

    def test_links_after_a_code_block_are_resolved(self):
        for block in (
            "```sh\ntrue\n```",
            "- ```sh\n  true\n  ```",
            "> ~~~\n> true\n> ~~~",
            "```inline``` code opens no block.",
        ):
            with self.subTest(block=block):
                self.assertEqual(
                    self.errors({"docs/guide.md": f"{block}\n\n[a](gone.md)"}),
                    ["docs/guide.md: broken link to gone.md"],
                )

    def test_unpaired_backticks_hide_no_link_of_the_next_block(self):
        for text in (
            "- a ` b\n- [a](gone.md) ` c",
            "1. a ` b\n2. [a](gone.md) ` c",
            "| a ` |\n| [a](gone.md) ` |",
            "a ` b\n# [a](gone.md) ` c",
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    self.errors({"docs/guide.md": text}),
                    ["docs/guide.md: broken link to gone.md"],
                )

    def test_a_line_number_makes_no_target_external(self):
        self.assertEqual(
            self.errors({"docs/guide.md": "[a](gone.md:10)"}),
            ["docs/guide.md: broken link to gone.md:10"],
        )

    def test_code_and_external_targets_are_no_local_links(self):
        for text in (
            "`[a](gone.md)` ``<img src='gone.png'>``",
            "~~~md\n[a](gone.md)\n~~~",
            "````md\n```\n[a](gone.md)\n```\n````",
            "[a](mailto:a@b.c) [b](HTTPS://x.y) <img src='//x.y/z.png'>",
            "`a[0][1]` and a[0][1], but no footnote[^1]\n\n[^1]: text",
        ):
            with self.subTest(text=text):
                self.assertEqual(self.errors({"docs/guide.md": text}), [])

    def test_reference_links_need_a_definition(self):
        links = "[a][one] [b][Two] [three][] [c][gone]\n[gone][]"
        definitions = "[one]: a.png\n[two]: a.png\n[THREE]: a.png"
        self.assertEqual(
            self.errors({"docs/guide.md": f"{links}\n\n{definitions}\n"}, "docs/a.png"),
            ["docs/guide.md: no definition for the link [gone]"] * 2,
        )

    def test_anchors_name_a_heading(self):
        target = (
            "# `Vec` & [layout](x.md)\n## Tests\n### Tests ###\n## A_b-c, d/e: 1.2\n"
            '<a id="named"></a>\n```\n# In a script\n```\n#No heading\n'
        )
        valid = ("vec--layout", "tests", "tests-1", "a_b-c-de-12", "named")
        for anchor in valid:
            with self.subTest(anchor=anchor):
                pages = {
                    "docs/guide.md": f"[a](page.md#{anchor})",
                    "docs/page.md": f"{target}[b](#{anchor})",
                    "docs/x.md": "",
                }
                self.assertEqual(self.errors(pages), [])

        for anchor in ("in-a-script", "no-heading", "tests-2", "Tests", "gone"):
            with self.subTest(anchor=anchor):
                pages = {
                    "docs/guide.md": f"[a](page.md#{anchor})",
                    "docs/page.md": f"{target}<a href='#{anchor}'>",
                    "docs/x.md": "",
                }
                self.assertEqual(
                    self.errors(pages),
                    [
                        f"docs/guide.md: no heading for the link to page.md#{anchor}",
                        f"docs/page.md: no heading for the link to #{anchor}",
                    ],
                )

        # Only Markdown has headings. A viewer numbers the lines and pages of other files.
        self.assertEqual(self.errors({"docs/guide.md": "[a](a.c#L10)"}, "docs/a.c"), [])


class PathTests(DocumentTests):
    def test_reference_pages_have_to_need_their_exemption(self):
        pages = {
            "docs/development/emulation/qemu.md": "`tests/gone.c`",
            "docs/development/emulation/README.md": "`tests/gone.c`",
            "docs/development/emulation/repaired.md": "[a](qemu.md)",
        }
        exempt = ["qemu.md", "repaired.md", "removed.md"]
        self.assertEqual(
            self.errors(pages, exempt=[f"docs/development/emulation/{name}" for name in exempt]),
            [
                "docs/development/emulation/README.md: obsolete path tests/gone.c",
                "docs/development/emulation/removed.md: remove the stale REFERENCE_PAGES entry",
                "docs/development/emulation/repaired.md: remove the stale REFERENCE_PAGES entry",
            ],
        )

    def test_obsolete_paths_fail_only_in_maintained_documents(self):
        pages = {
            "docs/guide.md": "`crates/a/src/gone.rs` `crates/a/src/` `crates/{name}/src/`",
            "crates/a/README.md": "`src/gone.rs` `tools/gone.py`",
            "docs/report-2026-10-15.md": "`crates/a/src/gone.rs`",
            documents.MIGRATION_RECORD: "`crates/a/src/gone.rs`\n```\ntools/gone.py\n```",
        }
        self.assertEqual(
            self.errors(pages, "crates/a/src/lib.rs"),
            [
                "crates/a/README.md: obsolete path src/gone.rs",
                "crates/a/README.md: obsolete path tools/gone.py",
                "docs/guide.md: obsolete path crates/a/src/gone.rs",
            ],
        )

    def test_paths_below_every_root_directory_are_checked(self):
        for directory in (
            ".github", "capi", "crates", "docs", "examples", "guests", "src", "tests", "tools",
        ):
            with self.subTest(directory=directory):
                named = f"`{directory}/a/here.txt` `{directory}/a/gone.txt`"
                self.assertEqual(
                    self.errors({"README.md": named}, f"{directory}/a/here.txt"),
                    [f"README.md: obsolete path {directory}/a/gone.txt"],
                )

    def test_paths_inside_commands_are_checked(self):
        for text in (
            "```sh\npython3 -B %s --all\n```",
            "- Run:\n  ~~~\n  ./%s\n  ~~~",
            "> ```\n> python3 %s\n> ```",
            "1. ```sh\n   python3 %s\n   ```\n\n[Outside](https://x.y) the block",
            "Run `python3 -B\n%s --all` first.",
            "```sh\nout=$(python3 \"%s\")\n",
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    self.errors({"docs/guide.md": text % "tools/a/run.py"}, "tools/a/run.py"), []
                )
                self.assertEqual(
                    self.errors({"docs/guide.md": text % "tools/a/gone.py"}, "tools/a/run.py"),
                    ["docs/guide.md: obsolete path tools/a/gone.py"],
                )

    def test_wildcards_and_placeholders_leave_their_directory_to_check(self):
        for name in ("*.py", "run_*.py", "<name>.py", "$name.py", "{name}.py", "[ab].py"):
            with self.subTest(name=name):
                text = f"```\npython3 tools/a/{name} tools/gone/{name}\n```"
                self.assertEqual(
                    self.errors({"docs/guide.md": text}, "tools/a/run.py"),
                    ["docs/guide.md: obsolete path tools/gone"],
                )

    def test_paths_of_other_trees_are_ignored(self):
        text = (
            "```\ngit show HEAD:src/gone.rs\ncurl https://x.y/docs/gone.md\n"
            "cat /tmp/tools/gone.py \"$OUT/tests/gone\" ../docs/gone.md\n```\n"
            "Outside code, tools/gone.py is a plain word."
        )
        self.assertEqual(self.errors({"docs/guide.md": text}, "src/lib.rs"), [])

    def test_every_alternative_of_a_path_must_exist(self):
        for quoted in ("`%s`", "```\n%s\n```"):
            with self.subTest(quoted=quoted):
                named = "crates/{a,gone}/src/ crates/a/src/{x, y,z{1,2}}.rs"
                self.assertEqual(
                    self.errors(
                        {"docs/guide.md": quoted % named},
                        "crates/a/src/x.rs",
                        "crates/a/src/z1.rs",
                    ),
                    [
                        "docs/guide.md: obsolete path crates/a/src/y.rs",
                        "docs/guide.md: obsolete path crates/a/src/z2.rs",
                        "docs/guide.md: obsolete path crates/gone/src/",
                    ],
                )

    def test_paths_may_start_at_a_directory_above_the_page(self):
        named = "`src/lib.rs` `src/own.rs` `tests/gone/`"
        pages = {"AGENTS.md": named, "crates/a/docs/guide.md": named, "tests/README.md": named}
        self.assertEqual(
            self.errors(pages, "src/lib.rs", "crates/a/src/own.rs"),
            [
                "AGENTS.md: obsolete path src/own.rs",
                "AGENTS.md: obsolete path tests/gone/",
                "crates/a/docs/guide.md: obsolete path tests/gone/",
                "tests/README.md: obsolete path src/own.rs",
                "tests/README.md: obsolete path tests/gone/",
            ],
        )

    def test_dated_records_may_name_the_root_sources_of_their_commit(self):
        record = "docs/architecture/user-mode/windows-crt-exit.md"
        named = "`src/user/{gone,lost}.rs` `tests/gone.rs` `crates/gone/src/`"
        pages = {record: named, "docs/architecture/user-mode/windows-crt.md": "`src/gone.rs`"}
        self.assertEqual(
            self.errors(pages),
            [
                f"{record}: obsolete path crates/gone/src/",
                "docs/architecture/user-mode/windows-crt.md: obsolete path src/gone.rs",
            ],
        )

    def test_former_root_paths_fail_everywhere(self):
        command = "```sh\nrax --kernel linux-aarch64/Image \\\n    --initrd ./initrd.cpio.gz\n```"
        current = (
            "```sh\nrax --kernel guests/linux/Image --initrd=guests/initrd/initrd.cpio.gz\n"
            "codesign --entitlements tools/build/macos/rax.entitlements rax\nscripts/config\n```"
        )
        pages = {
            "docs/guide.md": f"{command}\n`rax.entitlements`",
            "docs/current.md": current,
            "guests/README.md": "[microkernel](microkernel/)",
            "docs/report-2026-10-15.md": command,
            "docs/architecture/user-mode/windows-crt-exit.md": command,
            documents.MIGRATION_RECORD: command,
        }
        files = (
            "guests/initrd/initrd.cpio.gz",
            "guests/linux/Image",
            "guests/microkernel/build.sh",
            "tools/build/macos/rax.entitlements",
        )
        self.assertEqual(
            self.errors(pages, *files),
            [
                "docs/guide.md: obsolete path initrd.cpio.gz",
                "docs/guide.md: obsolete path linux-aarch64/Image",
                "docs/guide.md: obsolete path rax.entitlements",
            ],
        )


if __name__ == "__main__":
    unittest.main()
