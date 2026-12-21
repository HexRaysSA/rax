from pathlib import Path
import tempfile
import unittest

from check import embedded_assets, package_paths, validate_payload


class PackageListing(unittest.TestCase):
    def test_internal_crates_share_notices_but_still_exclude_fixtures(self):
        paths = ['Cargo.toml', 'src/lib.rs']
        validate_payload('rax-core', paths, internal=True)
        with self.assertRaisesRegex(ValueError, 'missing legal files'):
            validate_payload('rax', paths)
        with self.assertRaisesRegex(ValueError, 'unexpected package files'):
            validate_payload('rax-core', paths + ['fixtures/image.bin'], internal=True)

    def test_windows_listing_is_validated_as_archive_paths(self):
        cases = (
            ('rax', 'Cargo.toml\r\nLICENSE\r\nTHIRD_PARTY_NOTICES.md\r\n'
                    'src\\lib.rs\r\nsrc\\isa\\x86_64\\mod.rs\r\n',
             ['Cargo.toml', 'LICENSE', 'THIRD_PARTY_NOTICES.md',
              'src/lib.rs', 'src/isa/x86_64/mod.rs']),
            ('rax-capi', 'LICENSE\nTHIRD_PARTY_NOTICES.md\nbuild.rs\n'
                         'include\\rax.h\ntests\\consumer\\CMakeLists.txt\n',
             ['LICENSE', 'THIRD_PARTY_NOTICES.md', 'build.rs',
              'include/rax.h', 'tests/consumer/CMakeLists.txt']),
        )
        for package, listing, expected in cases:
            with self.subTest(package=package):
                # Cargo's native separators are not archive-member paths.
                with self.assertRaisesRegex(ValueError, 'unexpected package files'):
                    validate_payload(package, listing.splitlines())
                paths = package_paths(listing, '\\')
                self.assertEqual(paths, expected)
                validate_payload(package, paths)

    def test_normalization_keeps_boundary_rejections(self):
        listing = 'LICENSE\nTHIRD_PARTY_NOTICES.md\nsrc\\..\\secret.rs\ndocs\\notes.md\n'
        with self.assertRaisesRegex(ValueError, r"'docs/notes.md', 'src/../secret.rs'"):
            validate_payload('rax', package_paths(listing, '\\'))

    def test_posix_listing_is_unchanged(self):
        listing = 'LICENSE\nTHIRD_PARTY_NOTICES.md\nsrc/lib.rs\n'
        self.assertEqual(package_paths(listing, '/'), listing.splitlines())

    def test_embedded_files_must_be_packaged_and_other_data_must_not(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'package'
            source = root / 'src/debug'
            source.mkdir(parents=True)
            (source / 'mod.rs').write_text(
                'const XML: &str = include_str!("target.xml");\n'
                'const TABLE: &str = include_str!(concat!(\n'
                '    env!("CARGO_MANIFEST_DIR"),\n    "/src/table.json"\n));\n'
                'const FIXTURE: &[u8] = include_bytes!("../../../tests/image.bin");\n'
            )
            embedded = embedded_assets(root)
        self.assertEqual(embedded, {'src/debug/target.xml', 'src/table.json'})

        paths = ['Cargo.toml', 'src/debug/mod.rs', *embedded]
        validate_payload('rax-core', paths, internal=True, embedded=embedded)
        with self.assertRaisesRegex(ValueError, 'embedded files are not packaged'):
            validate_payload('rax-core', paths[:2], internal=True, embedded=embedded)
        with self.assertRaisesRegex(ValueError, 'unexpected package files'):
            validate_payload('rax-core', [*paths, 'src/notes.json'],
                             internal=True, embedded=embedded)


if __name__ == '__main__':
    unittest.main()
