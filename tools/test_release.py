#!/usr/bin/env python3
"""Tests of tools/release.py and of the repository's CHANGELOG.md.

    python3 tools/test_release.py
"""
import importlib.util
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location('release', os.path.join(HERE, 'release.py'))
release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release)

HEAD = '# Changelog\n\nOne line for each change.'
EMPTY = ''.join(f'### {section}\n\n' for section in release.SECTIONS)

CARGO = '''[workspace]
resolver = "3"
members = ["crates/*"]

[workspace.package]
version = "0.1.0"
edition = "2024"

[workspace.dependencies]
ares-core = { path = "crates/core", version = "9.9.9" }
'''


def changelog(unreleased, *releases):
    text = f'{HEAD}\n\n## Unreleased\n\n{unreleased}'
    for release_text in releases:
        text += release_text
    return text.rstrip('\n') + '\n'


UNRELEASED = '''### Breaking changes

### Features

- Draft trees on Muse Glimmer (#458)
- Vulkan DFlash (#448, #460)

### Performance

### Bug fixes

- A greedy request gives the same tokens streamed (#457)

### Other

'''

OLD = '''## 0.1.0 - 2026-12-22

### Features

- The first release (#314)

'''


class Check(unittest.TestCase):
    def test_a_changelog_of_the_expected_form_passes(self):
        release.check(changelog(UNRELEASED, OLD))
        release.check(changelog(EMPTY))

    def problem(self, text):
        with self.assertRaises(release.Problem) as caught:
            release.check(text)
        return str(caught.exception)

    def test_a_line_names_its_pull_request_and_is_one_line(self):
        said = self.problem(changelog(EMPTY.replace('### Other\n', '### Other\n\n- No number\n')))
        self.assertIn('not one line', said)
        wrapped = UNRELEASED.replace('(#458)', 'and\n  more (#458)')
        self.assertIn('not one line', self.problem(changelog(wrapped)))

    def test_sections_are_the_five_in_their_order(self):
        swapped = UNRELEASED.replace('### Performance', '### X').replace('### Features',
                                                                          '### Performance')
        self.assertIn('no section', self.problem(changelog(swapped)))
        out_of_order = ('### Features\n\n### Breaking changes\n\n### Performance\n\n'
                        '### Bug fixes\n\n### Other\n')
        self.assertIn('order', self.problem(changelog(out_of_order)))
        missing = EMPTY.replace('### Other\n\n', '')
        self.assertIn('all the sections', self.problem(changelog(missing)))

    def test_a_release_has_no_empty_section_and_releases_are_newest_first(self):
        empty = OLD.replace('### Features', '### Features\n\n### Other\n')
        self.assertIn('no line', self.problem(changelog(EMPTY, empty)))
        newer = OLD.replace('0.1.0', '0.2.0')
        self.assertIn('not older', self.problem(changelog(EMPTY, OLD, newer)))
        self.assertIn('X.Y.Z - YYYY-MM-DD',
                      self.problem(changelog(EMPTY, OLD.replace(' - 2026-12-22', ''))))

    def test_unreleased_comes_first_and_once(self):
        self.assertIn('first part', self.problem(f'{HEAD}\n\n{OLD}'))
        self.assertIn('second', self.problem(changelog(EMPTY, '## Unreleased\n\n' + EMPTY)))
        self.assertIn('first line', self.problem('# Changes\n\n## Unreleased\n'))


class Prepare(unittest.TestCase):
    def test_the_lines_move_under_the_version_and_unreleased_starts_empty(self):
        text, cargo = release.prepare(changelog(UNRELEASED, OLD), CARGO, '0.2.0', '2026-12-24')
        release.check(text)
        self.assertEqual(text, changelog(EMPTY, '''## 0.2.0 - 2026-12-24

### Features

- Draft trees on Muse Glimmer (#458)
- Vulkan DFlash (#448, #460)

### Bug fixes

- A greedy request gives the same tokens streamed (#457)

''', OLD))
        # Only the workspace's version changes, not a dependency's.
        self.assertEqual(cargo, CARGO.replace('version = "0.1.0"', 'version = "0.2.0"'))
        self.assertIn('version = "9.9.9"', cargo)

    def problem(self, version, date='2026-12-24', text=None, cargo=CARGO):
        with self.assertRaises(release.Problem) as caught:
            release.prepare(text or changelog(UNRELEASED, OLD), cargo, version, date)
        return str(caught.exception)

    def test_a_release_needs_a_line_a_new_version_and_a_date(self):
        self.assertIn('no line', self.problem('0.2.0', text=changelog(EMPTY, OLD)))
        self.assertIn('not newer', self.problem('0.1.0'))
        self.assertIn('not newer', self.problem('0.0.9'))
        self.assertIn('not a version', self.problem('v0.2.0'))
        self.assertIn('not a version', self.problem('0.2'))
        self.assertIn('not a version', self.problem('0.2.0-rc.1'))
        self.assertIn('not a date', self.problem('0.2.0', date='24.12.2026'))
        newer_cargo = CARGO.replace('0.1.0', '0.3.0')
        self.assertIn('not newer than the version 0.3.0', self.problem('0.2.0', cargo=newer_cargo))
        self.assertIn('no version', self.problem('0.2.0', cargo='[workspace]\n'))

    def test_the_first_release_is_newer_than_the_version_cargo_has(self):
        # Cargo.toml says 0.1.0 and the file has no release yet: 0.1.0 is refused, as a later
        # release of the version Cargo.toml has is.
        self.assertIn('not newer than the version 0.1.0 in Cargo.toml',
                      self.problem('0.1.0', text=changelog(UNRELEASED)))
        text, cargo = release.prepare(changelog(UNRELEASED), CARGO, '0.1.1', '2026-12-22')
        self.assertIn('## 0.1.1 - 2026-12-22', text)
        self.assertEqual(cargo, CARGO.replace('version = "0.1.0"', 'version = "0.1.1"'))


class Notes(unittest.TestCase):
    def test_the_notes_are_the_sections_of_the_version(self):
        text = changelog(EMPTY, OLD)
        self.assertEqual(release.notes(text, '0.1.0'), '### Features\n\n- The first release (#314)\n')
        with self.assertRaises(release.Problem) as caught:
            release.notes(text, '0.2.0')
        self.assertIn('no section', str(caught.exception))


class Repository(unittest.TestCase):
    def test_the_changelog_of_the_repository_passes(self):
        run = subprocess.run([sys.executable, os.path.join(HERE, 'release.py'), 'check'],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == '__main__':
    unittest.main()
