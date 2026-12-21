#!/usr/bin/env python3
"""The files of a release: CHANGELOG.md and the version in Cargo.toml.

Run from anywhere inside the repository:

    python3 tools/release.py check                     # CHANGELOG.md has the expected form
    python3 tools/release.py prepare 0.2.0 2026-12-24  # the release's changes to the files
    python3 tools/release.py notes 0.2.0               # the release notes, on standard output

CHANGELOG.md holds one line for each change, with its pull request, under `## Unreleased` and
under one `## <version> - <date>` for each release, newest first. Each of them has the sections
below, in this order; Unreleased keeps all of them, a release only those that have a line.

`prepare` moves the lines of Unreleased under the new version, leaves an empty Unreleased above
it, and sets `version` of `[workspace.package]` in Cargo.toml. It refuses a version that is not
`X.Y.Z`, that is not newer than every release in the file and than Cargo.toml's (which is the
last release's, or the one the repository started with), and an Unreleased without a line. `notes` prints the sections of a release, for its notes on GitHub.
A release runs all three.

Each command prints what is wrong on standard error and exits with 1.
"""
import os
import re
import subprocess
import sys

SECTIONS = ('Breaking changes', 'Features', 'Performance', 'Bug fixes', 'Other')
TITLE = '# Changelog'
UNRELEASED = 'Unreleased'
VERSION = re.compile(r'^(\d+)\.(\d+)\.(\d+)$')
RELEASE = re.compile(r'^(?P<version>\d+\.\d+\.\d+) - (?P<date>\d{4}-\d{2}-\d{2})$')
# One line: `- <text> (#N)` or `- <text> (#N, #M)`.
LINE = re.compile(r'^- \S.* \(#\d+(, #\d+)*\)$')


class Problem(Exception):
    pass


def parse(text):
    """The changelog as (head, [(name, [(section, [line])])]): the text before the first
    `## `, and each `## ` part with its sections. Raises Problem for a part, section or line
    of another form."""
    lines = text.splitlines()
    if not lines or lines[0] != TITLE:
        raise Problem(f'the first line is not "{TITLE}"')
    head, parts = [], []
    section = None
    for number, line in enumerate(lines, 1):
        where = f'line {number}'
        if line.startswith('## '):
            parts.append((line[3:].strip(), []))
            section = None
        elif not parts:
            head.append(line)
        elif line.startswith('### '):
            name = line[4:].strip()
            if name not in SECTIONS:
                raise Problem(f'{where}: "{name}" is no section; they are {", ".join(SECTIONS)}')
            parts[-1][1].append((name, []))
            section = parts[-1][1][-1]
        elif line.startswith('#'):
            raise Problem(f'{where}: a heading of another level: {line}')
        elif line.strip() == '':
            continue
        elif section is None:
            raise Problem(f'{where}: text outside a section: {line}')
        elif not LINE.match(line):
            raise Problem(f'{where}: not one line "- <change> (#<pull request>)": {line}')
        else:
            section[1].append(line)
    return '\n'.join(head).strip('\n'), parts


def version_key(version):
    match = VERSION.match(version)
    if not match:
        raise Problem(f'"{version}" is not a version X.Y.Z')
    return tuple(int(n) for n in match.groups())


def check(text):
    """The parsed changelog, after the checks of its form: Unreleased first with every section,
    then the releases, newest first, each with the sections that have a line, in order."""
    head, parts = parse(text)
    if not parts or parts[0][0] != UNRELEASED:
        raise Problem(f'the first part is not "## {UNRELEASED}"')
    if [name for name, _ in parts].count(UNRELEASED) != 1:
        raise Problem(f'a second "## {UNRELEASED}"')
    newer = None
    for name, sections in parts:
        names = [section for section, _ in sections]
        if names != [s for s in SECTIONS if s in names] or len(set(names)) != len(names):
            raise Problem(f'{name}: the sections are not in the order {", ".join(SECTIONS)}')
        if name == UNRELEASED:
            if names != list(SECTIONS):
                raise Problem(f'{UNRELEASED} does not have all the sections: {", ".join(SECTIONS)}')
            continue
        match = RELEASE.match(name)
        if not match:
            raise Problem(f'"## {name}" is not "## X.Y.Z - YYYY-MM-DD"')
        key = version_key(match['version'])
        if newer is not None and key >= newer:
            raise Problem(f'{match["version"]} is not older than the release above it')
        newer = key
        for section, lines in sections:
            if not lines:
                raise Problem(f'{name}: the section "{section}" has no line')
    return head, parts


def render_sections(sections):
    out = []
    for section, lines in sections:
        out += [f'### {section}', '']
        if lines:
            out += lines + ['']
    return out


def render(head, parts):
    out = [head, '']
    for name, sections in parts:
        out += [f'## {name}', ''] + render_sections(sections)
    return '\n'.join(out).rstrip('\n') + '\n'


def prepare(changelog, cargo, version, date):
    """The new texts of CHANGELOG.md and Cargo.toml for the release of `version` on `date`."""
    head, parts = check(changelog)
    key = version_key(version)
    if not re.match(r'^\d{4}-\d{2}-\d{2}$', date):
        raise Problem(f'"{date}" is not a date YYYY-MM-DD')
    released = [RELEASE.match(name)['version'] for name, _ in parts[1:]]
    for old in released:
        if version_key(old) >= key:
            raise Problem(f'{version} is not newer than the release {old} in CHANGELOG.md')
    current = workspace_version(cargo)
    if version_key(current) >= key:
        raise Problem(f'{version} is not newer than the version {current} in Cargo.toml')
    kept = [(section, lines) for section, lines in parts[0][1] if lines]
    if not kept:
        raise Problem(f'{UNRELEASED} in CHANGELOG.md has no line: a release needs at least one')
    fresh = (UNRELEASED, [(section, []) for section in SECTIONS])
    changelog = render(head, [fresh, (f'{version} - {date}', kept)] + parts[1:])
    return changelog, set_workspace_version(cargo, version)


def notes(changelog, version):
    """The release notes of `version`: its sections and lines."""
    _, parts = check(changelog)
    for name, sections in parts[1:]:
        if RELEASE.match(name)['version'] == version:
            return '\n'.join(render_sections(sections)).strip('\n') + '\n'
    raise Problem(f'CHANGELOG.md has no section "## {version} - <date>"')


WORKSPACE_VERSION = re.compile(r'(?ms)^(\[workspace\.package\]\n(?:(?!\[).*\n)*?version = ")'
                               r'([^"]*)(")')


def workspace_version(cargo):
    match = WORKSPACE_VERSION.search(cargo)
    if not match:
        raise Problem('Cargo.toml has no version in [workspace.package]')
    return match.group(2)


def set_workspace_version(cargo, version):
    workspace_version(cargo)
    return WORKSPACE_VERSION.sub(lambda m: m.group(1) + version + m.group(3), cargo, count=1)


def root():
    out = subprocess.run(['git', 'rev-parse', '--show-toplevel'], capture_output=True, text=True,
                         cwd=os.path.dirname(os.path.abspath(__file__)), check=True)
    return out.stdout.strip()


def main(args):
    top = root()
    path = os.path.join(top, 'CHANGELOG.md')
    cargo_path = os.path.join(top, 'Cargo.toml')
    with open(path, encoding='utf-8') as f:
        changelog = f.read()
    if args[:1] == ['check'] and len(args) == 1:
        check(changelog)
    elif args[:1] == ['prepare'] and len(args) == 3:
        with open(cargo_path, encoding='utf-8') as f:
            cargo = f.read()
        changelog, cargo = prepare(changelog, cargo, args[1], args[2])
        with open(path, 'w', encoding='utf-8') as f:
            f.write(changelog)
        with open(cargo_path, 'w', encoding='utf-8') as f:
            f.write(cargo)
    elif args[:1] == ['notes'] and len(args) == 2:
        sys.stdout.write(notes(changelog, args[1]))
    else:
        raise Problem('usage: release.py check | prepare <X.Y.Z> <YYYY-MM-DD> | notes <X.Y.Z>')


if __name__ == '__main__':
    try:
        main(sys.argv[1:])
    except Problem as problem:
        print(f'release.py: {problem}', file=sys.stderr)
        sys.exit(1)
