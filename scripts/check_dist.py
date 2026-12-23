"""Check a release before it is built and after: standard library and git only.

``check_dist.py tag TAG`` passes when TAG is ``v`` followed by the version in the package's ``__init__.py``,
the file the build reads it from.

``check_dist.py dist DIR`` passes when DIR holds exactly one sdist and one wheel of that version (and nothing else but
the ``.gitignore`` that ``uv build`` writes there) and:

- no member name appears more than once in the sdist or in the wheel (reading a member by name returns its last
  copy, and which copy an installer keeps depends on its reader);
- each file's metadata states the name, version, ``Requires-Python``, ``License-Expression`` and set of
  ``Requires-Dist`` that the committed ``pyproject.toml`` declares, a requirement of an extra carrying
  ``extra == '<name>'`` as the build writes it (an extra's requirement with a marker of its own, which the build
  writes as ``(<marker>) and extra == '<name>'``, would be a finding);
- every sdist member lies under ``terminology_semantic_index-<version>/`` and is ``PKG-INFO`` or a file git tracks, so a
  build in a working checkout cannot ship an untracked file;
- no sdist member has ``local``, ``.claude`` or ``CLAUDE.local.md`` as any part of its path, at any depth, even if
  tracked; the sdist ``include`` list in ``pyproject.toml`` keeps local tooling out of the build;
- every sdist member but ``PKG-INFO`` is, byte for byte, the file the commit (``HEAD``) holds;
- the sdist includes ``PKG-INFO``, ``LICENSE``, ``pyproject.toml``, ``README.md`` and every tracked package source;
- every wheel member lies under ``terminology_semantic_index/`` or ``terminology_semantic_index-<version>.dist-info/``;
- the wheel's package directory holds exactly the files git tracks under ``src/terminology_semantic_index/``, each as
  the commit holds it;
- the wheel's dist-info holds nothing but ``METADATA``, ``WHEEL``, ``RECORD``, ``licenses/LICENSE`` as the commit holds
  ``LICENSE``, and ``entry_points.txt`` with exactly the commands of the committed ``pyproject.toml``.

The build writes ``PKG-INFO``, ``METADATA``, ``WHEEL`` and ``RECORD`` itself, so git has nothing to compare them
with: of their content only the fields above are checked. The build writes a requirement in its own spelling, so
two are compared with the package name normalised and, in the rest, white space dropped, ``"`` read as ``'`` and
case ignored.

Findings go to stderr, one line each, with exit status 1. Run it from anywhere inside the checkout.
"""

from __future__ import annotations

import argparse
from collections import Counter
import email
from pathlib import Path
from pathlib import PurePosixPath
import re
import subprocess
import sys
import tarfile
import tomllib
import zipfile

from release_tag import INIT
from release_tag import RELEASE
from release_tag import version_in

ROOT = Path(__file__).resolve().parent.parent
NAME = 'terminology_semantic_index'
PRIVATE = ('local', '.claude', 'CLAUDE.local.md')
GENERATED = ('METADATA', 'WHEEL', 'RECORD')  # the dist-info files the build writes itself
ENTRY_POINTS = 'entry_points.txt'
TWICE = 'appears more than once'


def source_version() -> str:
    version = version_in((ROOT / INIT).read_text(encoding='utf-8'))
    if not RELEASE.fullmatch(version):
        raise ValueError(f'cannot read a release version in {INIT}')
    return version


def tracked_files() -> set[str]:
    listed = subprocess.run(['git', '-C', str(ROOT), 'ls-files', '-z'], capture_output=True, text=True, check=True)
    return set(listed.stdout.split('\0')) - {''}


def committed(path: str) -> bytes | None:
    """The file as HEAD holds it; None when HEAD holds no such file."""
    shown = subprocess.run(['git', '-C', str(ROOT), 'show', f'HEAD:{path}'], capture_output=True, check=False)
    return shown.stdout if shown.returncode == 0 else None


def repeated(names: list[str]) -> list[str]:
    return sorted(name for name, count in Counter(names).items() if count > 1)


def canonical(name: str) -> str:
    return re.sub(r'[-_.]+', '-', name).lower()


def normal(requirement: str) -> str:
    """A requirement as compared: its name normalised, then the rest without white space, with ``'`` for ``"``."""
    text = requirement.strip()
    name = re.split(r'[^A-Za-z0-9._-]', text, maxsplit=1)[0]
    return canonical(name) + re.sub(r'\s+', '', text.removeprefix(name)).replace('"', "'").lower()


def entry_points() -> str:
    """What the build writes for the commands of the committed pyproject.toml, which an installer makes executable."""
    scripts = tomllib.loads((committed('pyproject.toml') or b'').decode())['project']['scripts']
    return '[console_scripts]\n' + ''.join(f'{name} = {function}\n' for name, function in sorted(scripts.items()))


def declared(version: str) -> tuple[dict[str, str], dict[str, str]]:
    """The committed pyproject.toml's requirements by normal form and the expected metadata fields."""
    project = tomllib.loads((committed('pyproject.toml') or b'').decode())['project']  # no such file: a KeyError
    extras = [
        f"{r}; extra == '{canonical(e)}'"
        for e, listed in project.get('optional-dependencies', {}).items()
        for r in listed
    ]
    requirements = [*project['dependencies'], *extras]
    fields = {
        'Name': project['name'],
        'Version': version,
        'Requires-Python': project['requires-python'],
        'License-Expression': project['license'],
    }
    return {normal(r): r for r in requirements}, fields


def check_tag(tag: str, version: str) -> list[str]:
    return [] if tag == f'v{version}' else [f'the tag {tag} is not v{version}, the version in the source']


def check_metadata(what: str, text: str, version: str) -> list[str]:
    metadata = email.message_from_string(text)
    requirements, wanted = declared(version)
    findings = [
        f'{what}: its metadata states {name} {metadata[name]}, not {value}'
        for name, value in wanted.items()
        if re.sub(r'\s+', '', metadata[name] or '') != re.sub(r'\s+', '', value)
    ]
    stated = {normal(r): r for r in metadata.get_all('Requires-Dist') or []}
    return [
        *findings,
        *(
            f'{what}: its metadata requires {stated[r]}, which pyproject.toml does not declare'
            for r in sorted(stated.keys() - requirements.keys())
        ),
        *(
            f'{what}: its metadata lacks {requirements[r]}, which pyproject.toml declares'
            for r in sorted(requirements.keys() - stated.keys())
        ),
    ]


def check_sdist(path: Path, version: str, tracked: set[str]) -> list[str]:
    prefix = f'{NAME}-{version}/'
    with tarfile.open(path) as archive:
        names = archive.getnames()
        findings = [f'sdist: {name.removeprefix(prefix)} {TWICE}' for name in repeated(names)]
        for name in dict.fromkeys(names):
            inner = name.removeprefix(prefix)
            member = archive.getmember(name)  # the last copy, as a reader by name gets it
            # None: not a regular file, never read (extractfile would follow a link, or fail on one that leads nowhere)
            content = file.read() if member.isfile() and (file := archive.extractfile(member)) else None
            if inner == name:
                findings.append(f'sdist: {name} is outside {prefix}')
            else:
                findings += _sdist_member(inner, content, version, tracked)
        required = {'PKG-INFO', 'LICENSE', 'pyproject.toml', 'README.md'}
        required.update(name for name in tracked if name.startswith(f'src/{NAME}/'))
        members = set(names)
        findings += [f'sdist: no {name}' for name in sorted(required) if prefix + name not in members]
    return findings


def _sdist_member(inner: str, content: bytes | None, version: str, tracked: set[str]) -> list[str]:
    """The findings on one sdist member under the prefix, ``inner`` being its path below it."""
    if set(PurePosixPath(inner).parts) & set(PRIVATE):
        return [f'sdist: {inner} is private and must stay out']
    if inner == 'PKG-INFO':
        return check_metadata('sdist', (content or b'').decode(), version)
    if inner not in tracked:
        return [f'sdist: {inner} is not tracked by git']
    if content != committed(inner):
        return [f'sdist: {inner} is not the file as committed']
    return []


def check_wheel(path: Path, version: str, tracked: set[str]) -> list[str]:
    info = f'{NAME}-{version}.dist-info/'
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        findings = [f'wheel: {name} {TWICE}' for name in repeated(names)]
        for name in dict.fromkeys(names):
            findings += _wheel_member(archive, name, info)
        package = {p.removeprefix('src/') for p in tracked if p.startswith(f'src/{NAME}/')}
        package |= {info + 'licenses/LICENSE', info + ENTRY_POINTS}
        findings += [f'wheel: {name} is missing' for name in sorted(package - set(names))]
        if info + 'METADATA' in names:
            findings += check_metadata('wheel', archive.read(info + 'METADATA').decode(), version)
        else:
            findings.append('wheel: no METADATA')
    return findings


def _wheel_member(archive: zipfile.ZipFile, name: str, info: str) -> list[str]:
    """The finding on one wheel member: where it lies, and, for a file git holds, whether it is the committed one."""
    if name.startswith(f'{NAME}/'):
        source = f'src/{name}'
    elif name == f'{info}licenses/LICENSE':
        source = 'LICENSE'
    elif name == info + ENTRY_POINTS:
        right = archive.read(name).decode() == entry_points()
        return [] if right else [f'wheel: {name} does not hold exactly the scripts of pyproject.toml']
    elif name.startswith(info):
        generated = name.removeprefix(info) in GENERATED
        return [] if generated else [f'wheel: {name} is not a file a wheel of this project holds']
    else:
        return [f'wheel: {name} is outside {NAME}/ and {info}']
    return [] if archive.read(name) == committed(source) else [f'wheel: {name} is not {source} as committed']


def check_dist(directory: Path, version: str, tracked: set[str]) -> list[str]:
    sdist, wheel = f'{NAME}-{version}.tar.gz', f'{NAME}-{version}-py3-none-any.whl'
    found = {path.name for path in directory.iterdir()} - {'.gitignore'}
    if found != {sdist, wheel}:
        return [f'{directory} holds {sorted(found)}, not exactly {sdist} and {wheel}']
    return check_sdist(directory / sdist, version, tracked) + check_wheel(directory / wheel, version, tracked)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Check a release tag, or the built sdist and wheel.')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('tag').add_argument('tag')
    commands.add_parser('dist').add_argument('directory', type=Path)
    args = parser.parse_args(argv)
    version = source_version()
    if args.command == 'tag':
        findings = check_tag(args.tag, version)
    else:
        findings = check_dist(args.directory, version, tracked_files())
    for finding in findings:
        print(finding, file=sys.stderr)
    if not findings:
        print(f'check_dist {args.command}: version {version}, nothing found')
    return 1 if findings else 0


if __name__ == '__main__':
    sys.exit(main())
