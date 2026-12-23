"""Name the tag candidate for a green main commit: standard library and git.

``release_tag.py SHA`` prints ``v<version>`` when the version at SHA differs from its first parent's version
and the tag does not exist yet. Otherwise stdout is empty. Stderr explains the result. The workflow checks the
candidate's version, changelog and publication state before reporting it. Only the owner can create the tag.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tomllib

INIT = 'src/terminology_semantic_index/__init__.py'
VERSION = re.compile(r"""^__version__ = (['"])([^'"\n]+)\1$""", re.MULTILINE)
RELEASE = re.compile(r'([0-9]+\.[0-9]+\.[0-9]+)(?:(?:a|b|rc)[0-9]+)?')
LEGACY_VERSION = '__version__ = version("terminology-semantic-index")'


def git(*args: str) -> str:
    return subprocess.run(['git', *args], check=True, capture_output=True, text=True).stdout


def version_in(text: str) -> str:
    versions = VERSION.findall(text)
    return versions[0][1] if len(versions) == 1 else ''


def version_at(commit: str, *, legacy: bool = False) -> str:
    text = git('show', f'{commit}:{INIT}')
    version = version_in(text)
    if not version and legacy and LEGACY_VERSION in text.splitlines():
        version = tomllib.loads(git('show', f'{commit}:pyproject.toml'))['project']['version']
    if not RELEASE.fullmatch(version):
        raise ValueError(f'cannot read a release version in {commit}:{INIT}')
    return version


def due(sha: str) -> tuple[str | None, str]:
    """The candidate and explanation for the owner, without changing any refs."""
    before, version = version_at(f'{sha}^1', legacy=True), version_at(sha)
    tag = f'v{version}'
    if version == before:
        return None, f'keeps {version}: not a release, no tag'
    if git('tag', '--list', tag).strip():
        return None, f'sets {version}, but {tag} exists already: no tag'
    return tag, f'sets {version} (from {before}): candidate {tag} for the owner'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Name a tag candidate for a green main commit, if any.')
    parser.add_argument('sha')
    args = parser.parse_args(argv)
    tag, reason = due(args.sha)
    print(f'{args.sha} {reason}', file=sys.stderr)
    if tag:
        print(tag)
    return 0


if __name__ == '__main__':
    sys.exit(main())
