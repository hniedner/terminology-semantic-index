"""Name the tag that a merge on main is due: standard library and git.

``release_tag.py SHA MERGED_BY OWNER`` prints ``v<version>`` when SHA is the merge of a release pull request that the
owner merged and the tag does not exist yet, and prints nothing otherwise. Either way one line on stderr says why, for
the tagging job's log. A release pull request sets a new ``__version__``: the version at SHA differs from the one at
its first parent, main before the merge. MERGED_BY is the login that merged the pull request whose merge commit is SHA,
or empty when SHA is the merge of no pull request. Whether the version is git-cliff's and has a dated CHANGELOG section
is not checked here: the ``release-version`` job checked it on the pull request, and ``check-tag`` in release.yml
checks it again on the tag. Run it from the top of a checkout that holds the tags.
"""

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


def due(sha: str, merged_by: str, owner: str) -> tuple[str | None, str]:
    """The tag to create, if one is due, and why."""
    before, version = version_at(f'{sha}^1', legacy=True), version_at(sha)
    tag = f'v{version}'
    if version == before:
        return None, f'keeps {version}: not a release, no tag'
    if git('tag', '--list', tag).strip():
        return None, f'sets {version}, but {tag} exists already: no tag'
    if not merged_by:
        return (
            None,
            f'sets {version}, but it is not the merge of a pull request: no tag; the owner pushes {tag} by hand',
        )
    if merged_by != owner:
        return (
            None,
            f'sets {version}, but {merged_by} merged it, not the owner {owner}: no tag; the owner pushes {tag} by hand',
        )
    return tag, f'sets {version} (from {before}), merged by the owner: tagging {tag}'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Name the tag a merge on main is due, if any.')
    parser.add_argument('sha')
    parser.add_argument('merged_by')
    parser.add_argument('owner')
    args = parser.parse_args(argv)
    tag, reason = due(args.sha, args.merged_by, args.owner)
    print(f'{args.sha} {reason}', file=sys.stderr)
    if tag:
        print(tag)
    return 0


if __name__ == '__main__':
    sys.exit(main())
