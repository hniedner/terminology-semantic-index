"""Check a change's commit headers and its squash title, using git, PyYAML and pre-commit.

``check_commits.py HEAD [BASE]`` checks each commit of ``BASE..HEAD`` in the repository of the working directory,
merge commits aside. When BASE is empty or not a commit of the clone (a new branch or tag, the release workflow's call
on a tag, a manual run), it checks ``HEAD~1..HEAD``, the commits the head's first parent lacks. A range git cannot
list (an unknown HEAD, a root commit with no ``HEAD~1``) fails the check.

A header, the message's first line, is refused when it starts ``fixup!``, ``squash!``, ``amend!`` or ``Merge ``,
which the commit-msg hook ``commit-header`` lets through for work in progress, or ``#``, a comment line the hook skips
in a message with more lines (alone on a first line the hook refuses it too). Any other header must pass that
hook: it is read by its id from this checkout's ``.pre-commit-config.yaml`` and run with the command pre-commit runs
for a pygrep hook, on every header at once (``pre-commit run`` would stash the checkout's unstaged files while it
ran). The hook sees only the first line, so a blank
first line is refused, and its skipping of comment lines stays a local convenience (an editor's comment lines never
reach a stored message). A header is printed after the commit's SHA with its control characters (a carriage return
included) replaced by ``?``, so a CI runner cannot read it as a workflow command.

On GitHub's ``pull_request`` event, ``PR_TITLE`` is also required to be a single line and pass the same check. It
becomes the squash commit's subject.

Findings go to stderr, one line each, with exit status 1.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import TypedDict

import yaml

ROOT = Path(__file__).resolve().parent.parent
WORK_IN_PROGRESS = re.compile(rb'^(fixup!|squash!|amend!|Merge |#)')
CONTROL = re.compile(r'[\x00-\x1f\x7f]')


class CommitHook(TypedDict):
    id: str
    language: str
    entry: str
    args: list[str]
    stages: list[str]


def git(*args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(['git', *args], capture_output=True, check=False)


def hook() -> CommitHook:
    """The commit-msg hook ``commit-header``, as the checkout's pre-commit configuration declares it."""
    config = yaml.safe_load((ROOT / '.pre-commit-config.yaml').read_text(encoding='utf-8'))
    found: list[CommitHook] = [h for repo in config['repos'] for h in repo['hooks'] if h['id'] == 'commit-header']
    if len(found) != 1 or found[0]['language'] != 'pygrep':
        sys.exit('.pre-commit-config.yaml must declare the pygrep hook commit-header once')
    return found[0]


def refused_by_the_hook(headers: dict[str, bytes]) -> set[str]:
    """The labels whose header the hook refuses: pygrep with ``--negate`` prints each file that does not match."""
    with tempfile.TemporaryDirectory() as scratch:
        for label, header in headers.items():
            (Path(scratch) / label).write_bytes(header + b'\n')
        h = hook()
        command = [sys.executable, '-m', 'pre_commit.languages.pygrep', *h['args'], h['entry'], *headers]
        run = subprocess.run(command, cwd=scratch, capture_output=True, check=False)
    refused = set(run.stdout.decode().split())
    if run.returncode != (1 if refused else 0):  # it did not run: a crash prints no file and exits 1 too
        sys.exit(f'the commit-header hook did not run (exit status {run.returncode}):\n{run.stderr.decode()}')
    return refused


def findings(headers: dict[str, bytes]) -> list[str]:
    """One line per refused header, in the order of ``headers``."""
    wip = {label for label, header in headers.items() if WORK_IN_PROGRESS.match(header)}
    refused = refused_by_the_hook({label: header for label, header in headers.items() if label not in wip})
    shown = {label: CONTROL.sub('?', header.decode(errors='replace')) for label, header in headers.items()}
    return [
        f'{label}: not for main (squash or reword it): {shown[label]}'
        if label in wip
        else f'{label}: not a conventional header of at most 100 characters: {shown[label]}'
        for label in headers
        if label in wip | refused
    ]


def title_findings() -> list[str]:
    """A pull request title is checked as the squash subject in addition to the contributor commits."""
    if os.environ.get('GITHUB_EVENT_NAME') != 'pull_request':
        return []
    title = os.environ.get('PR_TITLE')
    if not title:
        return ['PR_TITLE: missing pull request title']
    if title.splitlines() != [title]:  # the commit-msg hook can accept a valid header followed by a body
        return ['PR_TITLE: the pull request title must be a single line']
    return findings({'PR_TITLE': title.encode()})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Check the header of every commit of BASE..HEAD, merges aside.')
    parser.add_argument('head')
    parser.add_argument('base', nargs='?', default='')
    args = parser.parse_args(argv)
    base = args.base
    if not base or git('cat-file', '-e', f'{base}^{{commit}}').returncode != 0:
        print('This event names no base commit in this clone (a new branch or tag, a release, a manual run):')
        print(f'checking {args.head}~1..{args.head}.')
        base = f'{args.head}~1'
    listed = git('rev-list', '--no-merges', f'{base}..{args.head}')
    if listed.returncode != 0:  # an unknown head, or a root commit with no HEAD~1: nothing would be checked
        sys.exit(f'git rev-list {base}..{args.head} failed:\n{listed.stderr.decode()}')
    shas = listed.stdout.decode().split()
    found = findings({sha: git('log', '-1', '--format=%B', sha).stdout.split(b'\n', 1)[0] for sha in shas})
    found.extend(title_findings())
    for line in found:
        print(line, file=sys.stderr)
    print(f'{len(shas)} commit(s) checked, {base}..{args.head}')
    return 1 if found else 0


if __name__ == '__main__':
    sys.exit(main())
