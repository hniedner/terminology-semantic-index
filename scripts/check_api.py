"""Check that a break of the public Python API is declared by a commit of the change, using git and Griffe.

The release version comes from the commit types (git-cliff): only a header with ``!`` before its colon or a
``BREAKING CHANGE:`` footer (or ``BREAKING-CHANGE:``, or ``#`` for the colon) bumps the minor before 1.0 and the major
from 1.0. A break in commits typed ``fix:`` would release as a patch.

``check_api.py HEAD [BASE]`` compares ``src/terminology_semantic_index`` where HEAD forked from BASE
(their merge base) with HEAD, both read from git (not the working tree), with ``griffe.find_breaking_changes``: a
removed public name, a removed or renamed parameter, a parameter that changes kind or loses its default, a new required
parameter, a removed attribute. A leading underscore denotes a private name unless the module explicitly exports it.
Additions are not breaks; a public name that refers to an object in a private module is compared by that object.
Only the modules and names count that the table on the adoption page of the older commit lists.
Griffe does not compare annotations, so changes to parameter, attribute, and return types can pass unseen. When BASE
is empty or not a commit of the clone, the check compares ``HEAD~1``, as ``check_commits.py`` does. A break that no
commit of ``BASE..HEAD`` declares fails: each break goes to stderr on its own line, then the fix, with exit status 1.

On GitHub's ``pull_request`` event, a break also needs ``!`` before the colon in ``PR_TITLE``: the title becomes
the squash commit's subject and contributor footers do not reach its empty body.

``check_release.py`` asks ``breaks`` the same question against the last final tag, so a release whose bump is smaller
than a break needs is refused even when the commits were not checked.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import os
import re
import subprocess
import sys

import griffe

PACKAGE = 'terminology_semantic_index'
PAGE = 'docs/adopting.md'
NAME = re.compile(r'`(\w+)`')
ESCAPE = re.compile(r'\x1b\[[0-9;]*m')  # griffe colours its explanation
CONTROL = re.compile(r'[\x00-\x1f\x7f]')  # no other control character reaches a CI log
BANG = re.compile(r'^[a-z]+(\([^)]*\))?!: ')
FOOTER = re.compile(r'^BREAKING[ -]CHANGE(: | #)')
TOKEN = re.compile(r'^(BREAKING[ -]CHANGE|[A-Za-z0-9_-]+)(: | #)')  # a footer line: `Token: value` or `Token #value`


def git(*args: str, check: bool = False) -> subprocess.CompletedProcess[str]:
    """git's answer; with ``check`` a failure raises, with git's message in the traceback."""
    return subprocess.run(['git', *args], capture_output=True, text=True, check=check)


def breaks(old: str, new: str) -> list[str]:
    """One line per break of the public API from the commit ``old`` to the commit ``new``."""
    before, after = (griffe.load_git(PACKAGE, ref=ref, repo='.', search_paths=['src']) for ref in (old, new))
    found = [*griffe.find_breaking_changes(before, after)]
    for was, now in moved(before, after):
        found += compared(was, now)
    listed = listed_modules(old)
    public = public_paths(before, after, listed)
    # Only the removal of a module is filed under the module itself.
    modules = {f'{PACKAGE}.{name}' for name in listed or ()}
    counting = (b for b in found if b.obj.path in modules or is_public(b.obj.path, public))
    lines = (CONTROL.sub('?', ESCAPE.sub('', b.explain())) for b in counting)
    return list(dict.fromkeys(lines))


def listed_modules(ref: str) -> dict[str, list[str]] | None:
    """The modules that the adoption page of ``ref`` lists, each with the names of a row that says "Only", else none.
    None without such a page: then every name counts. The older commit decides, so a break cannot take itself off the
    list."""
    page = git('show', f'{ref}:{PAGE}').stdout
    table = page.partition('**Modules that you can import,**')[2].partition('Everything else is internal')[0]
    rows = re.findall(r'^\| (`.*?) \| (.*?) \|$', table, re.MULTILINE)
    listed = {
        module: NAME.findall(what) if what.startswith('Only ') else []
        for modules, what in rows
        for module in NAME.findall(modules)
    }
    return listed or None


def public_paths(before: _Loaded, after: _Loaded, listed: dict[str, list[str]] | None) -> set[str]:
    """The paths below which a change can break a user. What a listed name stands for counts under its own path too,
    in both commits, because Griffe files a break under either, and so does each member that a class inherits from an
    internal one."""
    if listed is None:
        return {PACKAGE}
    paths = {f'{PACKAGE}.__version__'}
    for name, only in listed.items():
        paths |= {f'{PACKAGE}.{name}.{member}' for member in only} or {f'{PACKAGE}.{name}'}
        for path in offered(before, name, only):
            paths |= standing_for(before, path) | standing_for(after, path)
    return paths


def offered(package: _Loaded, name: str, only: list[str]) -> list[str]:
    """The paths of the public names of a module, or of those that the page names alone."""
    members = package.modules[name].members.values() if name in package.modules else ()
    return [one.path for one in members if one.is_public and one.name in (only or [one.name])]


def standing_for(package: _Loaded, path: str) -> set[str]:
    """The path of the object that ``path`` names in ``package``, and those of the members that a class inherits. What
    the class defines itself is no longer that of its base."""
    target = previous(package, path)
    if target is None:
        return set()
    inherited = map(resolved, target.inherited_members.values()) if isinstance(target, griffe.Class) else ()
    return {target.path, *(member.path for member in inherited if member is not None)}


def is_public(path: str, public: set[str]) -> bool:
    return any(path == known or path.startswith(f'{known}.') for known in public)


type _Loaded = griffe.Object | griffe.Alias


def moved(before: _Loaded, after: _Loaded) -> Iterator[tuple[_Loaded, _Loaded]]:
    """Each public name that names an object of the package, with the object it named before, where the two differ.
    Griffe marks a name seen before it follows an alias. When an object moves to a private module and is re-exported
    from its old place, Griffe can miss a break made with the move. An alias outside the loaded package has no target
    here to compare."""
    for alias in package_aliases(after):
        now = resolved(alias)
        was = previous(before, alias.path)
        if now is not None and was is not None and was.path != now.path:
            yield was, now


def compared(was: _Loaded, now: _Loaded) -> list[griffe.Breakage]:
    """The breaks from ``was`` to ``now``. griffe compares the members of the objects it is given, so a function's own
    parameters are compared from its parent: the parents are compared and only what concerns the object is kept (griffe
    files a break under the old object or the new one). An object offered under another name than its own is compared
    directly, which covers a class's members only."""
    if was.name != now.name or was.parent is None or now.parent is None:
        return [*griffe.find_breaking_changes(was, now)]
    return [
        b
        for b in griffe.find_breaking_changes(was.parent, now.parent)
        if any(b.obj.path == path or b.obj.path.startswith(f'{path}.') for path in (was.path, now.path))
    ]


def package_aliases(module: _Loaded) -> Iterator[griffe.Alias]:
    """The public names of the module and of its public submodules, depth first, that name an object of the
    package."""
    for member in module.members.values():
        if isinstance(member, griffe.Alias) and member.is_public and member.target_path.startswith(f'{PACKAGE}.'):
            yield member
    for sub in module.modules.values():
        if not sub.name.startswith('_'):
            yield from package_aliases(sub)


def previous(before: _Loaded, path: str) -> _Loaded | None:
    """The object ``path`` named in ``before``; None for a name that is new, which breaks nobody."""
    try:
        was = before[path.removeprefix(f'{PACKAGE}.')]
    except KeyError:
        return None
    return resolved(was)


def resolved(obj: _Loaded) -> _Loaded | None:
    """The object at the end of an alias's chain, or the object itself; None when the chain leaves the loaded package
    (a name taken from another library), which griffe cannot follow."""
    try:
        return obj.final_target if isinstance(obj, griffe.Alias) else obj
    except griffe.AliasResolutionError:
        return None


def declares_break(message: str) -> bool:
    """The header has ``!`` before its colon, or a footer paragraph of the body has a breaking-change line. The body
    starts after a blank line; git-cliff 2.14.2 reads no footer without one."""
    header = message.split('\n', 1)[0]
    body = message.partition('\n\n')[2]
    return bool(BANG.match(header)) or any(is_breaking_footer(p) for p in re.split(r'\n\s*\n', body.strip('\n')))


def is_breaking_footer(paragraph: str) -> bool:
    """The paragraph opens with a footer line (``Token: value`` or ``Token #value``; a value may wrap onto lines of
    its own) and a line of it opens with ``BREAKING CHANGE``: git-cliff 2.14.2 bumps for these, not for that line after
    prose."""
    lines = paragraph.splitlines()
    return bool(lines) and bool(TOKEN.match(lines[0])) and any(FOOTER.match(line) for line in lines)


def declared(base: str, head: str) -> bool:
    """A commit of ``base..head`` declares a break."""
    log = git('log', '--format=%B%x00', f'{base}..{head}', check=True).stdout
    return any(declares_break(message.lstrip('\n')) for message in log.split('\0'))


def declaration_findings(base: str, head: str) -> list[str]:
    """How to fix each missing declaration of a known API break."""
    missing: list[str] = []
    if not declared(base, head):
        missing.append(
            f'{base}..{head} breaks the public API and no commit declares it: mark the commit that breaks it with `!` '
            'in its header (`fix!: ...`) or a `BREAKING CHANGE: ...` footer, so the release bumps the version.'
        )
    if os.environ.get('GITHUB_EVENT_NAME') == 'pull_request' and not BANG.match(os.environ.get('PR_TITLE', '')):
        missing.append(
            'For a squash commit with an empty body, the pull request title must declare the public API break '
            'with `!` before its colon (`fix!: ...`).'
        )
    return missing


def range_base(head: str, base: str) -> str:
    """BASE, or ``HEAD~1`` when BASE is empty or not a commit of the clone."""
    if base and git('cat-file', '-e', f'{base}^{{commit}}').returncode == 0:
        return base
    print('This event names no base commit in this clone (a new branch or tag, a manual run):')
    print(f'checking {head}~1..{head}.')
    return f'{head}~1'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Check that a break of the public API in BASE..HEAD is declared.')
    parser.add_argument('head')
    parser.add_argument('base', nargs='?', default='')
    args = parser.parse_args(argv)
    base = range_base(args.head, args.base)
    fork = git(
        'merge-base', base, args.head, check=True
    ).stdout.strip()  # the base's newer commits are not the change's
    found = breaks(fork, args.head)
    if not found:
        print(f'No break of the public API in {base}..{args.head}.')
        return 0
    missing = declaration_findings(base, args.head)
    if not missing:
        print(f'{len(found)} break(s) of the public API in {base}..{args.head}, declared by a commit.')
        return 0
    for line in [*found, *missing]:
        print(line, file=sys.stderr)
    return 1


if __name__ == '__main__':
    sys.exit(main())
