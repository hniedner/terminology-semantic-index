"""Build the documentation site into a new directory: standard library and Zensical (the `docs` group).

``docs_site.py OUT [--ref REF]`` copies ``zensical.toml`` and the published pages (``PAGES``) into ``OUT`` and runs
``zensical build --strict`` there, so a link to a missing page or heading fails the build. The site is ``OUT/site``.
``OUT`` must not exist: the script never deletes or overwrites anything.

The pages are written for GitHub, and their link targets change on the way (``site_target``): a link to a published page
stays on the site, and a link to any other file of the repository points at GitHub at ``REF``, the tag the site is built
from (default ``main``), an image at its raw file there. Code (fenced blocks and code spans) and every other part of
a page stay as they are.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import posixpath
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
REPO = 'https://github.com/hniedner/terminology-semantic-index'
RAW = 'https://raw.githubusercontent.com/hniedner/terminology-semantic-index'

#: Each published page, by its path in the repository, and its name on the site. This is the list the script stages;
#: the nav in zensical.toml names the same pages, and test_docs_site.py checks that the two agree.
PAGES = {f'docs/{page}': page for page in ('index.md', 'command.md', 'operations.md', 'adopting.md', 'table.md')}

# One pass over a page, in this order: code, which stays as it is; an inline link or image `](target)`; a reference
# definition `[label]: target` that is not a footnote (`[^1]: text`). A target is taken without its anchor and holds no
# whitespace, so an inline link with a title (`](x.md "t")`) is not rewritten. Code is a fenced block, which ends at a
# line holding a fence at least as long as its own (a backtick fence's opening line holds no other backtick), or a code
# span: a run of backticks that no backslash escapes, closed by a run of the same length within the paragraph. A link
# wrongly left alone fails the strict build only when it is relative (a GitHub URL passes), and a wrongly rewritten one
# never does, so what counts as code follows Zensical's renderer (pymdownx.superfences), not CommonMark: a fence that
# is never closed is not code, and its links are live on the site. The two still differ on unusual fences. Seen with
# Zensical 0.1.6, among others: a link in a `~~~` fence inside a block quote is rewritten although the site shows it as
# text; a link is left alone although the site shows it as live when the closing line is longer than the opening line,
# or, for a `~~~` fence, shorter. The tests pin this script, not the renderer.
FENCE = r'^[ \t]*(?:(?P<fence>`{3,})[^`\n]*|(?P<tilde>~{3,})[^\n]*)\n.*?^[ \t]*(?:(?P=fence)`*|(?P=tilde)~*)[ \t]*$'
SPAN = r'(?<![`\\])(?P<ticks>`+)(?!`)(?:(?!\n[ \t]*\n).)+?(?<!`)(?P=ticks)(?!`)'
PATTERN = re.compile(
    rf'(?P<code>{FENCE}|{SPAN})'
    r'|(?P<open>\]\()(?P<target>[^)\s#]*)(?P<anchor>#[^)\s]*)?(?P<close>\))'
    r'|^(?P<label>\[[^\]^][^\]]*\]:[ \t]+)(?P<dtarget>[^\s#]*)(?P<danchor>#\S*)?',
    re.MULTILINE | re.DOTALL,
)
SCHEME = re.compile(r'^[a-z][a-z0-9+.-]*:', re.IGNORECASE)
GITHUB = re.compile(rf'^{re.escape(REPO)}/(?P<kind>blob|tree)/main(?:/(?P<path>.*))?$')
IMAGE = ('.png', '.jpg', '.jpeg', '.gif', '.svg', '.webp')


def site_target(target: str, source: str, ref: str) -> str:
    """Return the target a link in the page at repository path ``source`` gets on the site.

    A target is a file of the repository when it is relative, or a GitHub URL at ``main``. Such a file becomes
    its page on the site when it is published (every page sits at
    the site's top level, so a page is its bare name), its raw file at ``ref`` when it is an image, and its GitHub page
    at ``ref`` otherwise: ``tree`` for a directory (a relative target ending in ``/``, or a GitHub ``tree`` URL). Any
    other target (empty, an anchor in the same page, an external URL, a path from the server's root) stays as it is.
    """
    if github := GITHUB.match(target):
        path = (github['path'] or '').rstrip('/')
    elif not target or SCHEME.match(target) or target.startswith('/'):
        return target
    else:
        path = posixpath.normpath(posixpath.join(posixpath.dirname(source), target))
    if path in PAGES:
        return PAGES[path]
    if path.lower().endswith(IMAGE):
        return f'{RAW}/{ref}/{path}'
    kind = 'tree' if target.endswith('/') or (github and github['kind'] == 'tree') else 'blob'
    return f'{REPO}/{kind}/{ref}/{path}'.removesuffix('/')


def rewrite(text: str, source: str, ref: str) -> str:
    """Return the page ``text`` from repository path ``source`` with every link target as the site needs it."""

    def replace(match: re.Match[str]) -> str:
        if match['code']:
            return match['code']
        if match['open']:
            return f'{match["open"]}{site_target(match["target"], source, ref)}{match["anchor"] or ""}{match["close"]}'
        return f'{match["label"]}{site_target(match["dtarget"], source, ref)}{match["danchor"] or ""}'

    return PATTERN.sub(replace, text)


def stage(out: Path, ref: str, root: Path = ROOT) -> None:
    """Write the config and the rewritten pages into ``out``, which must not exist."""
    out.mkdir(parents=True)
    shutil.copyfile(root / 'zensical.toml', out / 'zensical.toml')
    content = out / 'docs'
    content.mkdir()
    for source, page in PAGES.items():
        text = (root / source).read_text(encoding='utf-8')
        (content / page).write_text(rewrite(text, source, ref), encoding='utf-8')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Build the documentation site into a new directory.')
    parser.add_argument('out', type=Path, help='a directory that does not exist yet')
    parser.add_argument('--ref', default='main', help='the git ref links to files outside the site point at')
    args = parser.parse_args(argv)
    if args.out.exists():
        sys.stderr.write(f'{args.out} exists: name a new directory; this script deletes nothing.\n')
        return 1
    stage(args.out, args.ref)
    config = args.out / 'zensical.toml'
    return subprocess.run(['zensical', 'build', '--strict', '--config-file', str(config)], check=False).returncode


if __name__ == '__main__':
    sys.exit(main())
