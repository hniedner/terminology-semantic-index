"""The strict site build stages the site's configured pages and points other links at GitHub."""

from pathlib import Path
import subprocess
import tomllib

import pytest

import docs_site

ROOT = Path(__file__).resolve().parent.parent
REPO = 'https://github.com/hniedner/terminology-semantic-index'
RAW = 'https://raw.githubusercontent.com/hniedner/terminology-semantic-index'


def test_staging_uses_the_root_config_and_existing_home_page(tmp_path: Path) -> None:
    out = tmp_path / 'out'
    docs_site.stage(out, 'v1.0.0')
    config = (out / 'zensical.toml').read_bytes()
    assert config == (ROOT / 'zensical.toml').read_bytes()
    project = tomllib.loads(config.decode())['project']
    nav = [page for entry in project['nav'] for page in entry.values()]
    staged = out / project['docs_dir']
    assert sorted(p.name for p in staged.iterdir()) == sorted(nav)
    assert (staged / 'index.md').read_bytes() == (ROOT / 'docs' / 'index.md').read_bytes()


def test_links_use_the_site_for_published_pages_and_the_ref_for_other_files() -> None:
    text = (
        f'[home]({REPO}/blob/main/docs/index.md#start) [readme](../README.md)\n'
        f'[docs]({REPO}/tree/main/docs/) ![cover](images/cover.png)\n'
        '[changelog]: ../CHANGELOG.md\n'
    )
    assert docs_site.rewrite(text, 'docs/index.md', 'v1.0.0') == (
        f'[home](index.md#start) [readme]({REPO}/blob/v1.0.0/README.md)\n'
        f'[docs]({REPO}/tree/v1.0.0/docs) ![cover]({RAW}/v1.0.0/docs/images/cover.png)\n'
        f'[changelog]: {REPO}/blob/v1.0.0/CHANGELOG.md\n'
    )


def test_anchors_external_links_code_and_footnotes_stay_as_they_are() -> None:
    text = (
        '[here](#errors) [NCI](https://www.cancer.gov/) ![shot](https://example.org/a.jpg) '
        '`handlers[k](arg)` ``a ` handlers[k](arg)``\n\n'
        '```markdown\n```python\nhandlers[k](arg)\n```\n\n[^1]: A footnote.\n'
    )
    assert docs_site.rewrite(text, 'docs/index.md', 'v1.0.0') == text


@pytest.mark.parametrize('fence', ['````', '~~~~'])
def test_fenced_links_stay_literal_until_a_matching_closer_or_end_of_file(fence: str) -> None:
    prose = '[readme](../README.md)\n\n'
    rewritten = f'[readme]({REPO}/blob/v1.0.0/README.md)\n\n'
    code = f'{fence}markdown\n[example](../README.md)\n{fence[:-1]}\n[ref]: ../CHANGELOG.md'
    assert docs_site.rewrite(prose + code, 'docs/index.md', 'v1.0.0') == rewritten + code

    closed = f'{code}\n{fence}\n\n'
    assert docs_site.rewrite(prose + closed + prose, 'docs/index.md', 'v1.0.0') == rewritten + closed + rewritten


def test_fence_opening_on_last_line_preserves_its_info_string() -> None:
    text = '```markdown [example](../README.md)'
    assert docs_site.rewrite(text, 'docs/index.md', 'v1.0.0') == text


@pytest.mark.parametrize('fence', ['```', '~~~'])
@pytest.mark.parametrize(('indent', 'is_fence'), [('   ', True), ('    ', False), ('\t', False)])
def test_fence_openers_allow_at_most_three_columns(fence: str, indent: str, is_fence: bool) -> None:
    opening = f'{indent}{fence}python\n{indent}print(1)\n\n'
    link = '[readme](../README.md)\n'
    expected = link if is_fence else f'[readme]({REPO}/blob/v1.0.0/README.md)\n'
    assert docs_site.rewrite(opening + link, 'docs/index.md', 'v1.0.0') == opening + expected


@pytest.mark.parametrize('fence', ['```', '~~~'])
@pytest.mark.parametrize(('indent', 'is_closer'), [('   ', True), ('    ', False), ('\t', False)])
def test_fence_closers_allow_at_most_three_columns(fence: str, indent: str, is_closer: bool) -> None:
    code = f'{fence}markdown\n[example](../README.md)\n{indent}{fence}\n\n'
    link = '[readme](../README.md)\n'
    expected = f'[readme]({REPO}/blob/v1.0.0/README.md)\n' if is_closer else link
    assert docs_site.rewrite(code + link, 'docs/index.md', 'v1.0.0') == code + expected


@pytest.mark.parametrize('before', ['A stray ` tick.\n\n', 'Escaped \\` ticks \\` and ```span```. '])
def test_unpaired_or_escaped_backticks_do_not_hide_links(before: str) -> None:
    text = f'{before}See [home]({REPO}/blob/main/docs/index.md) and `code`.'
    assert docs_site.rewrite(text, 'docs/index.md', 'v1.0.0') == f'{before}See [home](index.md) and `code`.'


def test_an_existing_output_directory_is_refused_and_left_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / 'keep.txt').write_text('mine', encoding='utf-8')
    assert docs_site.main([str(tmp_path)]) == 1
    assert 'exists' in capsys.readouterr().err
    assert [p.name for p in tmp_path.iterdir()] == ['keep.txt']


def test_the_build_is_strict_and_its_failure_is_the_scripts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs: list[list[str]] = []

    def run(args: list[str], check: bool) -> subprocess.CompletedProcess[bytes]:
        assert not check
        runs.append(args)
        return subprocess.CompletedProcess(args, 1)

    monkeypatch.setattr(subprocess, 'run', run)
    out = tmp_path / 'out'
    assert docs_site.main([str(out), '--ref', 'v1.0.0']) == 1
    assert runs == [['zensical', 'build', '--strict', '--config-file', str(out / 'zensical.toml')]]
