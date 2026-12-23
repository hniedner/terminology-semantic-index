"""Distribution checks reject altered archives, unexpected contents and inconsistent metadata."""

from __future__ import annotations

import io
import subprocess
import tarfile
import tomllib
from typing import TYPE_CHECKING
import zipfile

import pytest

import check_dist

if TYPE_CHECKING:
    from pathlib import Path

VERSION = check_dist.source_version()
NAME = 'terminology_semantic_index'
SDIST = f'{NAME}-{VERSION}'
INFO = f'{SDIST}.dist-info'
INIT = f'{NAME}/__init__.py'


def git(*args: str) -> bytes:
    return subprocess.run(['git', '-C', str(check_dist.ROOT), *args], capture_output=True, check=True).stdout


PROJECT = tomllib.loads(git('show', 'HEAD:pyproject.toml').decode())['project']
OPTIONAL = [
    f"{requirement}; extra == '{extra}'"
    for extra, requirements in PROJECT['optional-dependencies'].items()
    for requirement in requirements
]
METADATA = (
    f'Name: terminology-semantic-index\nVersion: {VERSION}\nLicense-Expression: Apache-2.0\n'
    'Requires-Python: >=3.12\n'
    + ''.join(f'Requires-Dist: {requirement}\n' for requirement in [*PROJECT['dependencies'], *OPTIONAL])
).encode()
PACKAGE = git('ls-files', '-z', f'src/{NAME}').decode().rstrip('\0').split('\0')
GOOD_SDIST = {
    f'{SDIST}/PKG-INFO': METADATA,
    f'{SDIST}/LICENSE': git('show', 'HEAD:LICENSE'),
    f'{SDIST}/README.md': git('show', 'HEAD:README.md'),
    f'{SDIST}/pyproject.toml': git('show', 'HEAD:pyproject.toml'),
    **{f'{SDIST}/{path}': git('show', f'HEAD:{path}') for path in PACKAGE},
}
GOOD_WHEEL = {
    **{path.removeprefix('src/'): git('show', f'HEAD:{path}') for path in PACKAGE},
    f'{INFO}/METADATA': METADATA,
    f'{INFO}/WHEEL': b'',
    f'{INFO}/RECORD': b'',
    f'{INFO}/licenses/LICENSE': git('show', 'HEAD:LICENSE'),
    f'{INFO}/entry_points.txt': b'[console_scripts]\ntsi = terminology_semantic_index.command:main\n',
}


def build(
    directory: Path,
    sdist: list[tuple[str, bytes]] | None = None,
    wheel: list[tuple[str, bytes]] | None = None,
) -> None:
    with tarfile.open(directory / f'{SDIST}.tar.gz', 'w:gz') as archive:
        for name, content in GOOD_SDIST.items() if sdist is None else sdist:
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    with zipfile.ZipFile(directory / f'{SDIST}-py3-none-any.whl', 'w') as archive:
        for name, content in GOOD_WHEEL.items() if wheel is None else wheel:
            archive.writestr(name, content)


@pytest.mark.parametrize(('tag', 'result'), [(f'v{VERSION}', 0), (VERSION, 1), ('v99.8.7', 1)])
def test_only_the_tag_of_the_source_version_passes(tag: str, result: int) -> None:
    assert check_dist.main(['tag', tag]) == result


def test_clean_artefacts_pass(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / '.gitignore').write_text('*\n')
    build(tmp_path)
    assert check_dist.main(['dist', str(tmp_path)]) == 0
    assert capsys.readouterr().out == f'check_dist dist: version {VERSION}, nothing found\n'


@pytest.mark.parametrize(
    ('member', 'finding'),
    [
        (f'{SDIST}/.claude/settings.json', '.claude/settings.json is private and must stay out'),
        (f'{SDIST}/scratch.txt', 'scratch.txt is not tracked by git'),
        ('pyproject.toml', f'pyproject.toml is outside {SDIST}/'),
    ],
)
def test_bad_sdist_member_fails(member: str, finding: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    build(tmp_path, sdist=[*GOOD_SDIST.items(), (member, b'')])
    assert check_dist.main(['dist', str(tmp_path)]) == 1
    assert capsys.readouterr().err == f'sdist: {finding}\n'


def test_an_altered_sdist_member_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    build(tmp_path, sdist=list({**GOOD_SDIST, f'{SDIST}/pyproject.toml': b'changed'}.items()))
    assert check_dist.main(['dist', str(tmp_path)]) == 1
    assert capsys.readouterr().err == 'sdist: pyproject.toml is not the file as committed\n'


@pytest.mark.parametrize('member', ['pyproject.toml', 'README.md', f'src/{INIT}'])
def test_sdist_requires_build_inputs(tmp_path: Path, member: str, capsys: pytest.CaptureFixture[str]) -> None:
    """A valid wheel must not hide a missing build input in its source distribution."""
    build(tmp_path, sdist=[(name, contents) for name, contents in GOOD_SDIST.items() if name != f'{SDIST}/{member}'])
    assert check_dist.main(['dist', str(tmp_path)]) == 1
    assert capsys.readouterr().err == f'sdist: no {member}\n'


def test_an_earlier_duplicate_member_still_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.warns(UserWarning, match='Duplicate name'):
        build(
            tmp_path,
            sdist=[(f'{SDIST}/pyproject.toml', b'changed'), *GOOD_SDIST.items()],
            wheel=[(INIT, b'changed'), *GOOD_WHEEL.items()],
        )
    assert check_dist.main(['dist', str(tmp_path)]) == 1
    assert (
        capsys.readouterr().err
        == f'sdist: pyproject.toml appears more than once\nwheel: {INIT} appears more than once\n'
    )


@pytest.mark.parametrize(
    ('member', 'finding'),
    [
        (INIT, f'{INIT} is not src/{INIT} as committed'),
        (f'{INFO}/licenses/LICENSE', f'{INFO}/licenses/LICENSE is not LICENSE as committed'),
        (f'{INFO}/entry_points.txt', f'{INFO}/entry_points.txt does not hold exactly the scripts of pyproject.toml'),
        (f'{INFO}/other.txt', f'{INFO}/other.txt is not a file a wheel of this project holds'),
        ('tests/__init__.py', f'tests/__init__.py is outside {NAME}/ and {INFO}/'),
    ],
)
def test_bad_wheel_member_fails(member: str, finding: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    build(tmp_path, wheel=list({**GOOD_WHEEL, member: b'changed'}.items()))
    assert check_dist.main(['dist', str(tmp_path)]) == 1
    assert capsys.readouterr().err == f'wheel: {finding}\n'


@pytest.mark.parametrize('member', [INIT, f'{INFO}/licenses/LICENSE', f'{INFO}/entry_points.txt'])
def test_missing_wheel_members_fail(member: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    build(tmp_path, wheel=[(name, contents) for name, contents in GOOD_WHEEL.items() if name != member])
    assert check_dist.main(['dist', str(tmp_path)]) == 1
    assert capsys.readouterr().err == f'wheel: {member} is missing\n'


@pytest.mark.parametrize(
    ('before', 'after', 'finding'),
    [
        (b'Name: terminology-semantic-index', b'Name: other', 'states Name other, not terminology-semantic-index'),
        (f'Version: {VERSION}'.encode(), b'Version: 9.9.9', f'states Version 9.9.9, not {VERSION}'),
        (b'Requires-Python: >=3.12', b'Requires-Python: >=3.11', 'states Requires-Python >=3.11, not >=3.12'),
        (
            b'License-Expression: Apache-2.0',
            b'License-Expression: MIT',
            'states License-Expression MIT, not Apache-2.0',
        ),
        (b'\n', b'\nRequires-Dist: extra-package\n', 'requires extra-package, which pyproject.toml does not declare'),
    ],
)
def test_wrong_metadata_in_either_artifact_fails(
    before: bytes, after: bytes, finding: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    altered = METADATA.replace(before, after, 1)
    build(
        tmp_path,
        sdist=list({**GOOD_SDIST, f'{SDIST}/PKG-INFO': altered}.items()),
        wheel=list({**GOOD_WHEEL, f'{INFO}/METADATA': altered}.items()),
    )
    assert check_dist.main(['dist', str(tmp_path)]) == 1
    assert capsys.readouterr().err == f'sdist: its metadata {finding}\nwheel: its metadata {finding}\n'


def test_missing_metadata_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    build(
        tmp_path,
        sdist=[(name, contents) for name, contents in GOOD_SDIST.items() if name != f'{SDIST}/PKG-INFO'],
        wheel=[(name, contents) for name, contents in GOOD_WHEEL.items() if name != f'{INFO}/METADATA'],
    )
    assert check_dist.main(['dist', str(tmp_path)]) == 1
    assert capsys.readouterr().err == 'sdist: no PKG-INFO\nwheel: no METADATA\n'


def test_an_additional_distribution_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    build(tmp_path)
    (tmp_path / 'other.tar.gz').touch()
    assert check_dist.main(['dist', str(tmp_path)]) == 1
    assert capsys.readouterr().err == (
        f'{tmp_path} holds {sorted([f"{SDIST}.tar.gz", f"{SDIST}-py3-none-any.whl", "other.tar.gz"])}, '
        f'not exactly {SDIST}.tar.gz and {SDIST}-py3-none-any.whl\n'
    )
