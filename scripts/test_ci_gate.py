"""Adapted donor invariants: gate waits for all jobs, CI limits runtimes, and releases restore no cache."""

from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_gate_needs_every_other_job() -> None:
    """A job omitted from gate's dependencies blocks neither a merge nor a release."""
    jobs = yaml.safe_load((ROOT / '.github/workflows/ci.yml').read_text())['jobs']
    assert set(jobs) - {'gate'} == set(jobs['gate']['needs'])


def test_every_job_on_a_runner_has_a_time_limit() -> None:
    """A workflow call has no runner of its own; its jobs have their own limits."""
    unlimited = [
        f'{path.name}: {name}'
        for path in sorted((ROOT / '.github/workflows').glob('*.yml'))
        for name, job in yaml.safe_load(path.read_text())['jobs'].items()
        if 'uses' not in job and 'timeout-minutes' not in job
    ]
    assert unlimited == []


def test_no_job_of_a_tag_run_restores_a_cache() -> None:
    jobs = yaml.safe_load((ROOT / '.github/workflows/ci.yml').read_text())['jobs']
    settings = [
        (name, step.get('with', {}).get('enable-cache', 'auto'))
        for name, job in jobs.items()
        for step in job.get('steps', [])
        if step.get('uses', '').startswith('astral-sh/setup-uv@')
    ]
    assert [(name, value) for name, value in settings if value not in {'auto', False}] == []
    assert {value for name, value in settings if name in {'dist', 'dist-check'}} == {False}


def test_coverage_consumes_the_single_ci_data_file_and_keeps_the_diff_gate() -> None:
    jobs = yaml.safe_load((ROOT / '.github/workflows/ci.yml').read_text())['jobs']
    upload = jobs['tests']['steps'][-1]
    assert upload['if'] == "matrix.python == '3.14'"
    assert upload['with'] == {
        'name': 'coverage-tests',
        'path': '.coverage',
        'include-hidden-files': True,
        'if-no-files-found': 'error',
        'retention-days': 7,
    }
    coverage = jobs['coverage']
    assert coverage['needs'] == 'tests'
    download, report, _ = coverage['steps'][-3:]
    assert re.fullmatch(r'actions/download-artifact@[0-9a-f]{40}', download['uses'])
    assert download['with'] == {'name': upload['with']['name'], 'path': '.'}
    assert report['env'] == {'BASE': '${{ github.event.pull_request.base.sha || github.event.before }}'}
    assert report['run'].splitlines() == [
        'test -s .coverage',
        'uv run --frozen coverage report',
        'uv run --frozen coverage xml',
        'if [ -z "$BASE" ] || [ "$BASE" = 0000000000000000000000000000000000000000 ]; then',
        '  echo "This event names no base commit (a new branch or tag, or a manual run): comparing with HEAD~1."',
        '  BASE=HEAD~1',
        'fi',
        'uv run --frozen diff-cover coverage.xml --compare-branch="$BASE" --fail-under=95',
    ]


def test_codecov_is_informational_and_only_coverage_gets_oidc_in_ci() -> None:
    jobs = yaml.safe_load((ROOT / '.github/workflows/ci.yml').read_text())['jobs']
    assert {name for name, job in jobs.items() if 'id-token' in job.get('permissions', {})} == {'coverage'}
    coverage = jobs['coverage']
    assert coverage['permissions'] == {'contents': 'read', 'id-token': 'write'}
    step = coverage['steps'][-1]
    assert re.fullmatch(r'codecov/codecov-action@[0-9a-f]{40}', step['uses'])
    assert step['with'] == {'use_oidc': True, 'files': 'coverage.xml', 'fail_ci_if_error': False}
    assert yaml.safe_load((ROOT / 'codecov.yml').read_text()) == {
        'coverage': {
            'status': {'project': {'default': {'informational': True}}, 'patch': {'default': {'informational': True}}}
        },
        'comment': False,
    }
