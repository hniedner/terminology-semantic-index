"""Adapted donor invariants: gate waits for all jobs, CI limits runtimes, and releases restore no cache."""

from __future__ import annotations

from itertools import chain
from pathlib import Path
import re
import tomllib

import yaml

ROOT = Path(__file__).resolve().parents[1]
TAG_RELEASE = (
    "github.ref_type == 'tag' && startsWith(github.ref, 'refs/tags/v') && needs.ci.outputs.passed == 'true' && "
    "needs.ci.outputs.dist-artifact-id != ''"
)


def test_gate_needs_every_other_job() -> None:
    """A job omitted from gate's dependencies blocks neither a merge nor a release."""
    jobs = yaml.safe_load((ROOT / '.github/workflows/ci.yml').read_text())['jobs']
    assert set(jobs) - {'gate'} == set(jobs['gate']['needs'])


def test_an_edit_of_a_closed_pull_request_starts_no_job() -> None:
    """Its branch can be gone, and a red run would stand there without a reason. No other event has this state."""
    jobs = yaml.safe_load((ROOT / '.github/workflows/ci.yml').read_text())['jobs']
    is_open = "github.event.pull_request.state != 'closed'"
    assert {name: job['if'] for name, job in jobs.items()} == dict.fromkeys(jobs, is_open) | {
        'gate': f'always() && {is_open}'
    }


def test_codeql_scans_pull_requests_main_and_weekly_with_job_scoped_permissions() -> None:
    path = ROOT / '.github/workflows/codeql.yml'
    assert path.is_file(), 'CodeQL advanced setup needs a separate codeql.yml'
    workflow = yaml.safe_load(path.read_text())
    checkout, init, _ = workflow['jobs']['analyze']['steps']
    checkout_sha = checkout['uses'].removeprefix('actions/checkout@')
    codeql_sha = init['uses'].removeprefix('github/codeql-action/init@')
    assert re.fullmatch(r'[0-9a-f]{40}', checkout_sha)
    assert re.fullmatch(r'[0-9a-f]{40}', codeql_sha)
    assert workflow == {
        'name': 'CodeQL',
        True: {
            'pull_request': None,
            'push': {'branches': ['main']},
            'schedule': [{'cron': '53 6 * * 1'}],
        },
        'permissions': {},
        'jobs': {
            'analyze': {
                'name': 'Analyze (${{ matrix.language }})',
                'runs-on': 'ubuntu-24.04',
                'timeout-minutes': 15,
                'permissions': {'contents': 'read', 'security-events': 'write'},
                'strategy': {'fail-fast': False, 'matrix': {'language': ['actions', 'python']}},
                'steps': [
                    {'uses': f'actions/checkout@{checkout_sha}', 'with': {'persist-credentials': False}},
                    {
                        'uses': f'github/codeql-action/init@{codeql_sha}',
                        'with': {'languages': '${{ matrix.language }}', 'build-mode': 'none'},
                    },
                    {'uses': f'github/codeql-action/analyze@{codeql_sha}'},
                ],
            },
        },
    }


def test_contributing_lists_the_required_contexts_after_the_codeql_switch() -> None:
    document = (ROOT / 'CONTRIBUTING.md').read_text()
    section = document.partition('### Required checks\n')[2].split('\n##', 1)[0]
    assert [line for line in section.splitlines() if line.startswith('| `')] == [
        '| `gate` | CI |',
        '| `dependency-review` | Dependency Review |',
        '| `Analyze (actions)` | CodeQL (integration 15368) |',
        '| `Analyze (python)` | CodeQL (integration 15368) |',
    ]


def test_codeql_badge_tracks_the_repository_workflow_on_main() -> None:
    url = 'https://github.com/hniedner/terminology-semantic-index/actions/workflows/codeql.yml'
    badges = (ROOT / 'README.md').read_text().splitlines()
    assert [line for line in badges if line.startswith('[![CodeQL]')] == [
        f'[![CodeQL]({url}/badge.svg?branch=main)]({url}?query=branch%3Amain)',
    ]


# Drivers for the tests, under the LGPL.
EXEMPT = ['psycopg', 'psycopg-binary', 'psycopg-pool', 'psycopg2-binary']


def test_dependency_review_exempts_only_the_drivers_of_the_tests_and_no_scope() -> None:
    workflow = yaml.safe_load((ROOT / '.github/workflows/dependency-review.yml').read_text())
    (review,) = [step for step in workflow['jobs']['dependency-review']['steps'] if step.get('id') == 'review']
    assert review['with'] == {
        'fail-on-severity': 'low',
        'fail-on-scopes': 'runtime, development',
        'allow-licenses': (
            'MIT, MIT-0, Apache-2.0, BSD-2-Clause, BSD-2-Clause-Views, BSD-3-Clause, 0BSD, ISC, PSF-2.0, Python-2.0, '
            'Python-2.0.1, MPL-2.0, Unlicense, Zlib, CC0-1.0'
        ),
        'allow-dependencies-licenses': ', '.join(f'pkg:pypi/{name}' for name in EXEMPT),
    }


def test_the_package_itself_needs_no_driver_that_the_licence_check_exempts() -> None:
    """The exemption has no scope of its own, so it would also pass one that became a dependency of the package."""
    project = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']
    needed = [*project.get('dependencies', []), *chain.from_iterable(project['optional-dependencies'].values())]
    names = {re.split(r'[^A-Za-z0-9_.-]', one)[0].lower().replace('_', '-') for one in needed}

    assert 'numpy' in names
    assert names.isdisjoint(EXEMPT)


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


def test_the_release_check_runs_in_a_rehearsal() -> None:
    steps = yaml.safe_load((ROOT / '.github/workflows/release.yml').read_text())['jobs']['check-tag']['steps']
    (check,) = [step for step in steps if 'check_release.py release' in step.get('run', '')]
    assert 'if' not in check


def test_the_commits_job_checks_the_change_from_its_base_to_its_head() -> None:
    workflow = yaml.safe_load((ROOT / '.github/workflows/ci.yml').read_text())
    steps = workflow['jobs']['commits']['steps']
    assert steps[0]['with'] == {'persist-credentials': False, 'fetch-depth': 0}
    runs = [
        step
        for step in steps
        if any(f'{script}.py' in step.get('run', '') for script in ('check_api', 'check_commits'))
    ]
    assert [step['run'] for step in runs] == [
        'uv run --frozen python scripts/check_commits.py "$HEAD_SHA" "$BASE"',
        'uv run --frozen python scripts/check_api.py "$HEAD_SHA" "$BASE"',
    ]
    expected = {
        'BASE': '${{ github.event.pull_request.base.sha || github.event.before }}',
        'HEAD_SHA': '${{ github.event.pull_request.head.sha || github.sha }}',
        'PR_TITLE': '${{ github.event.pull_request.title }}',
    }
    assert [step['env'] for step in runs] == [expected, expected]


def test_ci_checks_title_edits_and_preserves_every_main_push() -> None:
    workflow = yaml.safe_load((ROOT / '.github/workflows/ci.yml').read_text())
    assert workflow[True]['pull_request'] == {'types': ['opened', 'edited', 'synchronize', 'reopened']}
    assert workflow['concurrency'] == {
        'group': "${{ github.workflow }}-${{ github.event_name == 'pull_request' && github.ref || github.sha }}",
        'cancel-in-progress': True,
    }


def test_a_tag_run_releases_whatever_started_it() -> None:
    jobs = yaml.safe_load((ROOT / '.github/workflows/release.yml').read_text())['jobs']
    assert {name: jobs[name]['if'] for name in ('draft-release', 'publish')} == {
        'draft-release': TAG_RELEASE,
        'publish': TAG_RELEASE,
    }


def test_checked_and_released_files_use_the_artifact_id_reported_by_dist() -> None:
    ci = yaml.safe_load((ROOT / '.github/workflows/ci.yml').read_text())
    release = yaml.safe_load((ROOT / '.github/workflows/release.yml').read_text())['jobs']
    upload = next(step for step in ci['jobs']['dist']['steps'] if 'upload-artifact' in step.get('uses', ''))
    assert ci['jobs']['dist']['outputs'] == {'artifact-id': f'${{{{ steps.{upload["id"]}.outputs.artifact-id }}}}'}
    assert ci[True]['workflow_call']['outputs']['dist-artifact-id']['value'] == '${{ jobs.dist.outputs.artifact-id }}'
    downloads = [
        (ci['jobs']['dist-check'], '${{ needs.dist.outputs.artifact-id }}'),
        (release['draft-release'], '${{ needs.ci.outputs.dist-artifact-id }}'),
        (release['publish'], '${{ needs.ci.outputs.dist-artifact-id }}'),
    ]
    for job, artifact_id in downloads:
        (download,) = [step for step in job['steps'] if 'download-artifact' in step.get('uses', '')]
        assert download['with'] == {'artifact-ids': artifact_id, 'path': 'dist'}


def test_the_release_notes_script_runs_without_the_token() -> None:
    workflow = yaml.safe_load((ROOT / '.github/workflows/release.yml').read_text())
    draft = workflow['jobs']['draft-release']
    assert 'GH_TOKEN' not in workflow.get('env', {})
    assert 'GH_TOKEN' not in draft.get('env', {})
    notes, create = draft['steps'][-2:]
    assert notes['env'] == {'TAG': '${{ github.ref_name }}'}
    assert 'changelog_notes.py' in notes['run']
    assert create['env'] == {
        'GH_TOKEN': '${{ github.token }}',
        'GH_REPO': '${{ github.repository }}',
        'TAG': '${{ github.ref_name }}',
    }
    assert 'scripts/' not in create['run']


def test_tag_job_only_runs_after_successful_main_push_to_this_repository() -> None:
    workflow = yaml.safe_load((ROOT / '.github/workflows/tag.yml').read_text())
    assert workflow[True] == {'workflow_run': {'workflows': ['CI'], 'types': ['completed'], 'branches': ['main']}}
    assert workflow['permissions'] == {}
    job = workflow['jobs']['tag']
    assert job['if'] == (
        "github.event.workflow_run.conclusion == 'success' && github.event.workflow_run.event == 'push' && "
        'github.event.workflow_run.head_repository.full_name == github.repository && '
        "github.event.workflow_run.head_branch == 'main' && github.repository == 'hniedner/terminology-semantic-index'"
    )
    assert job['permissions'] == {'contents': 'read'}
    assert job['steps'][0]['with'] == {
        'persist-credentials': False,
        'ref': '${{ github.event.workflow_run.head_sha }}',
        'fetch-depth': 0,
    }
    assert workflow['concurrency'] == {
        'group': 'tag-${{ github.event.workflow_run.head_sha }}',
        'cancel-in-progress': False,
    }


def test_tag_job_checks_release_before_reporting_the_owner_candidate() -> None:
    steps = yaml.safe_load((ROOT / '.github/workflows/tag.yml').read_text())['jobs']['tag']['steps']
    report = steps[-1]
    assert len(steps) == 3
    assert report['env'] == {'SHA': '${{ github.event.workflow_run.head_sha }}'}
    assert report['run'].splitlines() == [
        'git merge-base --is-ancestor "$SHA" origin/main',
        'tag=$(uv run --no-project --python 3.14 python scripts/release_tag.py "$SHA")',
        'if [ -z "$tag" ]; then',
        '  printf \'No new release to tag at %s.\\n\' "$SHA" | tee -a "$GITHUB_STEP_SUMMARY"',
        '  exit 0',
        'fi',
        'uv run --frozen --only-group release --python 3.14 python scripts/check_release.py release',
        (
            "printf 'Green main SHA: %s\\nOwner: create and push %s on that SHA.\\n' "
            '"$SHA" "$tag" | tee -a "$GITHUB_STEP_SUMMARY"'
        ),
    ]


def test_the_tests_run_on_arm_beside_all_that_run_on_x86() -> None:
    """Without a key ``runner`` of its own, GitHub would turn the job of 3.14 into the one on ARM."""
    jobs = yaml.safe_load((ROOT / '.github/workflows/ci.yml').read_text())['jobs']
    assert jobs['tests']['strategy']['matrix'] == {
        'python': ['3.12', '3.13', '3.14', '3.15'],
        'runner': ['ubuntu-latest'],
        'include': [
            {'python': '3.14', 'runner': 'ubuntu-24.04-arm'},
            {'python': '3.15', 'runner': 'ubuntu-latest', 'numpy': '2.6.0'},
        ],
    }
    assert jobs['minimum-versions']['strategy']['matrix'] == {
        'include': [
            {'runner': 'ubuntu-latest', 'part': 'full'},
            {'runner': 'ubuntu-24.04-arm', 'part': 'postgres'},
            {'runner': 'ubuntu-24.04-arm', 'part': 'rest'},
        ],
    }
    assert {jobs[name]['runs-on'] for name in ('tests', 'minimum-versions')} == {'${{ matrix.runner }}'}


def test_the_numpy_of_the_matrix_stays_until_the_tests_have_run() -> None:
    """``uv run`` would bring back the version of the lock before the tests, and they would pass without the other."""
    tests = yaml.safe_load((ROOT / '.github/workflows/ci.yml').read_text())['jobs']['tests']
    assert tests['env']['UV_NO_SYNC'] == '1'
    commands = [step.get('run', '') for step in tests['steps']]
    installed = commands.index('uv pip install "numpy==$NUMPY"')
    assert tests['steps'][installed]['if'] == 'matrix.numpy'
    assert tests['steps'][installed]['env'] == {'NUMPY': '${{ matrix.numpy }}'}
    checked = next(at for at, command in enumerate(commands) if "os.environ['NUMPY']" in command)
    assert commands.index('uv sync --locked') < installed < checked < commands.index('uv run --frozen pytest')
    assert tests['steps'][checked]['env']['NUMPY'] == '${{ matrix.numpy }}'


def test_coverage_consumes_the_single_ci_data_file_and_keeps_the_diff_gate() -> None:
    jobs = yaml.safe_load((ROOT / '.github/workflows/ci.yml').read_text())['jobs']
    upload = jobs['tests']['steps'][-1]
    assert upload['if'] == "matrix.python == '3.14' && matrix.runner == 'ubuntu-latest'"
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
    assert step.get('continue-on-error') is True
    assert 'continue-on-error' not in coverage
    assert [item['name'] for item in coverage['steps'] if 'continue-on-error' in item] == [
        'Upload the coverage to Codecov'
    ]
    assert yaml.safe_load((ROOT / 'codecov.yml').read_text()) == {
        'coverage': {
            'status': {'project': {'default': {'informational': True}}, 'patch': {'default': {'informational': True}}}
        },
        'comment': False,
    }
