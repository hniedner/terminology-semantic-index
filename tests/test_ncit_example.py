"""``examples/ncit``: its sets fit its source file, and its script builds an index."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler
from http.server import HTTPServer
import importlib.util
from pathlib import Path
import threading
from typing import Any
from typing import override
from urllib.error import HTTPError

import pytest

from recorded_sample import RecordedModel
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.evaluation_sets import load_set
from terminology_semantic_index.sources import load_source
from terminology_semantic_index.sources import profile_of
from terminology_semantic_index.sqlite_store import SqliteStore
from test_sources import evs

EXAMPLE = Path(__file__).parent.parent / 'examples' / 'ncit'


@pytest.fixture
def script() -> Any:
    path = EXAMPLE / 'build.py'
    spec = importlib.util.spec_from_file_location('ncit_example', path)
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


@pytest.mark.parametrize('release', ['26.09d', '26.11e'])
def test_a_measured_set_is_for_the_profile_of_the_source_file_and_the_ranking_of_sqlite(
    release: str, tmp_path: Path
) -> None:
    judged = load_set(EXAMPLE / f'ncit-{release}.json')
    index = SemanticIndex(SqliteStore(tmp_path / 'index.sqlite3'))

    assert judged.releases == {'ncit': (release,)}
    assert judged.profile == profile_of([load_source(EXAMPLE / 'ncit.toml')]).digest
    assert judged.ranking == index.ranking.identity(index.store.ranking)
    assert not judged.test_only


def test_the_script_follows_no_redirect(script: Any) -> None:
    asked: list[str] = []

    class Elsewhere(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            asked.append(self.path)
            self.send_response(302)
            self.send_header('Location', '/elsewhere')
            self.end_headers()

        @override
        def log_message(self, format: str, *args: object) -> None:
            pass

    with HTTPServer(('127.0.0.1', 0), Elsewhere) as server:
        answering = threading.Thread(target=server.serve_forever)
        answering.start()
        try:
            with pytest.raises(HTTPError, match='302'):
                script.request(f'http://127.0.0.1:{server.server_port}/first')
        finally:
            server.shutdown()
            answering.join()

    assert asked == ['/first']


def test_the_script_builds_the_newest_release_from_its_pages(tmp_path: Path, script: Any) -> None:
    request, _ = evs()
    index = SemanticIndex(SqliteStore(tmp_path / 'index.sqlite3'), RecordedModel())

    built = script.build(index, request)

    [status] = index.list_builds()
    assert status.manifest == built
    assert (built.kind, status.active, built.counts.records) == ('production', False, 167)
    [release] = built.releases
    assert (release.source, release.version, release.date) == ('ncit', '26.09d', '2026-09-28')
