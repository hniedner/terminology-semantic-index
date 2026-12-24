"""One HTTP request to the OpenSearch server of the tests, without what else the tests import."""

from __future__ import annotations

from base64 import b64encode
import http.client
from urllib.parse import unquote
from urllib.parse import urlsplit


def send(
    address: str, method: str, path: str, body: bytes | None, *, answer_within: float | None = None
) -> tuple[int, bytes]:
    """The status and the body of the answer. ``address`` is ``http://user:password@host:port``.

    With ``answer_within``, a ``TimeoutError`` is raised if the answer to the sent request takes more seconds.
    """
    parts = urlsplit(address)
    user = f'{unquote(parts.username or "")}:{unquote(parts.password or "")}'
    connection = http.client.HTTPConnection(parts.hostname or '', parts.port or 9200, timeout=120)
    try:
        headers = {'Content-Type': 'application/json', 'Authorization': f'Basic {b64encode(user.encode()).decode()}'}
        connection.request(method, path, body, headers)
        if answer_within is not None and connection.sock is not None:
            connection.sock.settimeout(answer_within)
        answer = connection.getresponse()
        return answer.status, answer.read()
    except http.client.HTTPException as error:  # such as an answer that breaks off
        raise ConnectionError(type(error).__name__) from None
    finally:
        connection.close()
