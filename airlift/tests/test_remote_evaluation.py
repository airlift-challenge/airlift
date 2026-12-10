"""Remote evaluation round trip: RemoteEvaluationService <-> Redis <-> RemoteClient.

Marked ``redis`` and skipped unless ``--run-redis`` is given.  With
``AIRLIFT_TEST_REDIS_URL`` set (for example ``redis://127.0.0.1:6379/0``) the test
uses that server; otherwise it starts an in-process fakeredis TCP server, which
exercises the same client/service code over a real socket but is not Redis itself.
The database is flushed before use, so do not point it at a server holding data.
"""
import os
import socket
import threading
from urllib.parse import urlparse

import pytest

from airlift.tests.test_evaluator import generate_quick_test_scenarios

pytestmark = pytest.mark.redis


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def redis_endpoint():
    redis = pytest.importorskip("redis", reason="install the 'remote' extra")
    url = os.environ.get("AIRLIFT_TEST_REDIS_URL")
    if url:
        parsed = urlparse(url)
        host, port = parsed.hostname or "127.0.0.1", parsed.port or 6379
        db = int(parsed.path.lstrip("/") or 0)
        redis.Redis(host=host, port=port, db=db).flushdb()
        yield host, port, db
        return

    fakeredis = pytest.importorskip("fakeredis", reason="install fakeredis or set AIRLIFT_TEST_REDIS_URL")
    host, port = "127.0.0.1", _free_port()
    server = fakeredis.TcpFakeServer((host, port), server_type="redis")
    # Connection pools inside the evaluator objects stay open; do not wait for
    # their handler threads when the server shuts down.
    server.daemon_threads = True
    server.block_on_close = False
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield host, port, 0
    finally:
        server.shutdown()
        server.server_close()


def test_remote_round_trip(redis_endpoint, tmp_path, monkeypatch):
    from airlift.evaluators.local_evaluator import LocalEvaluationService
    from airlift.evaluators.service import RemoteEvaluationService
    from airlift.evaluators.utils import doremoteeval
    from airlift.solutions.baselines import RandomAgent

    host, port, db = redis_endpoint
    monkeypatch.chdir(tmp_path)  # the evaluators write result files to the working directory
    scenarios = tmp_path / "scenarios"
    generate_quick_test_scenarios(scenarios)

    output_dir = str(tmp_path / "results") + os.sep
    os.makedirs(output_dir)
    local_eval = LocalEvaluationService(test_env_folder=str(scenarios), output_dir=output_dir)
    service = RemoteEvaluationService(remote_host=host, remote_port=port, remote_db=db, local_eval=local_eval)

    outcome = {}

    def serve():
        try:
            outcome["result"] = service.run()
        except SystemExit as exc:  # the service exits after answering ENV_SUBMIT
            outcome["exit_code"] = exc.code

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()

    # doremoteeval always connects to 127.0.0.1, database 0.
    if (host, db) != ("127.0.0.1", 0):
        pytest.skip("doremoteeval only connects to redis://127.0.0.1:<port>/0")

    client_errors = []

    def evaluate():
        try:
            doremoteeval(scenarios, RandomAgent(), remote_port=port)
        except BaseException as exc:  # surface client failures in the test thread
            client_errors.append(exc)

    # The client blocks on Redis until the service answers, so run it in a thread:
    # a service failure then fails this test instead of hanging it.
    client = threading.Thread(target=evaluate, daemon=True)
    client.start()
    client.join(timeout=240)
    assert not client.is_alive(), f"client still waiting; service outcome: {outcome}"
    assert not client_errors, client_errors

    thread.join(timeout=60)
    assert not thread.is_alive(), "service did not finish after submission"
    assert outcome == {"exit_code": 0}, outcome
    assert local_eval.simulation_count + 1 == local_eval.num_scenarios
    assert (tmp_path / "results" / "breakdown_results.csv").exists()
