import pytest
import requests

from HeraSys.backends import RayWorker
from HeraSys.gpu import GPUWorker


def test_google_errors_do_not_write_credentials_to_trace(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key-must-not-leak")
    monkeypatch.setenv("GOOGLE_CSE_ID", "test-engine")

    def fail(*args, **kwargs):
        raise requests.RequestException("URL contains key=test-key-must-not-leak")

    monkeypatch.setattr(requests, "get", fail)
    worker = GPUWorker("tool")
    request = {
        "op": "web_search",
        "inputs": {"search_query": "test"},
        "config": {"provider": "google", "top_k": 5},
        "outputs": ["result"],
    }
    with pytest.raises(RuntimeError) as error:
        worker.execute_batch([request])
    assert "test-key-must-not-leak" not in str(error.value)
    assert "Google Search request failed" in str(error.value)


def test_auto_web_search_uses_google_api_when_configured_without_fallback_sleep(
    monkeypatch,
):
    import time

    monkeypatch.setenv("GOOGLE_API_KEY", "live-google-key")
    monkeypatch.setenv("GOOGLE_CSE_ID", "live-cse-id")
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    monkeypatch.delenv("WEB_SEARCH_API_URL", raising=False)

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "items": [
                    {"snippet": "Live Google snippet 1"},
                    {"snippet": "Live Google snippet 2"},
                ]
            }

    calls = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return Response()

    monkeypatch.setattr(requests, "get", fake_get)
    worker = GPUWorker("tool")
    request = {
        "op": "web_search",
        "inputs": {"search_query": "HeraSys scheduling"},
        "config": {"provider": "auto", "top_k": 5, "latency_s": 0.5},
        "outputs": ["web_context"],
    }
    started = time.perf_counter()
    results = worker.execute_batch([request])
    elapsed = time.perf_counter() - started
    assert results[0]["output"]["web_context"] == [
        "Live Google snippet 1",
        "Live Google snippet 2",
    ]
    assert len(calls) == 1
    assert "googleapis.com/customsearch/v1" in calls[0][0]
    assert elapsed < 0.25


def test_auto_web_search_uses_serper_api_when_configured(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_CSE_ID", raising=False)
    monkeypatch.setenv("SERPER_API_KEY", "live-serper-key")
    monkeypatch.delenv("WEB_SEARCH_API_URL", raising=False)

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"organic": [{"snippet": "Serper live result"}]}

    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return Response()

    monkeypatch.setattr(requests, "post", fake_post)
    worker = GPUWorker("tool")
    request = {
        "op": "web_search",
        "inputs": {"search_query": "LLM workflow serving"},
        "config": {"provider": "auto", "top_k": 3, "latency_s": 0.5},
        "outputs": ["web_context"],
    }
    results = worker.execute_batch([request])
    assert results[0]["output"]["web_context"] == ["Serper live result"]
    assert len(calls) == 1
    assert "google.serper.dev/search" in calls[0][0]


def test_auto_web_search_falls_back_to_fixture_delay_on_api_error(monkeypatch):
    import time

    monkeypatch.setenv("GOOGLE_API_KEY", "secret-key")
    monkeypatch.setenv("GOOGLE_CSE_ID", "cse-id")
    monkeypatch.setenv("HERASYS_DISABLE_DDG", "1")

    def fail(*args, **kwargs):
        raise requests.RequestException("network unreachable")

    monkeypatch.setattr(requests, "get", fail)
    worker = GPUWorker("tool")
    request = {
        "op": "web_search",
        "inputs": {"search_query": "offline fallback query"},
        "config": {"provider": "auto", "top_k": 3, "latency_s": 0.05},
        "outputs": ["web_context"],
    }
    started = time.perf_counter()
    results = worker.execute_batch([request])
    elapsed = time.perf_counter() - started
    assert results[0]["output"]["web_context"] == [
        "Offline fixture for offline fallback query"
    ]
    assert elapsed >= 0.04


def test_auto_web_search_ddg_backoff_avoids_repeated_offline_stalls(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_CSE_ID", raising=False)
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    monkeypatch.delenv("WEB_SEARCH_API_URL", raising=False)
    monkeypatch.delenv("HERASYS_DISABLE_DDG", raising=False)

    attempts = []

    def fail(*args, **kwargs):
        attempts.append(args[0])
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(requests, "get", fail)
    worker = GPUWorker("tool")
    request = {
        "op": "web_search",
        "inputs": {"search_query": "offline query"},
        "config": {"provider": "auto", "top_k": 3, "latency_s": 0.0},
        "outputs": ["web_context"],
    }
    first = worker.execute_batch([request])
    second = worker.execute_batch([request])
    assert first[0]["output"]["web_context"] == ["Offline fixture for offline query"]
    assert second[0]["output"]["web_context"] == ["Offline fixture for offline query"]
    assert len(attempts) == 1


def test_ray_release_sends_only_kv_handles():
    import asyncio

    class Actor:
        calls = []

        class release:
            @staticmethod
            async def remote(outputs):
                Actor.calls.append(outputs)

    async def scenario():
        worker = RayWorker(Actor())
        await worker.release([{"vectors": [[1, 2, 3]], "answer": "text"}])
        assert not Actor.calls
        await worker.release([{"vectors": [[1, 2, 3]], "state": {"state_key": "kv-1"}}])
        assert Actor.calls == [[{"state": {"state_key": "kv-1"}}]]

    asyncio.run(scenario())


def test_deferred_kv_release_is_piggybacked_and_finally_flushed():
    import asyncio

    class Actor:
        batches = []
        releases = []

        class execute_batch:
            @staticmethod
            async def remote(requests, *, releases=None):
                Actor.batches.append((requests, releases))
                return ["result"]

        class release:
            @staticmethod
            async def remote(outputs):
                Actor.releases.append(outputs)

    async def scenario():
        worker = RayWorker(Actor(), defer_releases=True)
        first, last = (
            {"state": {"state_key": "first"}},
            {"state": {"state_key": "last"}},
        )
        await worker.release([first])
        assert not Actor.releases
        assert await worker.execute_batch(["next request"]) == ["result"]
        assert Actor.batches == [(["next request"], [first])]
        await worker.release([last])
        await worker.flush_releases()
        assert Actor.releases == [[last]]
        assert not worker.pending_releases

    asyncio.run(scenario())
