import asyncio
import threading
from contextlib import asynccontextmanager

import pytest

from src import mcp_client


def test_timeout_unwinds_transport_and_closes_loop(monkeypatch):
    released = threading.Event()

    @asynccontextmanager
    async def stalled(*args, **kwargs):
        try:
            await asyncio.Event().wait()
            yield
        finally:
            released.set()

    monkeypatch.setattr(mcp_client, "stdio_client", stalled)
    client = mcp_client.FinanceMCP(1971)

    with pytest.raises(TimeoutError, match="did not start"):
        client.start(timeout=0.25)

    assert released.is_set() and client.timed_out
    assert not client._thread.is_alive() and client._loop.is_closed()
    client.close()


def test_startup_error_closes_loop(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("transport unavailable")

    monkeypatch.setattr(mcp_client, "stdio_client", fail)
    client = mcp_client.FinanceMCP(1971)

    with pytest.raises(RuntimeError, match="transport unavailable"):
        client.start()

    assert not client._thread.is_alive() and client._loop.is_closed()

    with pytest.raises(RuntimeError, match="not running"):
        client.call("get_summary")
