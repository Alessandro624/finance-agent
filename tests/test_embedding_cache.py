from unittest.mock import Mock, call

import pytest

from src.retrieval.retrievers import embedder


@pytest.mark.parametrize("cached, offline", [(True, False), (False, False), (False, True)])
def test_embedding_cache_policy(monkeypatch, cached, offline):
    import huggingface_hub.constants
    import sentence_transformers

    constructor = Mock(side_effect=[object()] if cached else [OSError("missing model"), object()])
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", constructor)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", offline)

    # Bypass the process cache to simulate a new server startup.
    load = embedder.__wrapped__

    if offline and not cached:
        with pytest.raises(OSError, match="missing model"):
            load("test-model")
    else:
        load("test-model")

    expected = [call("test-model", device="cpu", local_files_only=True)]

    if not cached and not offline:
        expected.append(call("test-model", device="cpu"))

    assert constructor.call_args_list == expected
