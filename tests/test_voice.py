from types import SimpleNamespace

from src.voice import transcribe


class Model:
    def transcribe(self, path, **kwargs):
        assert path.shape == (16000,) and path.dtype.name == "float32"
        return [SimpleNamespace(text=" I spent 12 dollars. ")], None


def test_transcription_only(tmp_path):
    audio = tmp_path / "sample.wav"
    import pytest

    pytest.importorskip("av")
    import wave

    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 2, 8000, 0, "NONE", ""))
        stream.writeframes(bytes(16000))

    assert transcribe(audio, Model()) == "I spent 12 dollars."


def test_draft_does_not_write():
    import pytest

    from src.voice import propose

    class Client:
        def tools_for_chat_template(self):
            return [{"function": {"name": "add_transaction"}}]

        def call(self, *args):
            raise AssertionError("Unexpected write")

    args = dict(amount=12, date="2019-10-31", description="Food")
    call = dict(name="add_transaction", arguments=args)
    llm = SimpleNamespace(complete=lambda *a: SimpleNamespace(errors=[], calls=[call]))
    assert propose("Food", llm, Client()) == args

    for amount in (True, -1, 0, 1.231, float("nan")):
        args["amount"] = amount
        with pytest.raises(ValueError):
            propose("Food", llm, Client())

    call["name"] = "set_budget"
    with pytest.raises(ValueError):
        propose("Food", llm, Client())


def test_new_recording_or_account_invalidates_draft():
    from src.voice import sync_recording

    state = {}
    for value in [(1, "q", b"a"), (1, "q", b"b"), (1, "q", None), (2, "q", None), (2, "other", None)]:
        sync_recording(state, *value)
        assert state["voice_text"] == "" and "draft" not in state

        state.update(voice_text="Reviewed", draft="pending")
        sync_recording(state, *value)
        assert state["voice_text"] == "Reviewed" and state["draft"] == "pending"
