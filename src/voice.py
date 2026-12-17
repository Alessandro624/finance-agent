"""Optional local speech-to-text. Transcription never executes a financial operation."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path


@lru_cache(maxsize=1)
def whisper_model():
    from faster_whisper import WhisperModel

    return WhisperModel("small", device="cpu", compute_type="int8")


def read_audio(path):
    """Decode the first audio stream to Whisper's 16 kHz mono float samples."""
    import av
    import numpy as np

    convert = av.AudioResampler(format="flt", layout="mono", rate=16000)

    with av.open(str(path)) as clip:
        if not clip.streams.audio:
            raise ValueError("The recording contains no audio.")
        frames = [
            out.to_ndarray().ravel() for frame in clip.decode(audio=0) for out in convert.resample(frame)
        ]
        frames.extend(out.to_ndarray().ravel() for out in convert.resample(None))

    if not frames:
        raise ValueError("The recording is empty.")
    return np.concatenate(frames)


def transcribe(path: str | Path, model=None, language=None) -> str:
    """Decode a recording in the selected language without sending it to the chat model."""
    path = Path(path)

    if not path.is_file():
        raise ValueError("Audio file not found")

    if model is None:
        model = whisper_model()
    segments, _ = model.transcribe(
        read_audio(path), vad_filter=True, language=language, condition_on_previous_text=False
    )
    return " ".join(s.text.strip() for s in segments).strip()


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio")
    args = parser.parse_args()
    print(transcribe(args.audio))


def propose(text, llm, client):
    """Ask for one draft only. This function has no path to a database write."""
    from datetime import date
    from decimal import Decimal

    from src import config

    tools = [t for t in client.tools_for_chat_template() if t["function"]["name"] == "add_transaction"]
    messages = [
        {
            "role": "system",
            "content": (
                f"Today is {config.TODAY}. Extract one explicit USD purchase using add_transaction. "
                "Never guess an amount. For unclear input, multiple purchases or other currencies ask for clarification."
            ),
        },
        {"role": "user", "content": text},
    ]

    reply = llm.complete(messages, tools)
    if reply.errors or len(reply.calls) != 1 or reply.calls[0]["name"] != "add_transaction":
        raise ValueError("Please describe exactly one USD expense.")

    args = reply.calls[0]["arguments"]
    if not isinstance(args, dict) or set(args) - {"amount", "description", "date", "category"}:
        raise ValueError("Invalid draft fields")

    amount, description = args.get("amount"), args.get("description")
    if (
        type(amount) not in (int, float)
        or not 0 < amount <= 1e9
        or Decimal(str(amount)).as_tuple().exponent < -2
    ):
        raise ValueError("Check the amount in USD and cents.")

    if not isinstance(description, str) or not 0 < len(description.strip()) <= 200:
        raise ValueError("Check the description.")

    if not isinstance(args.get("date"), str) or date.fromisoformat(args["date"]).isoformat() != args["date"]:
        raise ValueError("Check the date.")

    if args.get("category") is not None and args["category"] not in config.CATEGORIES:
        raise ValueError("Check the category.")
    return args.copy()


def sync_recording(state, user, model, content, language=None):
    """Clear the editable text and draft whenever their source changes."""

    digest = None if content is None else sha256(content).hexdigest()
    source = (user, model, digest, language)

    if state.get("voice_source") != source:
        state["voice_source"] = source
        state.pop("draft", None)
        state["voice_text"] = ""
    return source


def voice_panel(user, model, get_client=None, *, in_dialog=False):
    """Review speech, then review the structured draft. Only an explicit save writes the transaction."""
    from contextlib import closing, nullcontext
    from tempfile import TemporaryDirectory

    import streamlit as st

    from src.agent import open_user
    from src.demo_model import get_model

    def client_context():
        return nullcontext(get_client(user)) if get_client else closing(open_user(user, ingest=False))

    state = st.session_state
    preparing = state.pop("voice_prepare", False)
    language = st.selectbox("Recording language", ["English", "Italiano"], disabled=preparing)
    code = "en" if language == "English" else "it"
    audio = st.audio_input("Record one expense", key=f"record_{user}", disabled=preparing)
    content = audio.getbuffer() if audio is not None else None
    source = sync_recording(state, user, model, content, code)
    key = "voice_text"

    if audio and st.button("Transcribe", disabled=preparing):
        state.pop("draft", None)
        state[key] = ""
        try:
            with TemporaryDirectory() as folder:
                path = Path(folder) / "memo.wav"
                path.write_bytes(content)

                with st.spinner("Transcribing"):
                    state[key] = transcribe(path, language=code)

                    if not state[key]:
                        st.warning("No speech detected. Check the recording and try again.")
        except Exception as exc:
            st.error(f"Could not transcribe. Check Whisper installation ({type(exc).__name__}).")

    text = st.text_area("Reviewed transcript", key=key, disabled=preparing)
    if state.get("draft", ())[:2] != (source, text):
        state.pop("draft", None)

    def queue_draft():
        state.pop("draft", None)
        state["voice_prepare"] = True

    st.button("Prepare expense", disabled=preparing or not text.strip(), on_click=queue_draft)
    if preparing:
        try:
            with st.status("Preparing expense", expanded=True) as progress:
                progress.write("Connecting to the finance tools...")

                with client_context() as client:
                    progress.write(
                        "Waiting for the local model to extract the amount, date and description..."
                    )
                    args = propose(text, get_model(model), client)
            state.draft = (source, text, args)
        except Exception as exc:
            state["voice_error"] = (
                f"No draft created. Check the text and model backend ({type(exc).__name__})."
            )

        st.rerun(scope="fragment" if in_dialog else "app")

    if error := state.pop("voice_error", None):
        st.error(error)

    if "draft" in state:
        review_draft(st, state, user, client_context)


def review_draft(st, state, user, client_context):
    """Submit only the reviewed draft and avoid automatic retries after an uncertain write."""
    st.write(f"Save to demo user {user} in USD?")
    fields = state.draft[2]

    with st.container(border=True):
        st.metric("Expense", f"${fields['amount']:,.2f}")
        st.text(fields["description"])
        st.caption(f"{fields['date']} | {fields.get('category') or 'Automatic category'}")

    if st.button("Cancel draft"):
        state.pop("draft")
        st.rerun()

    if st.button("Confirm and save expense", type="primary"):
        args = state.pop("draft")[2]
        try:
            with client_context() as client:
                result = client.call("add_transaction", args)
        except Exception:
            st.error("Unknown result. Check transactions before trying again.")
            return

        if result.get("ok"):
            st.success("Expense saved. Refresh the dashboard to update the chart.")
        else:
            st.error(result.get("error", "Could not save expense."))


if __name__ == "__main__":
    main()
