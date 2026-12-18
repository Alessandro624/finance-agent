"""Select the inference backend without loading a model at dashboard startup."""

import os
from threading import Lock

import streamlit as st

from src.llm import LLM, OllamaLLM
from src.model_ids import MODELS

UNSLOTH_ID = MODELS["unsloth"]["gemma"]


def model_options():
    if os.environ.get("FINANCE_DEMO_BACKEND") == "unsloth":
        # Load one checkpoint per dashboard process to keep GPU memory bounded.
        selected = os.getenv("FINANCE_DEMO_MODEL")
        return [selected if selected in MODELS["unsloth"].values() else UNSLOTH_ID]
    return [MODELS["ollama"]["qwen"], MODELS["ollama"]["gemma"]]


class SharedModel:
    def __init__(self, model):
        self.model = model
        self.lock = Lock()

    def complete(self, *args, **kwargs):
        with self.lock:
            return self.model.complete(*args, **kwargs)


@st.cache_resource(show_spinner="Loading the notebook model")
def gpu_model(model_id):
    return SharedModel(LLM(model_id, max_seq_length=8192))


def get_model(model_id):
    if model_id in MODELS["unsloth"].values():
        return gpu_model(model_id)
    return OllamaLLM(model_id, host=os.environ.get("FINANCE_OLLAMA_URL", "http://127.0.0.1:11434"))
