"""The two instruct checkpoints available through each inference backend."""

MODELS = {
    "ollama": {"gemma": "gemma4:e4b", "qwen": "qwen2.5:3b"},
    "unsloth": {"gemma": "unsloth/gemma-4-E4B-it", "qwen": "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"},
}
