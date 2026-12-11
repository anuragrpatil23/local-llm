"""local-llm as a package: generate replies to many prompts with a local engine.

    from local_llm import generate
    replies = generate(prompts, "/path/to/Qwen3.5-9B", max_tokens=16384, temperature=0.0)
    replies[0].text, replies[0].token_ids, replies[0].finish_reason
    replies.engine        # {"name": "vllm", "version": "0.35.0"}, for run.json

On Minerva the engine is vLLM, in its own venv (docs/minerva.md). local_llm.generation says how
the venv is found.
"""

from local_llm.generation import VENV_ENV, Replies, Reply, generate

__all__ = ["generate", "Reply", "Replies", "VENV_ENV"]
