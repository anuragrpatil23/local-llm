"""local-llm as a package: generate replies to many prompts with a local engine.

    from local_llm import generate
    replies = generate(prompts, "/path/to/Qwen3.5-9B", max_tokens=16384, temperature=0.0)
    replies[0].text, replies[0].token_ids, replies[0].finish_reason
    replies.engine        # {"name": "vllm", "version": "0.35.0"}, for run.json

    # a few hundred prompts per engine call, each chunk handed back as soon as it finishes
    generate(prompts, model, 16384, chunk_size=300, on_chunk=write_them_down)
    # a prompt with a picture, or asked with a LoRA adapter (a folder vLLM can load)
    generate([{"prompt": text, "image": picture, "adapter": folder}], model, 1024)

local_llm.adapters copies an adapter with its weights renamed, for an engine that names the
model's layers differently from the model it was trained on.

On Minerva the engine is vLLM, in its own venv (docs/minerva.md). local_llm.generation says how
the venv is found. In a pack (LOCAL_LLM_PACK_DIR set, by labbook for each job of a pack),
generate() starts no engine: one engine answers several jobs' requests together (local_llm.pack).
"""

from local_llm.generation import PACK_ENV, VENV_ENV, Replies, Reply, generate

__all__ = ["generate", "Reply", "Replies", "VENV_ENV", "PACK_ENV"]
