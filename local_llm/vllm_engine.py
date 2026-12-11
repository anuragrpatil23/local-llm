"""Generation with vLLM's offline API: one engine, and one generate call for every prompt.

vLLM schedules the whole prompt list itself (continuous batching): a reply that ends frees its
place at once for the next prompt, so a long reply never holds up a batch of short ones. That is
why the caller hands over every prompt at once and nothing here splits them into batches.

This file runs in one of two ways:

- imported, in a Python that has vLLM: local_llm.generate calls run() directly;
- as a script, by the Python of the generation venv, when the caller's own venv has no vLLM:

      <venv>/bin/python vllm_engine.py <request folder>

  It reads request.json (and the pictures in images/), and writes replies.jsonl, one line per
  prompt in order, and engine.json. As a script it runs without the rest of local_llm, so it
  imports only the standard library, vLLM, and what vLLM itself installs (transformers, PIL).
"""

import json
import os
import sys

REQUEST = "request.json"
REPLIES = "replies.jsonl"
ENGINE = "engine.json"
# extra keyword arguments for vllm.LLM, as a JSON object (a trial can tune the engine with no
# code change, e.g. {"max_cudagraph_capture_size": 256}); arguments given in code win over these
EXTRA_ARGS_ENV = "LOCAL_LLM_VLLM_ARGS"


def engine():
    """Name the engine and its version, as run.json records them."""
    import vllm  # pylint: disable=import-outside-toplevel

    return {"name": "vllm", "version": vllm.__version__}


def prompt_lengths(prompts, model, revision=None):
    """Count each prompt's tokens as the model will see them, a picture's tokens included.

    Args:
        prompts: dicts with "prompt" (the text, chat template already applied) and "image" (a
            PIL image or None).
        model: the model's folder or Hugging Face name.
        revision: the Hugging Face revision, or None.

    Returns:
        A list of token counts, one per prompt.
    """
    # pylint: disable-next=import-outside-toplevel
    from transformers import AutoProcessor, AutoTokenizer

    named = {"revision": revision} if revision else {}
    if any(p["image"] is not None for p in prompts):
        processor = AutoProcessor.from_pretrained(model, **named)
        lengths = []
        for p in prompts:
            images = None if p["image"] is None else [p["image"]]
            lengths.append(len(processor(text=[p["prompt"]], images=images)["input_ids"][0]))
        return lengths
    tokenizer = AutoTokenizer.from_pretrained(model, **named)
    return [len(tokenizer(p["prompt"])["input_ids"]) for p in prompts]


def extra_args():
    """The engine arguments in LOCAL_LLM_VLLM_ARGS, or {}."""
    text = os.environ.get(EXTRA_ARGS_ENV, "").strip()
    if not text:
        return {}
    found = json.loads(text)
    if not isinstance(found, dict):
        raise ValueError(f"{EXTRA_ARGS_ENV} must be a JSON object, not {text!r}")
    return found


def engine_args(
    prompts, model, max_tokens, *, revision=None, seed=0, given=None
):  # pylint: disable=too-many-arguments
    """The keyword arguments for vllm.LLM.

    max_model_len is the longest prompt plus max_tokens: room for every reply to reach its limit,
    and no more, so the rest of the GPU's memory goes to holding many replies at once.
    """
    has_images = any(p["image"] is not None for p in prompts)
    args = {
        "model": model,
        "dtype": "bfloat16",
        "seed": seed,
        "max_model_len": max(prompt_lengths(prompts, model, revision)) + max_tokens,
        # no pictures: vLLM then reserves no memory for the vision encoder's inputs
        "limit_mm_per_prompt": {"image": 1 if has_images else 0},
    }
    if revision:
        args["revision"] = revision
    args.update(extra_args())
    args.update(given or {})
    return args


def vllm_input(prompt):
    """One prompt as vLLM takes it: the text, and its picture when it has one."""
    if prompt["image"] is None:
        return {"prompt": prompt["prompt"]}
    return {"prompt": prompt["prompt"], "multi_modal_data": {"image": prompt["image"]}}


def reply_of(output):
    """One reply as local_llm gives it back.

    token_ids end with the token that stopped the reply, when a token did (the end-of-turn
    token, or one of stop_token_ids), as transformers' generate keeps it.
    """
    done = output.outputs[0]
    token_ids = list(done.token_ids)
    stopped_by = done.stop_reason
    if done.finish_reason == "stop" and isinstance(stopped_by, int):
        if not token_ids or token_ids[-1] != stopped_by:
            token_ids.append(stopped_by)
    return {
        "text": done.text,
        "token_ids": token_ids,
        "finish_reason": done.finish_reason,
        "stop_reason": stopped_by,
    }


def run(
    prompts,
    model,
    max_tokens,
    temperature=0.0,
    *,
    revision=None,
    stop_token_ids=None,
    seed=0,
    engine_args_given=None,
):  # pylint: disable=too-many-arguments
    """Generate a reply to every prompt with one engine and one generate call.

    Args:
        prompts: dicts with "prompt" and "image" (see prompt_lengths).
        model: the model's folder or Hugging Face name.
        max_tokens: the most tokens any reply may have.
        temperature: 0 is greedy.
        revision: the Hugging Face revision, or None (a folder needs none).
        stop_token_ids: tokens that end a reply besides the model's own end token.
        seed: the engine's seed.
        engine_args_given: more keyword arguments for vllm.LLM.

    Returns:
        (replies, engine, args): the replies as reply_of gives them, in the prompts' order; the
        engine's name and version; and the arguments vllm.LLM was given.
    """
    # pylint: disable-next=import-outside-toplevel
    from vllm import LLM, SamplingParams

    args = engine_args(
        prompts, model, max_tokens, revision=revision, seed=seed, given=engine_args_given
    )
    llm = LLM(**args)
    params = SamplingParams(
        temperature=temperature,
        max_tokens=max_tokens,
        stop_token_ids=list(stop_token_ids) if stop_token_ids else None,
        seed=seed,
    )
    outputs = llm.generate([vllm_input(p) for p in prompts], params)
    return [reply_of(o) for o in outputs], engine(), args


def read_request(folder):
    """Read request.json and its pictures: (prompts, settings)."""
    with open(os.path.join(folder, REQUEST), encoding="utf-8") as f:
        request = json.load(f)
    prompts = []
    for p in request["prompts"]:
        image = None
        if p.get("image"):
            from PIL import Image  # pylint: disable=import-outside-toplevel

            with Image.open(os.path.join(folder, p["image"])) as opened:
                image = opened.copy()
        prompts.append({"prompt": p["prompt"], "image": image})
    return prompts, request["settings"]


def main(folder):
    """Answer the request in folder: write replies.jsonl and engine.json beside it."""
    prompts, settings = read_request(folder)
    replies, used, args = run(prompts, **settings)
    with open(os.path.join(folder, REPLIES), "w", encoding="utf-8") as f:
        for reply in replies:
            f.write(json.dumps(reply) + "\n")
    with open(os.path.join(folder, ENGINE), "w", encoding="utf-8") as f:
        json.dump({"engine": used, "args": args}, f)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python vllm_engine.py <request folder>")
    main(sys.argv[1])
