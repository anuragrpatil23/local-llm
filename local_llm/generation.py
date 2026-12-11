"""generate(): replies to a list of prompts, from whichever engine this machine runs.

The only engine built so far is vLLM, for Minerva's GPUs. An MLX engine for the Mac can be
added later as another backend name; nothing here assumes there is only one.

vLLM needs its own torch, which may not be the torch the caller's venv has (introspection pins
torch 2.14.1 on Python 3.10; vLLM 0.35.0 pins torch 2.14.0 and needs Python 3.11 or newer). So
vLLM can live in a venv of its own, the generation venv, built by
scripts/minerva/build-vllm-venv.sh. Where it runs:

    LOCAL_LLM_VLLM_VENV set       the generation venv's Python runs vllm_engine.py on the
                                  request, as a child process (unless this Python is that venv's)
    not set, vLLM importable here in this process
    neither                       an error that says to set LOCAL_LLM_VLLM_VENV

With chunk_size, the child writes each chunk's replies to a file of its own as it finishes, and
this side, looking every POLL_SECONDS, hands each one to on_chunk in order while the rest are
made. A job stopped part way has then written down every chunk that finished.

The child gets the caller's environment (the GPU, HF_HUB_OFFLINE and the rest) without
PYTHONPATH and PYTHONHOME, which would put the caller's packages ahead of the venv's, and with
the library folder of the Python the venv was built from (recorded by the build script in
local-llm-venv.json) at the front of LD_LIBRARY_PATH, since that Python needs its libpython.
"""

import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time

from local_llm import vllm_engine

BACKENDS = ("vllm",)
VENV_ENV = "LOCAL_LLM_VLLM_VENV"
# written into the venv by scripts/minerva/build-vllm-venv.sh
VENV_RECORD = "local-llm-venv.json"
# how often the caller looks for the generation venv's finished chunks
POLL_SECONDS = 2.0


@dataclasses.dataclass
class Reply:
    """One reply.

    Attributes:
        text: the reply's text, special tokens left out.
        token_ids: the tokens generated, ending with the token that stopped the reply when a
            token did.
        finish_reason: "stop" (the reply ended) or "length" (it reached max_tokens).
        stop_reason: the stop token's id when one of stop_token_ids ended it, else None.
    """

    text: str
    token_ids: list
    finish_reason: str
    stop_reason: object = None


class Replies(list):
    """The replies, in the prompts' order, with what made them.

    Attributes:
        engine: {"name", "version"}, as run.json records it, e.g. {"name": "vllm",
            "version": "0.35.0"}; None when there were no prompts.
        engine_args: the arguments the engine was started with (max_model_len among them).
        adapter_checks: {adapter folder: {"prompts", "largest_difference"}}, what the check
            that each adapter changed the model found (vllm_engine.check_adapters); {} without
            adapters.
        start: the index of the first of these replies' prompts: 0 for the whole list, the
            chunk's start for a chunk handed to on_chunk.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self, replies, engine=None, engine_args=None, adapter_checks=None, start=0
    ):
        super().__init__(replies)
        self.engine = engine
        self.engine_args = engine_args or {}
        self.adapter_checks = adapter_checks or {}
        self.start = start


def as_prompt(prompt):
    """A prompt as the engines take it: {"prompt": text, "image": PIL image or None,
    "adapter": folder or None}."""
    if isinstance(prompt, str):
        return {"prompt": prompt, "image": None, "adapter": None}
    unknown = set(prompt) - {"prompt", "image", "adapter"}
    if unknown or not isinstance(prompt.get("prompt"), str):
        raise ValueError(
            "a prompt is text, or a dict of prompt, image and adapter; "
            f"got keys {sorted(prompt)}"
        )
    adapter = prompt.get("adapter") or None
    if adapter is not None:
        adapter = os.path.abspath(adapter)
        if not os.path.isfile(os.path.join(adapter, "adapter_config.json")):
            raise ValueError(f"the adapter {adapter} has no adapter_config.json")
    return {"prompt": prompt["prompt"], "image": prompt.get("image"), "adapter": adapter}


def generate(
    prompts,
    model,
    max_tokens,
    temperature=0.0,
    *,
    revision=None,
    stop_token_ids=None,
    seed=0,
    engine_args=None,
    backend="vllm",
    chunk_size=None,
    on_chunk=None,
):  # pylint: disable=too-many-arguments,too-many-locals
    """Generate a reply to every prompt with one engine, and give them back in order.

    Args:
        prompts: each the prompt's text, with the chat template already applied, or a dict
            {"prompt": text, "image": PIL image, "adapter": folder}, for a prompt with one
            picture, or one asked with a LoRA adapter (vllm_engine says what the folder must
            hold), or both. Prompts with different adapters, and without one, can be mixed.
        model: the model's folder or Hugging Face name.
        max_tokens: the most tokens any reply may have.
        temperature: 0 (the default) is greedy.
        revision: the Hugging Face revision, or None (a folder needs none).
        stop_token_ids: tokens that end a reply besides the model's own end token.
        seed: the engine's seed.
        engine_args: more keyword arguments for the engine (vllm.LLM).
        backend: "vllm", the only one built.
        chunk_size: None (the default) gives the engine every prompt in one call. A number
            gives it that many at a time, each chunk one call on the same engine, so finished
            replies come back while the rest are made (a few hundred keeps the GPU busy).
        on_chunk: called with each chunk's Replies (its .start says where it begins) as soon
            as the chunk finishes, in order, so the caller can write them down and a job
            stopped part way keeps them. None to wait for the end.

    Returns:
        Replies: a list of Reply, one per prompt in order, with .engine saying which engine
        and version made them.
    """
    if backend not in BACKENDS:
        raise ValueError(f"backend {backend!r} isn't built; there is {', '.join(BACKENDS)}")
    prompts = [as_prompt(p) for p in prompts]
    if not prompts:
        return Replies([])
    settings = {
        "model": model,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "revision": revision,
        "stop_token_ids": list(stop_token_ids) if stop_token_ids else None,
        "seed": seed,
        "engine_args_given": engine_args,
    }
    found = []
    info = {}

    def take(first, rows, used):
        """Keep a finished chunk, and hand it to on_chunk."""
        if first != len(found):
            raise RuntimeError(f"a chunk starting at {first} came after {len(found)} replies")
        info.update(used)
        done = Replies([Reply(**row) for row in rows], *engine_fields(used), start=first)
        found.extend(done)
        if on_chunk is not None:
            on_chunk(done)

    venv = os.environ.get(VENV_ENV, "")
    if venv and not same_venv(venv):
        run_in_venv(venv, prompts, settings, chunk_size, take)
    elif importlib.util.find_spec("vllm") is not None:
        vllm_engine.run(prompts, chunk_size=chunk_size, on_chunk=take, **settings)
    else:
        raise RuntimeError(
            f"vLLM isn't installed in this Python; set {VENV_ENV} to the generation venv "
            "(scripts/minerva/build-vllm-venv.sh builds it)"
        )
    if len(found) != len(prompts):
        raise RuntimeError(f"{len(prompts)} prompts but {len(found)} replies")
    return Replies(found, *engine_fields(info))


def engine_fields(info):
    """(engine, engine_args, adapter_checks) from the engine's info."""
    return info.get("engine"), info.get("args"), info.get("adapter_checks")


def same_venv(venv):
    """Whether this Python is the one in venv."""
    return os.path.realpath(sys.prefix) == os.path.realpath(venv)


def child_env(venv):
    """The environment for the generation venv's Python (see the module's docstring)."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env["VIRTUAL_ENV"] = venv
    env["PATH"] = os.path.join(venv, "bin") + os.pathsep + env.get("PATH", "")
    record = os.path.join(venv, VENV_RECORD)
    if os.path.exists(record):
        with open(record, encoding="utf-8") as f:
            libdir = json.load(f).get("libdir")
        if libdir:
            before = env.get("LD_LIBRARY_PATH")
            env["LD_LIBRARY_PATH"] = libdir + (os.pathsep + before if before else "")
    return env


def write_request(folder, prompts, settings, chunk_size=None):
    """Write request.json, with each picture as a PNG in images/ (lossless, so the same pixels)."""
    os.makedirs(os.path.join(folder, "images"))
    listed = []
    for i, p in enumerate(prompts):
        name = None
        if p["image"] is not None:
            name = os.path.join("images", f"{i}.png")
            p["image"].save(os.path.join(folder, name), format="PNG")
        listed.append({"prompt": p["prompt"], "image": name, "adapter": p["adapter"]})
    request = {"prompts": listed, "settings": settings, "chunk_size": chunk_size}
    with open(os.path.join(folder, vllm_engine.REQUEST), "w", encoding="utf-8") as f:
        json.dump(request, f)


def read_finished_chunks(folder, starts, delivered, take):
    """Hand over, in order, every chunk the child has finished since the last look; give how
    many have been handed over in all."""
    while delivered < len(starts):
        path = vllm_engine.chunk_file(folder, starts[delivered])
        if not os.path.exists(path):
            break
        with open(os.path.join(folder, vllm_engine.ENGINE), encoding="utf-8") as f:
            used = json.load(f)
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        take(starts[delivered], rows, used)
        delivered += 1
    return delivered


def run_in_venv(venv, prompts, settings, chunk_size, take):
    """Run vllm_engine.py in the generation venv on the prompts, handing each finished chunk
    to take(start, replies, engine info) while it runs."""
    python = os.path.join(venv, "bin", "python")
    if not os.path.exists(python):
        raise RuntimeError(f"{VENV_ENV}={venv} has no bin/python")
    starts, _ = vllm_engine.chunk_starts(len(prompts), chunk_size)
    with tempfile.TemporaryDirectory(prefix="local-llm-") as folder:
        write_request(folder, prompts, settings, chunk_size)
        with subprocess.Popen([python, vllm_engine.__file__, folder], env=child_env(venv)) as child:
            delivered = 0
            try:
                while child.poll() is None:
                    delivered = read_finished_chunks(folder, starts, delivered, take)
                    time.sleep(POLL_SECONDS)
            finally:
                if child.poll() is None:  # stopped from here (an error in take, a signal)
                    child.kill()
                    child.wait()
            delivered = read_finished_chunks(folder, starts, delivered, take)
        if child.returncode != 0:
            raise RuntimeError(
                f"vLLM in {venv} stopped with exit status {child.returncode} after "
                f"{delivered} of {len(starts)} chunks"
            )
