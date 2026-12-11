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

from local_llm import vllm_engine

BACKENDS = ("vllm",)
VENV_ENV = "LOCAL_LLM_VLLM_VENV"
# written into the venv by scripts/minerva/build-vllm-venv.sh
VENV_RECORD = "local-llm-venv.json"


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
    """

    def __init__(self, replies, engine=None, engine_args=None):
        super().__init__(replies)
        self.engine = engine
        self.engine_args = engine_args or {}


def as_prompt(prompt):
    """A prompt as the engines take it: {"prompt": text, "image": PIL image or None}."""
    if isinstance(prompt, str):
        return {"prompt": prompt, "image": None}
    unknown = set(prompt) - {"prompt", "image"}
    if unknown or not isinstance(prompt.get("prompt"), str):
        raise ValueError(
            f"a prompt is text, or a dict of prompt and image; got keys {sorted(prompt)}"
        )
    return {"prompt": prompt["prompt"], "image": prompt.get("image")}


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
):  # pylint: disable=too-many-arguments
    """Generate a reply to every prompt, all in one go, and give them back in order.

    Args:
        prompts: each the prompt's text, with the chat template already applied, or a dict
            {"prompt": text, "image": PIL image}, for a prompt with one picture.
        model: the model's folder or Hugging Face name.
        max_tokens: the most tokens any reply may have.
        temperature: 0 (the default) is greedy.
        revision: the Hugging Face revision, or None (a folder needs none).
        stop_token_ids: tokens that end a reply besides the model's own end token.
        seed: the engine's seed.
        engine_args: more keyword arguments for the engine (vllm.LLM).
        backend: "vllm", the only one built.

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
    venv = os.environ.get(VENV_ENV, "")
    if venv and not same_venv(venv):
        rows, used, args = run_in_venv(venv, prompts, settings)
    elif importlib.util.find_spec("vllm") is not None:
        rows, used, args = vllm_engine.run(prompts, **settings)
    else:
        raise RuntimeError(
            f"vLLM isn't installed in this Python; set {VENV_ENV} to the generation venv "
            "(scripts/minerva/build-vllm-venv.sh builds it)"
        )
    if len(rows) != len(prompts):
        raise RuntimeError(f"{len(prompts)} prompts but {len(rows)} replies")
    return Replies([Reply(**row) for row in rows], used, args)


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


def write_request(folder, prompts, settings):
    """Write request.json, with each picture as a PNG in images/ (lossless, so the same pixels)."""
    os.makedirs(os.path.join(folder, "images"))
    listed = []
    for i, p in enumerate(prompts):
        name = None
        if p["image"] is not None:
            name = os.path.join("images", f"{i}.png")
            p["image"].save(os.path.join(folder, name), format="PNG")
        listed.append({"prompt": p["prompt"], "image": name})
    with open(os.path.join(folder, vllm_engine.REQUEST), "w", encoding="utf-8") as f:
        json.dump({"prompts": listed, "settings": settings}, f)


def run_in_venv(venv, prompts, settings):
    """Run vllm_engine.py in the generation venv on the prompts; (replies, engine, args)."""
    python = os.path.join(venv, "bin", "python")
    if not os.path.exists(python):
        raise RuntimeError(f"{VENV_ENV}={venv} has no bin/python")
    with tempfile.TemporaryDirectory(prefix="local-llm-") as folder:
        write_request(folder, prompts, settings)
        done = subprocess.run(
            [python, vllm_engine.__file__, folder], env=child_env(venv), check=False
        )
        if done.returncode != 0:
            raise RuntimeError(f"vLLM in {venv} stopped with exit status {done.returncode}")
        with open(os.path.join(folder, vllm_engine.REPLIES), encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        with open(os.path.join(folder, vllm_engine.ENGINE), encoding="utf-8") as f:
            found = json.load(f)
    return rows, found["engine"], found["args"]
