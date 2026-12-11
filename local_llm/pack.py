"""A pack: one engine, started once, answers the requests of several jobs.

Starting vLLM takes about five minutes, and one job's prompts may take only three to generate,
so a job alone leaves the GPU idle most of its time. A pack runs several jobs in one scheduler
job (labbook's queue chooses them and labbook.packrun runs them). Each job runs as its own
process, as it would alone, and calls generate() as usual. With LOCAL_LLM_PACK_DIR set,
generate() starts no engine: it hands its request in to a folder of its own and waits
(generation.run_in_pack). Once every job has handed one in, labbook.packrun runs this server on
those folders:

    python -m local_llm.pack [--summary FILE] <request folder> ...

It reads every request, puts all their prompts in one list, job after job, and gives the list to
one engine, in chunks, as generate() would. Each prompt keeps its own job's reply limit,
temperature and stop tokens (vllm_engine.PROMPT_SAMPLING). As each chunk finishes, every reply is
sent back to the request it came from: a request's chunk file is written as soon as all of its
replies are in, at the request's own chunk_size, exactly as the generation venv writes them, so
the job reads them back the usual way. The jobs come one after another in the list, so they
finish one after another too: a pack stopped part way has its first jobs whole.

What can share an engine: the same model, revision, seed and engine arguments. Requests that
differ in any of these are answered one group after another, each group by an engine of its own.
Adapters may differ: two requests that name copies of the same adapter (the same bytes, in
different folders) share one LoRA slot, and its check is reported to each of them under its own
folder's name.

When every chunk of a request is written, DONE is written into its folder. When the engine stops,
every request of its group still waiting gets FAILED, holding why, and the server goes on with
the next group; it exits 1 if any group failed. --summary writes, as JSON, what it did: for each
group its prompts, requests, the seconds until the engine was ready and until the last chunk.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

from local_llm import generation, vllm_engine

SHARED_SETTINGS = ("model", "revision", "seed", "engine_args_given")


def read_handed_in(folder):
    """A request handed in to the pack, its pictures left on disk: {"folder", "prompts",
    "settings", "chunk_size"}, each picture's path made absolute."""
    with open(os.path.join(folder, vllm_engine.REQUEST), encoding="utf-8") as f:
        request = json.load(f)
    for p in request["prompts"]:
        if p.get("image"):
            p["image"] = os.path.join(folder, p["image"])
    return {"folder": folder, **request}


def adapter_signature(folder):
    """What makes two adapter folders the same adapter: the sha256 of its files' bytes."""
    digest = hashlib.sha256()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            continue
        digest.update(name.encode())
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(8 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def same_adapters(requests):
    """{adapter folder: the folder used for it}: copies of one adapter map to the first seen."""
    first, used = {}, {}
    for request in requests:
        for p in request["prompts"]:
            folder = p.get("adapter")
            if folder and folder not in used:
                used[folder] = first.setdefault(adapter_signature(folder), folder)
    return used


def groups_of(requests):
    """The requests in groups that can share an engine, in the order they were given."""
    groups = {}
    for request in requests:
        key = json.dumps([request["settings"].get(k) for k in SHARED_SETTINGS], sort_keys=True)
        groups.setdefault(key, []).append(request)
    return list(groups.values())


def combined(requests, adapters):
    """One list of every request's prompts, each with its own sampling settings, and the
    settings and chunk size of the engine that answers them all."""
    prompts = []
    for request in requests:
        own = request["settings"]
        for p in request["prompts"]:
            prompts.append(
                {
                    "prompt": p["prompt"],
                    "image": p.get("image"),
                    "adapter": adapters.get(p.get("adapter")),
                    "max_tokens": own["max_tokens"],
                    "temperature": own["temperature"],
                    "stop_token_ids": own.get("stop_token_ids"),
                }
            )
    first = requests[0]["settings"]
    settings = {k: first.get(k) for k in SHARED_SETTINGS}
    settings.update(
        max_tokens=max(r["settings"]["max_tokens"] for r in requests),
        temperature=first["temperature"],
        stop_token_ids=None,
    )
    sizes = [r.get("chunk_size") for r in requests if r.get("chunk_size")]
    return prompts, settings, (min(sizes) if sizes else None)


class Sender:
    """Sends the engine's replies back to the requests they came from, a chunk file at a time."""

    def __init__(self, requests, adapters):
        self.requests = requests
        self.adapters = adapters
        self.owner = []  # for each prompt of the combined list: (its request, its index there)
        for n, request in enumerate(requests):
            self.owner += [(n, i) for i in range(len(request["prompts"]))]
        self.found = [[] for _ in requests]
        self.written = [0 for _ in requests]  # chunk files written, for each request
        self.starts = [
            vllm_engine.chunk_starts(len(r["prompts"]), r.get("chunk_size"))[0] for r in requests
        ]
        self.info = None

    def engine_info(self, n, info):
        """The engine's info as request n sees it: adapter checks under its own folders."""
        checks = info.get("adapter_checks") or {}
        mine = {}
        for p in self.requests[n]["prompts"]:
            used = self.adapters.get(p.get("adapter"))
            if used in checks:
                mine[p["adapter"]] = checks[used]
        return dict(info, adapter_checks=mine)

    def take(self, first, rows, info):
        """Keep a finished chunk's replies, and write every request chunk now whole."""
        self.info = info
        for (n, _), row in zip(self.owner[first:], rows):
            self.found[n].append(row)
        for n, request in enumerate(self.requests):
            self.write_ready(n, request)

    def write_ready(self, n, request):
        """Write request n's chunk files whose replies are all in; DONE after its last."""
        folder, starts = request["folder"], self.starts[n]
        while self.written[n] < len(starts):
            start = starts[self.written[n]]
            end = starts[self.written[n] + 1] if self.written[n] + 1 < len(starts) else None
            end = len(request["prompts"]) if end is None else end
            if len(self.found[n]) < end:
                return
            if self.written[n] == 0:
                engine_path = os.path.join(folder, vllm_engine.ENGINE)
                vllm_engine.write_whole(engine_path, json.dumps(self.engine_info(n, self.info)))
            os.makedirs(os.path.join(folder, vllm_engine.CHUNKS), exist_ok=True)
            text = "".join(json.dumps(r) + "\n" for r in self.found[n][start:end])
            vllm_engine.write_whole(vllm_engine.chunk_file(folder, start), text)
            self.written[n] += 1
        mark(folder, generation.DONE, "")

    def fail(self, why):
        """Mark every request not yet done as failed, with why."""
        for request in self.requests:
            if not os.path.exists(os.path.join(request["folder"], generation.DONE)):
                mark(request["folder"], generation.FAILED, why)


def mark(folder, name, text):
    """Write DONE or FAILED into a request's folder (whole, so it is never seen half written)."""
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        vllm_engine.write_whole(path, text + "\n")


def answer(requests, started):
    """Answer one group of requests with one engine; give what it did, for the summary."""
    adapters = same_adapters(requests)
    prompts, settings, chunk_size = combined(requests, adapters)
    sender = Sender(requests, adapters)
    did = {
        "model": settings["model"],
        "requests": len(requests),
        "prompts": len(prompts),
        "chunk_size": chunk_size,
        "engine_ready_seconds": None,
        "finished_seconds": None,
        "error": None,
    }

    def ready(_info):
        did["engine_ready_seconds"] = round(time.time() - started)

    venv = os.environ.get(generation.VENV_ENV, "")
    try:
        if venv and not generation.same_venv(venv):
            # the pictures stay on disk: the venv's engine reads them from their paths
            generation.run_in_venv(venv, prompts, settings, chunk_size, sender.take, ready)
        elif importlib.util.find_spec("vllm") is not None:
            loaded = [dict(p, image=load_image(p["image"])) for p in prompts]
            llm, sampling, lora, info = vllm_engine.start(loaded, **settings)
            ready(info)
            for first, done in vllm_engine.chunks(llm, loaded, sampling, lora, chunk_size):
                sender.take(first, done, info)
        else:
            raise RuntimeError(
                f"vLLM isn't installed in this Python; set {generation.VENV_ENV} to the "
                "generation venv"
            )
    except Exception as error:  # pylint: disable=broad-except
        did["error"] = f"{type(error).__name__}: {error}"
        sender.fail(did["error"])
    did["finished_seconds"] = round(time.time() - started)
    sender.fail("the engine ended without answering it")  # only one left undone
    return did


def load_image(path):
    """A picture from its file, or None."""
    if not path:
        return None
    from PIL import Image  # pylint: disable=import-outside-toplevel

    with Image.open(path) as opened:
        return opened.copy()


def serve(folders, summary=None):
    """Answer every request handed in to these folders; give True when all were answered."""
    started = time.time()
    requests = [read_handed_in(folder) for folder in folders]
    did = [answer(group, started) for group in groups_of(requests)]
    if summary:
        vllm_engine.write_whole(summary, json.dumps({"groups": did}, indent=1) + "\n")
    print(json.dumps({"pack": did}), flush=True)
    return not any(d["error"] for d in did)


def main(args):
    """Run "python -m local_llm.pack"."""
    parser = argparse.ArgumentParser(prog="python -m local_llm.pack")
    parser.add_argument("--summary", help="write what was done here, as JSON")
    parser.add_argument("folders", nargs="+", help="the request folders handed in")
    opts = parser.parse_args(args)
    sys.exit(0 if serve(opts.folders, opts.summary) else 1)


if __name__ == "__main__":
    main(sys.argv[1:])
