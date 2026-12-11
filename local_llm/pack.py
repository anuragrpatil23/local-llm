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

The adapter check (vllm_engine's module docstring) runs alongside generating: its probes go into
the engine's stream first and the prompts right behind them, so generating starts as soon as the
engine has the prompts. A pack asks the engine to keep going when an adapter fails the check
(keep_going): its prompts are stopped, every request that names it gets FAILED, holding the
check's message (so the job that handed it in ends with that error, and labbook puts its cells
back to waiting), and every other request is answered as usual.

The early form, "python -m local_llm.pack --early PLAN --round FILE [--summary FILE]", starts the
engine before the requests exist, while the jobs build their prompts, from what is known then
(the model and the adapters the jobs' settings name: Early), and answers the requests once
labbook.packrun lists them in FILE (serve_early; docs/minerva.md, "Starting the engine while the
jobs build their prompts").

When every chunk of a request is written, DONE is written into its folder. When the engine stops,
every request of its group still waiting gets FAILED, holding why, and the server goes on with
the next group; it exits 1 if any group failed (a failed adapter fails its own requests, not the
group). --summary writes, as JSON, what it did: for each group its prompts, requests, what the
adapter check found (adapter_checks, {folder: {"prompts", "largest_difference"}}, under the
folders the engine knew them by), the adapters that failed it (failed_adapters), and when things
happened, in seconds since the server started: engine_ready_seconds and
generating_began_seconds (the same: the adapter probes and the first batch of prompts are in,
and generating begins), all_prompts_added_seconds (the last prompt is in the engine),
adapters_checked_seconds, first_reply_seconds (the first whole reply; vLLM gives none back
sooner), first_chunk_seconds and finished_seconds; and how long things took:
reading_prompts_seconds, reading the prompts in where the engine runs (every picture too, except
for an early engine, which reads each picture as its prompt is added: vllm_engine.early),
adding_prompts_seconds, adding them all to the engine (those pictures included), and for an
early engine writing_request_seconds, how long this side took to write them for it. Without an
early engine the pictures are all read before the engine starts, since its max_model_len is
worked out from every prompt's length, picture included (vllm_engine.engine_args).
"""

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

from local_llm import generation, vllm_engine

SHARED_SETTINGS = ("model", "revision", "seed", "engine_args_given")
# the early engine's max_model_len: at most this (and at most the model's own context length)
MAX_LEN_ENV = "LOCAL_LLM_PACK_MAX_MODEL_LEN"
MAX_LEN = 32768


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


class Sender:  # pylint: disable=too-many-instance-attributes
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
        self.failed = set()  # the requests marked FAILED because an adapter failed its check
        self.failed_adapters = []  # the adapter folders (as the engine knew them) that failed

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
        """Keep a finished chunk's replies, and write every request chunk now whole. A request
        that names an adapter that failed its check, or has a reply {"failed": why}, is marked
        FAILED instead, and nothing more is written for it."""
        self.info = info
        self.fail_adapters(info)
        for (n, _), row in zip(self.owner[first:], rows):
            if "failed" in row:
                self.fail_request(n, row["failed"])
            self.found[n].append(row)
        for n, request in enumerate(self.requests):
            self.write_ready(n, request)

    def fail_adapters(self, info):
        """Mark FAILED every request naming an adapter whose check, in info, fell short."""
        checks = info.get("adapter_checks") or {}
        for used, check in checks.items():
            if check["largest_difference"] >= vllm_engine.ADAPTER_MIN_DIFFERENCE:
                continue
            if used not in self.failed_adapters:
                self.failed_adapters.append(used)
            for n, request in enumerate(self.requests):
                for p in request["prompts"]:
                    if p.get("adapter") and self.adapters.get(p["adapter"]) == used:
                        why = vllm_engine.adapter_failure(
                            p["adapter"], check["prompts"], check["largest_difference"]
                        )
                        self.fail_request(n, why)
                        break

    def fail_request(self, n, why):
        """Mark request n FAILED, with why, and write nothing more for it."""
        if n not in self.failed:
            self.failed.add(n)
            mark(self.requests[n]["folder"], generation.FAILED, why)

    def write_ready(self, n, request):
        """Write request n's chunk files whose replies are all in; DONE after its last."""
        if n in self.failed:
            return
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


def answer(requests, started, early=None):  # pylint: disable=too-many-locals
    """Answer one group of requests with one engine (the early one, when given: it fits them);
    give what it did, for the summary."""
    adapters = same_adapters(requests)
    prompts, settings, chunk_size = combined(requests, adapters)
    sender = Sender(requests, adapters)
    did = {
        "model": settings["model"],
        "requests": len(requests),
        "prompts": len(prompts),
        "chunk_size": chunk_size,
        "reading_prompts_seconds": None,
        "adding_prompts_seconds": None,
        "engine_ready_seconds": None,
        "generating_began_seconds": None,
        "all_prompts_added_seconds": None,
        "adapters_checked_seconds": None,
        "first_reply_seconds": None,
        "first_chunk_seconds": None,
        "finished_seconds": None,
        "adapter_checks": None,
        "failed_adapters": [],
        "error": None,
        "early": early is not None,
    }
    seen = {}  # the engine's info as it first reported it

    def ready(info):
        did["engine_ready_seconds"] = round(time.time() - started)
        seen.update(info)

    def take(first, rows, info):
        if did["first_chunk_seconds"] is None:
            did["first_chunk_seconds"] = round(time.time() - started)
        sender.take(first, rows, info)

    venv = os.environ.get(generation.VENV_ENV, "")
    try:
        if early is not None:
            early.answer(prompts, settings, chunk_size, take, ready)
            did["writing_request_seconds"] = early.writing_request_seconds
        elif venv and not generation.same_venv(venv):
            # the pictures stay on disk: the venv's engine reads them from their paths
            generation.run_in_venv(
                venv, prompts, settings, chunk_size, take, ready, keep_going=True
            )
        elif importlib.util.find_spec("vllm") is not None:
            began = time.time()
            loaded = [dict(p, image=load_image(p["image"])) for p in prompts]
            reading = round(time.time() - began, 1)
            llm, sampling, lora, info = vllm_engine.start(loaded, **settings)
            info["times"]["reading_prompts_seconds"] = reading
            for first, done in vllm_engine.chunks(
                llm,
                loaded,
                sampling,
                lora,
                chunk_size,
                info=info,
                keep_going=True,
                on_began=lambda: ready(info),
            ):
                take(first, done, info)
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
    last = sender.info or {}  # the engine's info as of its last chunk
    times = dict(seen.get("times") or {}, **(last.get("times") or {}))
    for name in ("reading_prompts_seconds", "adding_prompts_seconds"):
        did[name] = times.get(name)
    for name, at in (
        ("generating_began", "generating_began_at"),
        ("all_prompts_added", "all_added_at"),
        ("adapters_checked", "adapters_checked_at"),
        ("first_reply", "first_reply_at"),
    ):
        if times.get(at) is not None:
            did[f"{name}_seconds"] = round(times[at] - started)
    if did["generating_began_seconds"] is not None:  # the engine's own clock, not a poll's
        did["engine_ready_seconds"] = did["generating_began_seconds"]
    # the check as the engine reported it, under the folders it knew them by; until 2026-12-11
    # it reached each request's engine.json but never this summary (pack-7935b9)
    checks = last.get("adapter_checks")
    did["adapter_checks"] = checks if checks is not None else seen.get("adapter_checks")
    did["failed_adapters"] = list(sender.failed_adapters)
    return did


class Early:
    """An engine started before the jobs have handed their requests in (serve_early).

    What it is started with comes from what is known before the prompts exist: the model's
    folder, and the adapter folders the jobs' settings name (copies of one adapter, the same
    bytes, count once). Seed 0, no revision and no engine arguments in code, as generate()
    gives them by default; LOCAL_LLM_VLLM_ARGS as for any engine. Two things a cold engine works
    out from the prompts are set from the model instead: a picture per prompt is allowed when
    the model has a vision part (its config.json has vision_config), and max_model_len is the
    model's own context length, at most LOCAL_LLM_PACK_MAX_MODEL_LEN (32768). Every prompt's
    length is then checked against it as its reply comes back (vllm_engine.check_room).

    A group of requests it does not fit (fits gives why) is answered by an engine of its own,
    as without an early start, once this one is stopped.
    """

    def __init__(self, plan, work):
        self.args = early_args(plan)
        self.writing_request_seconds = None
        self.folder = tempfile.mkdtemp(prefix="local-llm-early-", dir=work)
        vllm_engine.write_whole(os.path.join(self.folder, vllm_engine.EARLY), json.dumps(self.args))
        venv = os.environ.get(generation.VENV_ENV, "")
        if venv and not generation.same_venv(venv):
            python, env = os.path.join(venv, "bin", "python"), generation.child_env(venv)
            if not os.path.exists(python):
                raise RuntimeError(f"{generation.VENV_ENV}={venv} has no bin/python")
        elif importlib.util.find_spec("vllm") is not None:
            python, env = sys.executable, None
        else:
            raise RuntimeError(f"vLLM isn't installed here and {generation.VENV_ENV} isn't set")
        self.child = subprocess.Popen(  # pylint: disable=consider-using-with
            [python, vllm_engine.__file__, "--early", self.folder], env=env
        )

    def started(self):
        """Whether the engine has loaded."""
        return os.path.exists(os.path.join(self.folder, vllm_engine.STARTED))

    def loaded_seconds(self, since):
        """How long after since the engine had loaded (STARTED's time), or None."""
        path = os.path.join(self.folder, vllm_engine.STARTED)
        return round(os.path.getmtime(path) - since) if os.path.exists(path) else None

    def alive(self):
        """Whether the engine's process is still running."""
        return self.child.poll() is None

    def fits(self, prompts, settings):
        """None when this engine can answer these prompts as an engine of their own would;
        else why not."""
        args = self.args
        if not self.alive():
            return f"the early engine had ended (exit status {self.child.returncode})"
        if os.path.realpath(str(settings["model"])) != os.path.realpath(args["model"]):
            return f"another model ({settings['model']}, the early engine has {args['model']})"
        if settings.get("revision") or settings.get("engine_args_given"):
            return "a revision or engine arguments given in code"
        if settings.get("seed") != args["seed"]:
            return f"seed {settings.get('seed')} (the early engine has {args['seed']})"
        if any(p.get("image") for p in prompts) and not args["limit_mm_per_prompt"]["image"]:
            return "pictures, and the model has no vision part in its config.json"
        longest = max(int(p.get("max_tokens") or settings["max_tokens"]) for p in prompts)
        if longest >= args["max_model_len"]:
            return f"a reply limit of {longest}, at or over max_model_len {args['max_model_len']}"
        used = vllm_engine.adapters_of(prompts)
        if len(used) > args.get("max_loras", 0):
            return f"{len(used)} adapters, room for {args.get('max_loras', 0)}"
        if used and max(vllm_engine.adapter_rank(a) for a in used) > args["max_lora_rank"]:
            return f"an adapter of a rank over {args['max_lora_rank']}"
        return None

    def answer(self, prompts, settings, chunk_size, take, on_engine):
        """Give the engine the prompts, and hand each chunk to take as it finishes; an adapter
        that fails its check fails only its own prompts (keep_going)."""
        began = time.time()
        generation.write_request(self.folder, prompts, settings, chunk_size, keep_going=True)
        self.writing_request_seconds = round(time.time() - began, 1)
        vllm_engine.write_whole(os.path.join(self.folder, vllm_engine.GO), "")
        generation.follow(
            self.child, self.folder, len(prompts), chunk_size, take, on_engine, "the early vLLM"
        )

    def stop(self):
        """Stop the engine, if it is still running, and remove its folder."""
        vllm_engine.write_whole(os.path.join(self.folder, vllm_engine.STOP), "")
        try:
            self.child.wait(30)
        except subprocess.TimeoutExpired:
            self.child.kill()
            self.child.wait()
        shutil.rmtree(self.folder, ignore_errors=True)


def model_config(model):
    """The model's config.json, or {} (a Hugging Face name, or a folder without one)."""
    path = os.path.join(model, "config.json")
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def early_args(plan):
    """The early engine's arguments for vllm.LLM, from plan {"model", "adapters"} (Early)."""
    model = plan["model"]
    config = model_config(model)
    own = (config.get("text_config") or {}).get("max_position_embeddings") or config.get(
        "max_position_embeddings"
    )
    cap = int(os.environ.get(MAX_LEN_ENV) or MAX_LEN)
    args = {
        "model": model,
        "dtype": "bfloat16",
        "seed": 0,
        "max_model_len": min(int(own), cap) if own else cap,
        "limit_mm_per_prompt": {"image": 1 if "vision_config" in config else 0},
    }
    adapters = {}
    for folder in plan.get("adapters") or []:
        if folder and os.path.isfile(os.path.join(folder, "adapter_config.json")):
            adapters.setdefault(adapter_signature(folder), folder)
    if adapters:
        args["enable_lora"] = True
        args["max_loras"] = len(adapters)
        args["max_lora_rank"] = vllm_engine.lora_rank_for(
            max(vllm_engine.adapter_rank(a) for a in adapters.values())
        )
    args.update(vllm_engine.extra_args())
    return args


def wait_for_round(path, early):
    """The request folders listed in the round file, once labbook.packrun has written it."""
    parent = os.getppid()
    seen = False
    while not os.path.exists(path):
        if os.getppid() != parent:
            return []  # the runner is gone: no round will come
        if early is not None and not seen and early.started():
            seen = True
            print(json.dumps({"early_engine_started": True}), flush=True)
        time.sleep(generation.POLL_SECONDS)
    with open(path, encoding="utf-8") as f:
        return json.load(f).get("folders") or []


def serve_early(plan_path, round_path, summary=None):
    """Start an engine now, then answer the requests listed in round_path once it is written;
    give True when all were answered.

    plan_path is JSON {"model": the model's folder, "adapters": [folders the jobs' settings
    name]}. round_path is written (whole) by labbook.packrun once every job still running has
    handed its request in: {"folders": [request folders]}, an empty list when none is coming.
    The group of requests the early engine fits is answered first, by it; it is then stopped,
    and any other group gets an engine of its own, one after another, as serve does. An early
    engine that could not start, or ended, only means the requests get an engine of their own.
    """
    started = time.time()
    with open(plan_path, encoding="utf-8") as f:
        plan = json.load(f)
    early, notes, did = None, [], []
    try:
        early = Early(plan, os.path.dirname(os.path.abspath(plan_path)))
    except Exception as error:  # pylint: disable=broad-except
        notes.append(f"no early engine: {type(error).__name__}: {error}")
    try:
        folders = wait_for_round(round_path, early)
        handed = round(time.time() - started)
        groups = groups_of([read_handed_in(folder) for folder in folders])
        if early is not None:
            for group in list(groups):
                prompts, settings, _ = combined(group, same_adapters(group))
                why = early.fits(prompts, settings)
                if why is None:
                    groups.remove(group)
                    did.append(answer(group, started, early))
                    did[0]["early_engine_loaded_seconds"] = early.loaded_seconds(started)
                    break
                notes.append(f"not used for the requests on {settings['model']}: {why}")
    finally:
        if early is not None:
            early.stop()
    did += [answer(group, started) for group in groups]
    for d in did:
        d["requests_seconds"] = handed
    result = {"groups": did, "early": {"used": bool(did) and did[0]["early"], "notes": notes}}
    if summary:
        vllm_engine.write_whole(summary, json.dumps(result, indent=1) + "\n")
    print(json.dumps({"pack": did, "early": result["early"]}), flush=True)
    return not any(d["error"] for d in did)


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
    parser.add_argument(
        "--early", help="start an engine now, from this plan (JSON: model, adapters)"
    )
    parser.add_argument(
        "--round", help="with --early: the file listing the request folders, once written"
    )
    parser.add_argument("folders", nargs="*", help="the request folders handed in")
    opts = parser.parse_args(args)
    if opts.early:
        if not opts.round or opts.folders:
            parser.error("--early takes --round and no folders")
        sys.exit(0 if serve_early(opts.early, opts.round, opts.summary) else 1)
    if not opts.folders:
        parser.error("no request folders given")
    sys.exit(0 if serve(opts.folders, opts.summary) else 1)


if __name__ == "__main__":
    main(sys.argv[1:])
