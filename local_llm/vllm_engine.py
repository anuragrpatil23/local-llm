"""Generation with vLLM's offline API: one engine, loaded once, for every prompt.

vLLM schedules a whole prompt list itself (continuous batching): a reply that ends frees its
place at once for the next prompt, so a long reply never holds up a batch of short ones. That is
why the caller hands over every prompt at once and nothing here splits them into small batches.

The one exception is chunks. vLLM gives a generate call's replies back only when the whole call
is done, so a job that hits its time limit would lose every reply. With chunk_size, the replies
are handed back in chunks of that many (a few hundred), each as soon as all of its replies are
in, so the caller can write them down. The prompts themselves go to the engine as one stream
(2026-12-11): llm.enqueue adds them, a batch of BATCH (256, LOCAL_LLM_VLLM_BATCH) at a time,
and the engine's own step() loop runs them, so the next chunk's prompts are already in the
engine while the last long replies of the one before finish, and the GPU never drains at a
chunk's end. The first batch goes in (behind the adapter probes), then the engine steps, then
one batch is added between steps until all are in: vLLM prepares each prompt as it is added, a
picture's too, so generating starts after one batch rather than after every prompt. At least
AHEAD prompts (2,048, LOCAL_LLM_VLLM_AHEAD) are kept in the engine while any are left to add,
and no more are added once that many are in; a reply that finishes
early waits, kept in memory, until every reply before it in its chunk is in, so chunks are
handed back in order, each in the prompts' order. Before, each chunk was its own llm.generate
call, and the GPU sat part empty at the end of every chunk while its longest reply finished
(pack-b2f826: 8 chunks of 256 one after another). LOCAL_LLM_VLLM_STREAM=0 goes back to that.

A prompt may name a LoRA adapter (a folder vLLM can load: adapter_config.json and
adapter_model.safetensors, its weights named as vLLM's model names its layers). The engine is
then started with LoRA on, room for every adapter the prompts name at once, and the rank of the
largest. Each adapter is checked: on a few of its own prompts, the log-probabilities of the
first token with the adapter must differ from the base model's by at least
ADAPTER_MIN_DIFFERENCE somewhere. A LoRA whose weights found no layer, or a fresh one that was
never trained, leaves them the same, and its replies are never handed back.

In the stream (2026-12-11), the check runs alongside generating rather than before it. Its
probes (each of those prompts once without the adapter and once with it, one token each, with
log-probabilities) go into the stream first, the real prompts right behind them, so the GPU
starts on the real prompts at once instead of waiting about two minutes for the probes, one
adapter after another (pack-da1efc). The probes' replies are only used for the check; they are
never handed back as replies. No chunk is handed back until every adapter's check is in, so
info["adapter_checks"] is whole by the first chunk. An adapter that fails stops the run, as
before, unless keep_going is set (a pack): then only its own prompts fail. Their requests still
in the engine are aborted, its prompts not yet added are never added, and each of them comes
back as {"failed": why} instead of a reply, while every other prompt goes on. Without the stream
(LOCAL_LLM_VLLM_STREAM=0, or a vLLM without LLM.enqueue) the check runs before generating, one
adapter after another, as it did before (check_adapters), and a failure always stops the run.

info["times"] records, for the pack's summary, how long reading the prompts in took
(reading_prompts_seconds, when this file read them: request.json, and for main every picture,
since engine_args counts each prompt's tokens, picture included, before the engine starts;
early reads the pictures lazily, as their prompts are added), how long adding every prompt to
the engine took in the stream (adding_prompts_seconds, the lazily read pictures included), and
the clock time (time.time()) when generating began (generating_began_at: the probes and first
batch in, or the check done without the stream), when the last prompt was added
(all_added_at), when the first reply came back (first_reply_at) and when every adapter had been
checked (adapters_checked_at). vLLM gives a reply back only once it is finished, so the first
reply is the first whole reply, not the first token.

This file runs in one of two ways:

- imported, in a Python that has vLLM: local_llm.generate calls run() directly;
- as a script, by the Python of the generation venv, when the caller's own venv has no vLLM:

      <venv>/bin/python vllm_engine.py <request folder>

  It reads request.json (and the pictures in images/, or wherever an absolute path names them),
  writes engine.json once generating begins (the first batch is in; adapter_checks None
  until the check is in), then, for each chunk as it finishes, engine.json again (the checks
  and times now in it) and chunks/<start>.jsonl, one line per prompt in order (each file written
  under another name and then renamed, so a file that is there is whole). request.json's
  "keep_going" (a pack's) is chunks' keep_going. With --early before the folder, it starts
  the engine from early.json before any request exists, and answers request.json once GO is
  written (early), reading each picture only as its prompt is added.
  On an error it writes why into error.txt before it exits. As a script it runs without the rest of local_llm, so it imports
  only the standard library, vLLM, and what vLLM itself installs (transformers, PIL).
"""

import json
import os
import sys
import time

REQUEST = "request.json"
ENGINE = "engine.json"
CHUNKS = "chunks"
# an engine started early (local_llm.pack): its arguments, written by the caller; STARTED, written
# by the engine once it has loaded; GO, written by the caller once request.json is whole; STOP,
# written by the caller when no request is coming
EARLY = "early.json"
STARTED = "started"
GO = "go"
STOP = "stop"
EARLY_POLL = 0.5
# why the engine stopped, written before it exits on an error, so the caller can say
ERROR = "error.txt"
# extra keyword arguments for vllm.LLM, as a JSON object (a trial can tune the engine with no
# code change, e.g. {"max_cudagraph_capture_size": 256}); arguments given in code win over these
EXTRA_ARGS_ENV = "LOCAL_LLM_VLLM_ARGS"
# the ranks vLLM 0.35's max_lora_rank may take (vllm/config/lora.py, MaxLoRARanks)
LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)
# the adapter check: how many of an adapter's prompts it looks at, how many of the first token's
# most likely tokens it compares, and the least difference in log-probability (nats) that counts
# as the adapter having changed the model. A trained adapter moves some of them by far more; an
# adapter that changed nothing leaves them equal.
# what a prompt of a request may set for itself, over the request's own settings: a pack
# (local_llm.pack) puts several requests, each with its own reply limit, into one engine
PROMPT_SAMPLING = ("max_tokens", "temperature", "stop_token_ids")
# the stream (chunks): how many prompts to keep in the engine at least, and the setting that
# turns the stream off (one llm.generate call per chunk, as before 2026-12-11)
AHEAD_ENV = "LOCAL_LLM_VLLM_AHEAD"
AHEAD = 2048
STREAM_ENV = "LOCAL_LLM_VLLM_STREAM"
# the stream adds the prompts this many at a time, one batch between engine steps, so generating
# starts once the first batch is in rather than once every prompt is (vLLM prepares a prompt,
# its picture included, as it is added). 256 is VLLM_CHUNK, a pack's usual chunk: the first
# batch is about one chunk, enough to fill the GPU's first steps, and adding one batch takes a
# few seconds at most, so the steps between batches are not held up for long.
BATCH_ENV = "LOCAL_LLM_VLLM_BATCH"
BATCH = 256
ADAPTER_CHECK_PROMPTS = 2
ADAPTER_CHECK_TOP = 20
ADAPTER_MIN_DIFFERENCE = 0.05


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


def adapters_of(prompts):
    """The adapter folders the prompts name, each once, in the order they first come."""
    return list(dict.fromkeys(p["adapter"] for p in prompts if p.get("adapter")))


def adapter_rank(folder):
    """An adapter's largest rank, from its adapter_config.json (r, and any rank_pattern)."""
    with open(os.path.join(folder, "adapter_config.json"), encoding="utf-8") as f:
        config = json.load(f)
    return max([int(config["r"])] + [int(r) for r in (config.get("rank_pattern") or {}).values()])


def lora_rank_for(rank):
    """The smallest rank vLLM allows for max_lora_rank that holds an adapter of this rank."""
    for allowed in LORA_RANKS:
        if allowed >= rank:
            return allowed
    raise ValueError(f"an adapter of rank {rank} is larger than vLLM allows ({LORA_RANKS[-1]})")


def engine_args(
    prompts, model, max_tokens, *, revision=None, seed=0, given=None
):  # pylint: disable=too-many-arguments
    """The keyword arguments for vllm.LLM.

    max_model_len is the longest prompt plus max_tokens: room for every reply to reach its limit,
    and no more, so the rest of the GPU's memory goes to holding many replies at once. A prompt
    with its own max_tokens (a pack's) counts with that. With adapters, LoRA is on, with room
    for all of them in one batch, at the rank of the largest.
    """
    has_images = any(p["image"] is not None for p in prompts)
    lengths = prompt_lengths(prompts, model, revision)
    longest = max(n + int(p.get("max_tokens") or max_tokens) for n, p in zip(lengths, prompts))
    args = {
        "model": model,
        "dtype": "bfloat16",
        "seed": seed,
        "max_model_len": longest,
        # no pictures: vLLM then reserves no memory for the vision encoder's inputs
        "limit_mm_per_prompt": {"image": 1 if has_images else 0},
    }
    if revision:
        args["revision"] = revision
    adapters = adapters_of(prompts)
    if adapters:
        args["enable_lora"] = True
        args["max_loras"] = len(adapters)
        args["max_lora_rank"] = lora_rank_for(max(adapter_rank(a) for a in adapters))
    args.update(extra_args())
    args.update(given or {})
    return args


def vllm_input(prompt):
    """One prompt as vLLM takes it: the text, and its picture when it has one. A picture given
    as a path (read_request's lazy form) is read from its file here, as the prompt is added."""
    image = prompt["image"]
    if image is None:
        return {"prompt": prompt["prompt"]}
    if isinstance(image, str):
        image = load_image(image)
    return {"prompt": prompt["prompt"], "multi_modal_data": {"image": image}}


def load_image(path):
    """A picture from its file, read whole (PIL reads lazily, and the file is closed after)."""
    from PIL import Image  # pylint: disable=import-outside-toplevel

    with Image.open(path) as opened:
        return opened.copy()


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


def lora_requests(adapters):
    """{folder: vllm.LoRARequest}, numbered from 1 in the order given."""
    if not adapters:
        return {}
    from vllm.lora.request import LoRARequest  # pylint: disable=import-outside-toplevel

    return {folder: LoRARequest(f"adapter-{n}", n, folder) for n, folder in enumerate(adapters, 1)}


def first_token_difference(base, tuned):
    """The largest difference in log-probability between two replies' first-token choices,
    over the tokens both list; infinity when they list none in common."""
    before = {t: lp.logprob for t, lp in base.outputs[0].logprobs[0].items()}
    after = {t: lp.logprob for t, lp in tuned.outputs[0].logprobs[0].items()}
    shared = set(before) & set(after)
    if not shared:
        return float("inf")
    return max(abs(before[t] - after[t]) for t in shared)


def adapter_failure(folder, prompts, largest):
    """Why an adapter failed the check: the message a run stops with, or a pack's request gets."""
    return (
        f"the adapter {folder} did not change the model: on {prompts} of its "
        f"prompts the first token's log-probabilities moved by {largest:.6f} at most "
        f"(at least {ADAPTER_MIN_DIFFERENCE} expected). Its weights may not have found "
        "their layers; no reply asked with it was kept"
    )


def probes_of(prompts, folder):
    """The prompts an adapter is checked on: the first ADAPTER_CHECK_PROMPTS that name it."""
    return [vllm_input(p) for p in prompts if p.get("adapter") == folder][:ADAPTER_CHECK_PROMPTS]


def check_params(sampling_params):
    """The check's sampling settings: one greedy token, with the most likely tokens' log-probs."""
    return sampling_params(temperature=0.0, max_tokens=1, logprobs=ADAPTER_CHECK_TOP)


def check_adapters(llm, prompts, requests, sampling_params):
    """Check, before generating, that every adapter changes the model; stop if any doesn't (the
    module's docstring). The stream checks them alongside generating instead (AdapterCheck).

    Args:
        llm: the started engine.
        prompts: the prompts, each with "adapter" (a folder or None).
        requests: {folder: LoRARequest}.
        sampling_params: vllm.SamplingParams.

    Returns:
        {folder: {"prompts": how many were compared, "largest_difference": nats}}.

    Raises:
        RuntimeError: for an adapter that left the first token's log-probabilities as they are.
    """
    params = check_params(sampling_params)
    found = {}
    for folder, request in requests.items():
        probes = probes_of(prompts, folder)
        base = llm.generate(probes, params, use_tqdm=False)
        tuned = llm.generate(probes, params, lora_request=request, use_tqdm=False)
        largest = max(first_token_difference(b, t) for b, t in zip(base, tuned))
        found[folder] = {"prompts": len(probes), "largest_difference": round(largest, 6)}
        if largest < ADAPTER_MIN_DIFFERENCE:
            raise RuntimeError(adapter_failure(folder, len(probes), largest))
    return found


class AdapterCheck:
    """The adapter check, run in the stream alongside generating (the module's docstring).

    enqueue puts every adapter's probes into the engine, each prompt once without the adapter
    and once with it; take is given each finished output whose id is one of theirs (owns), and
    gives back the folder of an adapter once all of its probes are in, its result then in found
    and, when it failed, why in failed.
    """

    def __init__(self, prompts, requests, sampling_params):
        self.requests = requests
        self.params = check_params(sampling_params)
        # every adapter in requests is named by some prompt (lora_requests(adapters_of(...)))
        found = {f: probes_of(prompts, f) for f in requests}  # each picture read once
        self.probes = {f: probes for f, probes in found.items() if probes}
        self.waiting = {}  # a probe's id: (its adapter's folder, which probe, 0 base or 1 tuned)
        self.got = {folder: {} for folder in requests}  # folder: {(which, 0 or 1): output}
        self.found = {}  # folder: {"prompts", "largest_difference"}, as check_adapters gives
        self.failed = {}  # folder: why

    def enqueue(self, llm):
        """Put every probe into the engine, in one call, ahead of anything else."""
        inputs, loras, keys = [], [], []
        for folder, probes in self.probes.items():
            for tuned in (0, 1):
                for which, probe in enumerate(probes):
                    inputs.append(probe)
                    loras.append(self.requests[folder] if tuned else None)
                    keys.append((folder, which, tuned))
        ids = llm.enqueue(inputs, self.params, lora_request=loras, use_tqdm=False)
        if len(ids) != len(inputs):
            raise RuntimeError(f"vLLM took {len(ids)} of the {len(inputs)} adapter probes given")
        for request_id, key in zip(ids, keys):
            self.waiting[external_id(request_id)] = key

    def owns(self, request_id):
        """Whether a request (by the id its output carries) is one of the probes."""
        return request_id in self.waiting

    def take(self, request_id, output):
        """Keep a finished probe; give its adapter's folder once all its probes are in."""
        folder, which, tuned = self.waiting.pop(request_id)
        got = self.got[folder]
        got[(which, tuned)] = output
        count = len(self.probes[folder])
        if len(got) < 2 * count:
            return None
        largest = max(first_token_difference(got[(n, 0)], got[(n, 1)]) for n in range(count))
        self.found[folder] = {"prompts": count, "largest_difference": round(largest, 6)}
        if largest < ADAPTER_MIN_DIFFERENCE:
            self.failed[folder] = adapter_failure(folder, count, largest)
        return folder

    def done(self):
        """Whether every adapter has been checked."""
        return len(self.found) == len(self.probes)


class Sampling:  # pylint: disable=too-few-public-methods
    """The sampling settings: the request's own, and a prompt's where it gives its own."""

    def __init__(self, cls, **defaults):
        self.cls = cls
        self.defaults = defaults
        self.default = cls(**defaults)

    def of(self, prompts):
        """The settings for these prompts: one for all when none gives its own, else a list."""
        own = [{k: p[k] for k in PROMPT_SAMPLING if p.get(k) is not None} for p in prompts]
        if not any(own):
            return self.default
        return [self.cls(**dict(self.defaults, **o)) for o in own]


def start(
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
    """Start the engine; chunks checks the adapters as it generates.

    Args:
        prompts: dicts with "prompt", "image" and "adapter" (a folder or None).
        model: the model's folder or Hugging Face name.
        max_tokens: the most tokens any reply may have.
        temperature: 0 is greedy.
        revision: the Hugging Face revision, or None (a folder needs none).
        stop_token_ids: tokens that end a reply besides the model's own end token.
        seed: the engine's seed.
        engine_args_given: more keyword arguments for vllm.LLM.

    Returns:
        (llm, sampling, requests, info): the engine, the sampling settings (Sampling),
        {folder: LoRARequest}, and {"engine", "args", "adapter_checks", "times"}, the first
        three for run.json (adapter_checks None until chunks has checked them; {} without
        adapters).
    """
    from vllm import LLM  # pylint: disable=import-outside-toplevel

    args = engine_args(
        prompts, model, max_tokens, revision=revision, seed=seed, given=engine_args_given
    )
    llm = LLM(**args)
    sampling, requests, info = prepare(
        prompts, args, max_tokens, temperature, stop_token_ids=stop_token_ids, seed=seed
    )
    return llm, sampling, requests, info


def prepare(
    prompts, args, max_tokens, temperature=0.0, *, stop_token_ids=None, seed=0
):  # pylint: disable=too-many-arguments
    """For a started engine: the sampling settings and the adapters' LoRA requests. The adapters
    are checked by chunks, as it generates; info["adapter_checks"] is None until then.

    Returns:
        (sampling, requests, info), as start gives them.
    """
    from vllm import SamplingParams  # pylint: disable=import-outside-toplevel

    sampling = Sampling(
        SamplingParams,
        temperature=temperature,
        max_tokens=max_tokens,
        stop_token_ids=list(stop_token_ids) if stop_token_ids else None,
        seed=seed,
    )
    requests = lora_requests(adapters_of(prompts))
    info = {
        "engine": engine(),
        "args": args,
        "adapter_checks": None if requests else {},
        "times": {},
    }
    return sampling, requests, info


def chunk_starts(count, chunk_size):
    """(where each chunk starts, its size): one chunk of everything for chunk_size None or 0."""
    step = int(chunk_size) if chunk_size else max(count, 1)
    if step < 1:
        raise ValueError(f"chunk_size must be positive, not {chunk_size}")
    return list(range(0, count, step)), step


class Failed:  # pylint: disable=too-few-public-methods
    """In place of vLLM's output: a prompt whose adapter failed the check, and why."""

    def __init__(self, why):
        self.why = why


def chunks(  # pylint: disable=too-many-arguments
    llm,
    prompts,
    sampling,
    requests,
    chunk_size=None,
    room=None,
    *,
    info=None,
    keep_going=False,
    on_began=None,
):
    """Check the adapters, generate the replies and hand them back a chunk at a time, in order
    (the module's docstring): one stream of requests in the engine (stream), or, with
    LOCAL_LLM_VLLM_STREAM=0 or a vLLM without LLM.enqueue, the check first and then one generate
    call per chunk (one_call_per_chunk).

    room is the engine's max_model_len when it was not worked out from these prompts (an engine
    started early, before they existed: local_llm.pack). vLLM would then cut a reply short where
    the prompt and its reply limit pass max_model_len, so every prompt is checked as its chunk
    comes back, and any that did not fit stops the run before its chunk is handed back.

    info is start's info: the adapter checks go into its "adapter_checks" before the first chunk
    is handed back, and the times into its "times". keep_going (a pack's): an adapter that fails
    the check fails only its own prompts, each handed back as {"failed": why}; without it, the
    run stops. on_began(), when given, is called once, when generating begins: in the stream,
    once the probes and the first batch of prompts are in; without it, once the check is done.

    Yields:
        (start, replies): the index of the chunk's first prompt, and its replies in order.
    """
    info = {} if info is None else info
    times = info.setdefault("times", {})
    streamed = os.environ.get(STREAM_ENV, "1") != "0" and hasattr(llm, "enqueue")
    if streamed:
        each = stream(llm, prompts, sampling, requests, chunk_size, info, keep_going, on_began)
    else:
        if requests:
            info["adapter_checks"] = check_adapters(llm, prompts, requests, sampling.cls)
            times["adapters_checked_at"] = time.time()
        times["generating_began_at"] = time.time()
        if on_began is not None:
            on_began()
        each = one_call_per_chunk(llm, prompts, sampling, requests, chunk_size, times)
    for first, part, outputs in each:
        if room:
            check_room(part, outputs, sampling.defaults["max_tokens"], room, first)
        yield first, [{"failed": o.why} if isinstance(o, Failed) else reply_of(o) for o in outputs]


def one_call_per_chunk(
    llm, prompts, sampling, requests, chunk_size, times
):  # pylint: disable=too-many-arguments
    """Each chunk its own llm.generate call: yields (start, its prompts, vLLM's outputs)."""
    starts, step = chunk_starts(len(prompts), chunk_size)
    for first in starts:
        part = prompts[first : first + step]
        named = [requests.get(p.get("adapter")) for p in part]
        lora = named if any(named) else None
        outputs = llm.generate([vllm_input(p) for p in part], sampling.of(part), lora_request=lora)
        times.setdefault("first_reply_at", time.time())
        yield first, part, outputs


def ahead():
    """How many prompts the stream keeps in the engine at least (LOCAL_LLM_VLLM_AHEAD)."""
    return int(os.environ.get(AHEAD_ENV) or AHEAD)


def batch():
    """How many prompts the stream adds between two engine steps (LOCAL_LLM_VLLM_BATCH)."""
    size = int(os.environ.get(BATCH_ENV) or BATCH)
    if size < 1:
        raise ValueError(f"{BATCH_ENV} must be positive, not {size}")
    return size


def external_id(request_id):
    """The id LLM.enqueue numbered a request with: vLLM gives it back with "-<8 characters>"
    added (its internal id), and a RequestOutput carries the number alone."""
    return str(request_id).split("-", 1)[0]


# pylint: disable-next=too-many-arguments,too-many-locals,too-many-branches,too-many-statements
def stream(  # pylint: disable=too-many-nested-blocks
    llm, prompts, sampling, requests, chunk_size, info, keep_going, on_began=None
):
    """Every prompt in one stream of requests on the engine, the adapter check's probes first;
    yields (start, its prompts, vLLM's outputs, a Failed for a prompt of a failed adapter) for
    each chunk as soon as it and every chunk before it are whole and every adapter is checked.

    Prompts are added with llm.enqueue (each with its own sampling settings and LoRA request,
    exactly as a generate call would take them) a batch of batch() at a time, and
    llm.llm_engine.step() runs them, as LLM.generate's own loop does. The probes and the first
    batch go in, then the engine steps, and from there one batch is added between steps, while
    fewer than ahead() prompts (or two chunks) are in the engine, until all are in: vLLM
    prepares each prompt (its picture too) as it is added, so the GPU starts on the first batch
    instead of waiting for every prompt to be prepared. on_began() is called once the first
    batch is in, just before the first step (times["generating_began_at"]); when the last prompt
    is in, times["all_added_at"], and how long adding them all took (the probes included),
    times["adding_prompts_seconds"]. An adapter that fails the check, with keep_going, has its
    prompts still in the engine aborted (llm_engine.abort_request, by the internal ids enqueue
    gave), and its prompts not yet added are never added; without keep_going the run stops there.
    """
    starts, step = chunk_starts(len(prompts), chunk_size)
    keep = max(ahead(), 2 * step)
    size = batch()
    times = info.setdefault("times", {})
    began = time.time()
    engine = llm.llm_engine
    check = AdapterCheck(prompts, requests, sampling.cls) if requests else None
    if check is not None:
        check.enqueue(llm)
    index = {}  # the number enqueue gave each prompt: its index in prompts
    internal = {}  # that number: the id enqueue gave back, which abort_request takes
    done = {}  # index: vLLM's output (or a Failed), until its chunk is handed back
    added = handed = in_engine = 0  # prompts added, chunks handed back, prompts in the engine

    def fail(folder):
        """Fail every prompt of an adapter that failed the check (keep_going)."""
        nonlocal in_engine
        why = check.failed[folder]
        mine = [rid for rid, n in index.items() if prompts[n].get("adapter") == folder]
        if mine:
            engine.abort_request([internal[rid] for rid in mine], internal=True)
        for rid in mine:
            done[index.pop(rid)] = Failed(why)
            internal.pop(rid)
        in_engine -= len(mine)
        for n in done:  # replies that finished before the check did: none is handed back yet
            if prompts[n].get("adapter") == folder:
                done[n] = Failed(why)

    def add():
        """Add the next batch of prompts, leaving out those of an adapter that failed."""
        nonlocal added, in_engine
        given = []  # the prompts of this batch that go into the engine: their indices
        for n in range(added, min(added + size, len(prompts))):
            bad = check is not None and check.failed.get(prompts[n].get("adapter"))
            if bad:
                done[n] = Failed(bad)
            else:
                given.append(n)
        if given:
            chosen = [prompts[n] for n in given]
            named = [requests.get(p.get("adapter")) for p in chosen]
            lora = named if any(named) else None
            ids = llm.enqueue(
                [vllm_input(p) for p in chosen],
                sampling.of(chosen),
                lora_request=lora,
                use_tqdm=False,
            )
            if len(ids) != len(chosen):
                raise RuntimeError(f"vLLM took {len(ids)} of the {len(chosen)} prompts given")
            for n, request_id in zip(given, ids):
                index[external_id(request_id)] = n
                internal[external_id(request_id)] = request_id
            in_engine += len(given)
        added = min(added + size, len(prompts))
        if added == len(prompts):
            times["all_added_at"] = time.time()
            times["adding_prompts_seconds"] = round(times["all_added_at"] - began, 1)

    while handed < len(starts):
        if added < len(prompts) and in_engine < keep:
            add()
        if "generating_began_at" not in times:
            times["generating_began_at"] = time.time()
            if on_began is not None:
                on_began()
        checking = check is not None and not check.done()
        if index or checking:
            if not engine.has_unfinished_requests():
                raise RuntimeError(
                    f"the engine has no request left, with {len(index)} replies missing"
                    + (" and the adapter check not finished" if checking else "")
                )
            for output in engine.step():
                if not output.finished:
                    continue
                rid = external_id(output.request_id)
                if check is not None and check.owns(rid):
                    folder = check.take(rid, output)
                    if check.done():
                        info["adapter_checks"] = check.found
                        times["adapters_checked_at"] = time.time()
                    if folder in check.failed:
                        if not keep_going:
                            raise RuntimeError(check.failed[folder])
                        fail(folder)
                elif rid in index:
                    done[index.pop(rid)] = output
                    internal.pop(rid)
                    in_engine -= 1
                    times.setdefault("first_reply_at", time.time())
                # anything else is a request aborted after the check failed its adapter
        if check is not None and not check.done():
            continue
        while handed < len(starts):
            first = starts[handed]
            last = min(first + step, len(prompts))
            if any(n not in done for n in range(first, last)):
                break
            yield first, prompts[first:last], [done.pop(n) for n in range(first, last)]
            handed += 1


def check_room(part, outputs, max_tokens, room, first):
    """Raise when a prompt and its reply limit did not fit in max_model_len (room)."""
    for n, (p, output) in enumerate(zip(part, outputs)):
        seen = getattr(output, "prompt_token_ids", None)
        limit = int(p.get("max_tokens") or max_tokens)
        if seen is not None and len(seen) + limit > room:
            raise RuntimeError(
                f"prompt {first + n} has {len(seen)} tokens, and with its reply limit of {limit} "
                f"it does not fit the early engine's max_model_len of {room}; its reply may have "
                "been cut short, so nothing from this chunk on is kept. Raise "
                "LOCAL_LLM_PACK_MAX_MODEL_LEN, or start no engine early (labbook's LABBOOK_PACK_EARLY=0)"
            )


def run(prompts, chunk_size=None, on_chunk=None, **settings):
    """Generate a reply to every prompt with one engine, a chunk at a time.

    Args:
        prompts: dicts with "prompt", "image" and "adapter" (see start).
        chunk_size: prompts per generate call, or None for one call with every prompt.
        on_chunk: called as on_chunk(start, replies, info) when each chunk finishes, or None.
        settings: start's other arguments (model, max_tokens, temperature, revision,
            stop_token_ids, seed, engine_args_given).

    Returns:
        (replies, info): every reply as reply_of gives it, in the prompts' order, and start's
        info.
    """
    llm, sampling, requests, info = start(prompts, **settings)
    replies = []
    for first, done in chunks(llm, prompts, sampling, requests, chunk_size, info=info):
        replies.extend(done)
        if on_chunk is not None:
            on_chunk(first, done, info)
    return replies, info


def read_request(folder, lazy=False):
    """Read request.json and its pictures: (prompts, settings, chunk_size, keep_going). lazy
    leaves each picture as its file's path, read by vllm_input as its prompt is added."""
    with open(os.path.join(folder, REQUEST), encoding="utf-8") as f:
        request = json.load(f)
    prompts = []
    for p in request["prompts"]:
        image = None
        if p.get("image"):
            path = os.path.join(folder, p["image"])
            image = path if lazy else load_image(path)
        own = {k: p[k] for k in PROMPT_SAMPLING if p.get(k) is not None}
        prompts.append({"prompt": p["prompt"], "image": image, "adapter": p.get("adapter"), **own})
    return prompts, request["settings"], request.get("chunk_size"), bool(request.get("keep_going"))


def write_whole(path, text):
    """Write a file under another name and rename it, so a reader never sees half of it."""
    with open(path + ".part", "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(path + ".part", path)


def chunk_file(folder, first):
    """Where the chunk starting at prompt first is written."""
    return os.path.join(folder, CHUNKS, f"{first}.jsonl")


def write_chunks(
    folder, llm, prompts, sampling, requests, read, info, room=None
):  # pylint: disable=too-many-arguments
    """Write engine.json once generating begins (the first batch of prompts is in), then, for
    each chunk as it finishes, engine.json again (the adapter checks and the times now in it)
    and chunks/<start>.jsonl. read is read_request's tuple."""
    _, _, chunk_size, keep_going = read
    path = os.path.join(folder, ENGINE)

    def began():
        write_whole(path, json.dumps(info))

    for first, done in chunks(
        llm,
        prompts,
        sampling,
        requests,
        chunk_size,
        room,
        info=info,
        keep_going=keep_going,
        on_began=began,
    ):
        write_whole(path, json.dumps(info))
        write_whole(chunk_file(folder, first), "".join(json.dumps(r) + "\n" for r in done))
    if not os.path.exists(path):  # no prompts: generating never began
        began()


def main(folder):
    """Answer the request in folder: engine.json, then chunks/<start>.jsonl as each finishes."""
    began = time.time()
    read = read_request(folder)
    reading = round(time.time() - began, 1)
    prompts, settings = read[0], read[1]
    os.makedirs(os.path.join(folder, CHUNKS), exist_ok=True)
    llm, sampling, requests, info = start(prompts, **settings)
    info["times"]["reading_prompts_seconds"] = reading
    write_chunks(folder, llm, prompts, sampling, requests, read, info)


def early(folder):
    """An engine started before its prompts exist (local_llm.pack's early start).

    It is started with the arguments in early.json, writes STARTED, and waits. When GO is
    written (request.json is then whole) it answers the request as main does, checking that
    every prompt fit the engine's max_model_len; when STOP is written, it exits. Unlike main, it
    reads the pictures lazily: each is read from its file as its prompt is added to the engine,
    a batch at a time, the adapter probes' first, so generating starts after one batch of
    pictures rather than all of them (pack-7935b9: 126 s reading 6,400 pictures before the
    first step). Its engine's arguments are already set, so nothing needs every picture first.
    """
    from vllm import LLM  # pylint: disable=import-outside-toplevel

    with open(os.path.join(folder, EARLY), encoding="utf-8") as f:
        args = json.load(f)
    llm = LLM(**args)
    write_whole(os.path.join(folder, STARTED), "")
    while not os.path.exists(os.path.join(folder, GO)):
        if os.path.exists(os.path.join(folder, STOP)):
            return
        time.sleep(EARLY_POLL)
    began = time.time()
    read = read_request(folder, lazy=True)
    reading = round(time.time() - began, 1)
    prompts, settings = read[0], read[1]
    os.makedirs(os.path.join(folder, CHUNKS), exist_ok=True)
    sampling, requests, info = prepare(
        prompts,
        args,
        settings["max_tokens"],
        settings.get("temperature", 0.0),
        stop_token_ids=settings.get("stop_token_ids"),
        seed=settings.get("seed", 0),
    )
    info["early"] = True
    info["times"]["reading_prompts_seconds"] = reading
    write_chunks(folder, llm, prompts, sampling, requests, read, info, room=args["max_model_len"])


def noting_why(answer, folder):
    """Run answer(folder); on an error, write why into ERROR first, then raise it."""
    try:
        answer(folder)
    except Exception as error:
        write_whole(os.path.join(folder, ERROR), f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--early":
        noting_why(early, sys.argv[2])
    elif len(sys.argv) == 2:
        noting_why(main, sys.argv[1])
    else:
        sys.exit("usage: python vllm_engine.py [--early] <request folder>")
