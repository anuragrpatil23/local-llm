# local-llm on Minerva: batch generation with vLLM

On the Mac, local-llm is the always-on MLX server (the README). On Minerva it is a Python package, `local_llm`, that research projects install and call to generate many replies in one go with vLLM. The two don't touch each other.

## Why

Minerva flagged our GPU use in December 2026. Research jobs kept their GPUs about 31% busy. They generated with transformers' `generate()` in batches of 8, with replies up to 16,384 tokens, so the GPU waited between small steps, and one long reply held up the seven others in its batch until it finished. vLLM keeps one queue of all the prompts and starts the next prompt the moment any reply ends (continuous batching), so the GPU stays busy. The aim is 80% or more; each job's `gpu-use.json` (labbook) says how busy it was.

## Using it

A project pins the package in its requirements the way it pins labbook, by commit:

    local-llm @ git+https://github.com/anuragrpatil23/local-llm.git@<commit>

The package has no dependencies, so it installs into any venv with `--no-deps`. Then:

    from local_llm import generate
    replies = generate(prompts, model_folder, max_tokens=16384, temperature=0.0,
                       stop_token_ids=[end_of_turn_id])
    replies[i].text, replies[i].token_ids, replies[i].finish_reason   # in the prompts' order
    replies.engine                                                    # {"name": "vllm", "version": "0.35.0"}

Each prompt is its text with the chat template already applied, or a dict `{"prompt": text, "image": PIL image, "adapter": folder}` with a picture, a LoRA adapter, or both. `generate()` starts one engine (`vllm.LLM`) and gives it the prompts. Don't split the prompts into batches yourself: that brings back the waiting vLLM removes. `max_model_len` is set to the longest prompt plus `max_tokens`, counted with the model's own tokenizer (and processor, for pictures). `token_ids` end with the token that stopped the reply when one did, as transformers keeps it. `replies.engine` goes into the job's run.json (labbook's `run.engine(replies.engine)`).

### Chunks: keeping what finished

vLLM gives a call's replies back only when the whole call is done, so a job that hits its time limit in one big call loses every reply. With `chunk_size`, the replies come back that many at a time: `on_chunk` is called with each chunk's replies as soon as all of them are in, chunk after chunk in order:

    def write_them_down(chunk):          # a Replies; chunk.start is its first prompt's index
        for i, reply in enumerate(chunk, chunk.start): ...
    generate(prompts, model_folder, 16384, chunk_size=300, on_chunk=write_them_down)

The project writes each chunk to its results file as it comes, so a job that is stopped keeps every chunk that finished. Without `chunk_size`, everything comes back at once, as before.

How the prompts reach the engine (2026-12-11). Until then each chunk was its own `llm.generate` call, one after another. A call ends only when its longest reply ends, so at the end of every chunk the GPU ran part empty while a few long replies finished; pack-b2f826 generated 1,964 prompts in 8 chunks of 256 this way and its GPU was 32% busy. Now the prompts go to the engine as one stream, through vLLM 0.35's `LLM.enqueue` (which adds prompts as `generate` would, each with its own sampling settings and LoRA request) and the engine's own `llm_engine.step()` loop, the loop `generate` itself runs. Prompts are added 256 at a time (`LOCAL_LLM_VLLM_BATCH`), whenever fewer than 2,048 (`LOCAL_LLM_VLLM_AHEAD`, and at least two chunks) are in the engine, so the next chunk is already running while the last replies of the one before finish. Only one batch goes in between two engine steps: the first batch goes in (behind the adapter probes), the engine starts generating, and the rest follow a batch per step. vLLM prepares each prompt, its picture included, as it is added, so generating starts after one batch rather than after every prompt has been prepared. A reply that finishes before the ones ahead of it waits in memory until its chunk is whole; chunks are handed back in order, each in the prompts' order, so what is written, and where, is as before. `LOCAL_LLM_VLLM_STREAM=0` goes back to one `generate` call a chunk.

### Adapters

A prompt's `"adapter"` is a folder vLLM can load: `adapter_config.json` and `adapter_model.safetensors`, its weights named as vLLM's model names its layers. Prompts with different adapters, and without one, can be mixed in one call. The engine is then started with LoRA on (`enable_lora`), room for every adapter at once (`max_loras`), and `max_lora_rank` the smallest rank vLLM allows that holds the largest adapter (read from `r` and `rank_pattern`).

vLLM matches an adapter's weights to layers by name, and a weight whose name finds no layer is skipped without an error, so an adapter can load and change nothing. Each adapter is therefore checked: on two of its own prompts, the first token's 20 most likely tokens are scored with the adapter and without it, and some log-probability must move by at least 0.05. If none does, the run stops with an error naming the adapter, and no reply is handed back. What the check found is in `replies.adapter_checks`, for run.json.

Since 2026-12-11 the check runs alongside generating rather than before it. In pack-da1efc the engine had loaded at 178 s and been given the prompts at 220 s, but generating only started at 343 s, and the adapter check, run one adapter after another while the GPU sat nearly idle, was in that window. Now the check's probes (each prompt once with the adapter and once without, one token each) go into the engine first and the real prompts right behind them, so the GPU starts on the prompts at once. No reply is handed back until every adapter's check is in, and the probes' own replies are never handed back. In a pack, an adapter that fails the check fails only the jobs that use it: its prompts still in the engine are stopped (aborted), the jobs that name it end with the check's error, and every other job carries on. With `LOCAL_LLM_VLLM_STREAM=0` the check runs before generating, as it used to.

An adapter trained on another form of the model (the text model, when vLLM loads the picture-and-text model) names its layers differently. `local_llm.adapters.copy_renamed(adapter, new_folder, renames)` makes a copy with the names changed by regular expressions, without torch: only the safetensors header changes, and every weight's bytes are copied as they are. The original is never changed.

For Qwen3.5 (`Qwen3_5ForConditionalGeneration`, vLLM 0.35.0) vLLM can put LoRA on every linear layer of the language model: `q_proj`, `k_proj`, `v_proj` (packed as `qkv_proj`), `o_proj`; the linear-attention layers' `in_proj_qkv` and `in_proj_z` (packed as `in_proj_qkvz`, four slices), `in_proj_b` and `in_proj_a` (packed as `in_proj_ba`), and `out_proj`; and `gate_proj`, `up_proj` (packed as `gate_up_proj`) and `down_proj`. Read from vLLM's source at v0.35.0: `models/qwen3_5.py` (`packed_modules_mapping`), `layers/mamba/gdn/qwen_gdn_linear_attn.py` and `lora/layers/column_parallel_linear.py` (`expand_packed_lora`, which splits a packed adapter like `in_proj_qkv` across the layer's slices). Its weight names are looked up after `hf_to_vllm_mapper`, which turns `model.language_model.` into `language_model.model.`, so an adapter for this model names its layers `base_model.model.model.language_model.layers.N...`.

### Packs: several jobs on one engine

Starting vLLM takes about five minutes, and one job's prompts may take only a few minutes to generate, so a job alone leaves the GPU idle most of its time. labbook's queue therefore puts several vLLM jobs of one project and one model into one scheduler job, a pack (labbook's docs/queue-runbook.md). Each job still runs as its own process, as it would alone, and calls `generate()` as usual. labbook sets `LOCAL_LLM_PACK_DIR` for each of them, and then `generate()` starts no engine: it writes its request into a folder of its own there and waits. Once every job has handed one in, labbook runs `python -m local_llm.pack` on those folders (`local_llm/pack.py`).

The server puts every job's prompts into one list, job after job, and gives it to one engine in chunks. Each prompt keeps its own job's reply limit, temperature and stop tokens, so jobs with different limits share the engine. As each chunk finishes, the replies go back to the folders they came from, at each job's own chunk size, and the job reads them the way it reads the generation venv's. Because the jobs come one after another in the list, they also finish one after another: a pack stopped part way has its first jobs whole. Copies of the same adapter (the same bytes in different folders, as each job makes its own renamed copy) share one LoRA slot. Requests on another model, revision, seed or engine arguments are answered by an engine of their own, one after another. When the engine stops, every job still waiting gets an error naming why.

#### Starting the engine while the jobs build their prompts (2026-12-11)

In the first pack trial (labbook pack-23e0d7) the six jobs spent about three minutes building their prompts, and only then did the engine start, which took another three. The GPU sat idle through both. So labbook now starts the server as soon as the jobs start, in its early form:

    python -m local_llm.pack --early early.json --round round-1 --summary round-1.json

early.json says what is known before any prompt exists: the model's folder and the adapter folders the jobs' settings name. The server starts an engine from that at once (`vllm_engine.py --early`, in the generation venv) and waits. Once every job still running has handed its request in, labbook writes the round file, `{"folders": [...]}`, and the waiting engine answers them as before. The GPU is then idle for whichever is longer, the prompts or the engine's start, not both.

Most of what the engine needs is known early. The adapters' count and largest rank come from the folders the settings name; the jobs' own copies are renamed copies of the same weights, with the same rank. The seed is 0, with no revision and no engine arguments in code, as `generate()` gives them by default. Two things a cold engine works out from the prompts are set from the model instead:

- pictures: one per prompt is allowed when the model's config.json has a `vision_config`, so a text-only pack on a picture-and-text model reserves the small room for one picture it won't use;
- `max_model_len`: a cold engine uses the longest prompt plus its reply limit. The early engine uses the model's own context length, at most `LOCAL_LLM_PACK_MAX_MODEL_LEN` (32768). That only sets how long a sequence may grow, not what any reply says. Because vLLM would cut a reply short where a prompt and its reply limit pass it, every prompt's length is checked against it as its chunk comes back, and the run stops, naming the prompt, before such a chunk is handed back.

When the requests don't fit the early engine (another model, a seed or engine arguments given in code, pictures on a model without a vision part, a reply limit at or over `max_model_len`, more adapters or a larger rank than it has room for), it is stopped and they get an engine of their own, exactly as without an early start; the summary's `early.notes` says why. An early engine that could not start, or ended while waiting, has the same outcome. When every job ends without handing a request in, labbook writes an empty round, and the engine is stopped. To start no engine early, set `LABBOOK_PACK_EARLY=0` in the job's environment (labbook).

The early engine reads each picture from its file only as its prompt is added, a batch at a time, the adapter probes' pictures first. In pack-7935b9 (6,400 prompts with pictures) it read every picture before adding any prompt, and that took 126 s while the GPU waited. An engine started for its requests still reads every picture first, because its `max_model_len` is worked out from every prompt's length, picture included.

The summary then also has, for the group the early engine answered, `early: true`, `early_engine_loaded_seconds` (when it had loaded) and `requests_seconds` (when the round came). To see where the time goes, every group also has, in seconds since the server started:

- `engine_ready_seconds` and `generating_began_seconds` (the same): the adapter probes and the first batch of prompts are in, and generating begins (the adapters are checked alongside);
- `all_prompts_added_seconds`: the last prompt is in the engine;
- `adapters_checked_seconds`, `first_reply_seconds` (the first whole reply: vLLM hands back no reply before it is finished, so the first token itself is not seen) and `first_chunk_seconds`.

It also has how long things took: `reading_prompts_seconds`, the engine reading the prompts in (for the early engine request.json alone, since its pictures are read as they are added); `adding_prompts_seconds`, adding every prompt to the engine, those pictures included; and, for the early engine, `writing_request_seconds`, how long the server took to write the prompts for it. Finally there is `adapter_checks`, what each adapter's check found (`{folder: {"prompts", "largest_difference"}}`, under the folders the engine knew them by), and `failed_adapters`, the adapters that failed it.

## The generation venv

vLLM lives in a venv of its own. introspection's venv is Python 3.10 with torch 2.14.1; vLLM 0.35.0 needs Python 3.11 or newer and pins torch 2.14.0, so the two can't share one venv. The job runs in the project's venv as before. `generate()` writes the prompts (pictures as PNG, which keeps every pixel) to a temporary folder and runs `local_llm/vllm_engine.py` on it with the generation venv's Python, then reads the replies back.

Two settings, both environment variables of the job. labbook can set them once for a project (its project.env lists which of its settings go into every job, as `JOB_ENV`; labbook's README):

- `LOCAL_LLM_VLLM_VENV`: the generation venv's path. Required when the job's own Python has no vLLM.
- `LOCAL_LLM_VLLM_ARGS` (optional): more arguments for `vllm.LLM`, as a JSON object, to tune the engine without a code change, e.g. `{"max_cudagraph_capture_size": 256}`.

The child gets the job's environment (its GPU, `HF_HUB_OFFLINE`) minus `PYTHONPATH`, with the generation venv's `bin` first on `PATH` and its Python's library folder first on `LD_LIBRARY_PATH`. The venv's Python is a different Python from the job's, and it needs its own libpython to start; the build script records where that is.

### Building it

On a login node, once, at a path below scratch (never at or above `/sc/arion/work/$USER`):

    git clone https://github.com/anuragrpatil23/local-llm.git && cd local-llm
    scripts/minerva/build-vllm-venv.sh /sc/arion/scratch/$USER/venvs/local-llm-vllm

The script does what a working vLLM setup on Minerva needed:

1. `module load python/3.12.5`, then `unset PYTHONPATH`: the module puts Minerva's own torch (2.4.1) ahead of the venv's.
2. `python3 -m venv`, `pip install uv`, then `uv pip install vllm==0.35.0` from plain PyPI. PyPI's torch for vLLM 0.35.0 is 2.14.0 built for CUDA 13.0, and Minerva's drivers (580) run it.
3. It stops if the torch it got has no CUDA, then writes `local-llm-venv.json` (module, library folder, versions, and `torch_backend`: `pypi` or the one named) and `local-llm-freeze.txt` into the venv.

It refuses a path that exists, so it never overwrites. `PYTHON_MODULE`, `VLLM_SPEC` and `TORCH_BACKEND` change its choices. `TORCH_BACKEND=cu130` (or another) has uv take torch from PyTorch's own index for that CUDA build instead of PyPI; never `auto`, which on a login node, with no GPU, quietly installs the CPU torch.

Why plain PyPI (2026-12-11): with vLLM 0.35.0 every `--torch-backend` tried on Minerva failed to resolve. `cu130` stopped on "no version of torchaudio==2.11.1" (vLLM depends on torchaudio==2.11.1), `cu129` and `cu128` on torch==2.14.0, and `cu126` on torchaudio. Plain PyPI resolved to torch 2.14.0+cu130 and works: a venv built that way by hand at `/sc/arion/scratch/patila06/venvs/local-llm-vllm-pypi` reports torch_cuda 13.0 and vllm 0.35.0, and ran the first trial.

A stable release is expected to be enough: the nightly another project needed earlier was 0.35.0rc1, and 0.35.0 is now out.

The warning that FlashInfer is disabled is harmless: vLLM then uses its other kernels. `vllm download-kernels`, run once in the venv on a login node, may download FlashInfer's kernels and turn it on; nothing here needs it.

### Updating local-llm in a venv

A project's venv installs local-llm by commit, with `--no-deps`. When the pin moves to a new commit and the package's version number (`0.1.0` in pyproject.toml) stays the same, `pip install --no-deps -r requirements.txt` sees the version it already has and leaves the old code in place. Install it with `pip install --force-reinstall --no-deps "local-llm @ git+https://github.com/anuragrpatil23/local-llm.git@<commit>"`, so the new commit's code replaces it.

## LSF

What worked for a vLLM job on Minerva: H100s with `-R "select[h10080g || h100nvl]"`; `-gpu "num=1:aff=no"`, so the job doesn't wait for a GPU next to particular cores; 4 cores and 32 GB of memory. gpuexpress allows 15 hours at most. labbook's job script and the project's `project.env` set these for each job.

## Qwen3.5

vLLM lists Qwen3.5 (`Qwen3_5ForConditionalGeneration`, text and pictures, LoRA supported) among its supported models (docs.vllm.ai, supported models, read 2026-12-10). recipes.vllm.ai has a Qwen3.5-9B recipe: it needs vLLM 0.17.0 or newer, runs on one 24 GB GPU, and names one known problem, `assert num_cache_lines >= batch`, when the CUDA graph capture size is larger than the cache of the model's linear-attention layers; the fix is a smaller `max_cudagraph_capture_size` (vllm#34571), which `LOCAL_LLM_VLLM_ARGS` can set. None of this has run on Minerva yet. The first trial settles it.

## Decided (Anurag, 2026-12-10)

- vLLM and transformers can differ slightly even at greedy, because the arithmetic is done in another order. Those differences are always ignored. Runs from the two engines sit in the same table. The engine is recorded in run.json for reference only, and nothing refuses to mix them or flags them as different.
- A project keeps both routes. transformers stays the default until the trial passes; vLLM then becomes the default.
- Anything that needs hooks, hidden states or activations stays on transformers, because vLLM doesn't give access to them.
- A later step may merge many small jobs into longer ones, after the trial. Built 2026-12-11 as packs (above).
