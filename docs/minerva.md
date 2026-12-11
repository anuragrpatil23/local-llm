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

Each prompt is its text with the chat template already applied, or `{"prompt": text, "image": PIL image}` for a prompt with one picture. `generate()` starts one engine (`vllm.LLM`) and makes one `llm.generate()` call with every prompt. Don't split the prompts into batches yourself: that brings back the waiting vLLM removes. `max_model_len` is set to the longest prompt plus `max_tokens`, counted with the model's own tokenizer (and processor, for pictures). `token_ids` end with the token that stopped the reply when one did, as transformers keeps it. `replies.engine` goes into the job's run.json (labbook's `run.engine(replies.engine)`).

Everything comes back when the whole list is done, so a job that hits its time limit part way writes nothing. Size a job so it finishes.

## The generation venv

vLLM lives in a venv of its own. introspection's venv is Python 3.10 with torch 2.14.1; vLLM 0.35.0 needs Python 3.11 or newer and pins torch 2.14.0, so the two can't share one venv. The job runs in the project's venv as before. `generate()` writes the prompts (pictures as PNG, which keeps every pixel) to a temporary folder and runs `local_llm/vllm_engine.py` on it with the generation venv's Python, then reads the replies back.

Two settings, both environment variables of the job:

- `LOCAL_LLM_VLLM_VENV`: the generation venv's path. Required when the job's own Python has no vLLM.
- `LOCAL_LLM_VLLM_ARGS` (optional): more arguments for `vllm.LLM`, as a JSON object, to tune the engine without a code change, e.g. `{"max_cudagraph_capture_size": 256}`.

The child gets the job's environment (its GPU, `HF_HUB_OFFLINE`) minus `PYTHONPATH`, with the generation venv's `bin` first on `PATH` and its Python's library folder first on `LD_LIBRARY_PATH`. The venv's Python is a different Python from the job's, and it needs its own libpython to start; the build script records where that is.

### Building it

On a login node, once, at a path below scratch (never at or above `/sc/arion/work/$USER`):

    git clone https://github.com/anuragrpatil23/local-llm.git && cd local-llm
    scripts/minerva/build-vllm-venv.sh /sc/arion/scratch/$USER/venvs/local-llm-vllm

The script does what a working vLLM setup on Minerva needed:

1. `module load python/3.12.5`, then `unset PYTHONPATH`: the module puts Minerva's own torch (2.4.1) ahead of the venv's.
2. `python3 -m venv`, `pip install uv`, then `uv pip install vllm==0.35.0 --torch-backend=cu130`. The CUDA build is named outright: `auto` on a login node, which has no GPU, quietly installs the CPU torch. vLLM's release wheels are built for CUDA 13.0, and Minerva's drivers (580) run it.
3. It stops if the torch it got has no CUDA, then writes `local-llm-venv.json` (module, library folder, versions) and `local-llm-freeze.txt` into the venv.

It refuses a path that exists, so it never overwrites. `PYTHON_MODULE`, `VLLM_SPEC` and `TORCH_BACKEND` change its choices. A stable release is expected to be enough: the nightly another project needed earlier was 0.35.0rc1, and 0.35.0 is now out.

The warning that FlashInfer is disabled is harmless.

## LSF

What worked for a vLLM job on Minerva: H100s with `-R "select[h10080g || h100nvl]"`; `-gpu "num=1:aff=no"`, so the job doesn't wait for a GPU next to particular cores; 4 cores and 32 GB of memory. gpuexpress allows 15 hours at most. labbook's job script and the project's `project.env` set these for each job.

## Qwen3.5

vLLM lists Qwen3.5 (`Qwen3_5ForConditionalGeneration`, text and pictures, LoRA supported) among its supported models (docs.vllm.ai, supported models, read 2026-12-10). recipes.vllm.ai has a Qwen3.5-9B recipe: it needs vLLM 0.17.0 or newer, runs on one 24 GB GPU, and names one known problem, `assert num_cache_lines >= batch`, when the CUDA graph capture size is larger than the cache of the model's linear-attention layers; the fix is a smaller `max_cudagraph_capture_size` (vllm#34571), which `LOCAL_LLM_VLLM_ARGS` can set. None of this has run on Minerva yet. The first trial settles it.

## Decided (Anurag, 2026-12-10)

- vLLM and transformers can differ slightly even at greedy, because the arithmetic is done in another order. Those differences are always ignored. Runs from the two engines sit in the same table. The engine is recorded in run.json for reference only, and nothing refuses to mix them or flags them as different.
- A project keeps both routes. transformers stays the default until the trial passes; vLLM then becomes the default.
- Anything that needs hooks, hidden states or activations stays on transformers, because vLLM doesn't give access to them.
- A later step may merge many small jobs into longer ones, after the trial.
