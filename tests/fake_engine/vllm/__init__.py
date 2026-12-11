"""A stand-in for vLLM in the tests: records how it was called and answers without a GPU.

Each reply is the prompt in capitals (with " +image WxH" when it had a picture); the even
prompts end on stop token 99 (left out of token_ids, to check it is put back), the odd ones
reach the length limit. FAKE_VLLM_FAIL_AFTER=n makes every generate call after the n-th fail.
A prompt asked with an adapter gets " +lora <name>" added. With logprobs
(the adapter check), the first token's log-probabilities are -1, -2, -3 ..., moved by an
adapter by the number in its folder's fake-effect.txt (1.0 when there is none). FAKE_VLLM_LOG,
when set, is a file each call is appended to as JSON. FAKE_VLLM_LOAD_SECONDS makes starting
the engine take that long. Each output's prompt_token_ids has one token per word, and 100 for a
picture, as the stand-in for transformers counts them.
"""

import json
import os

__version__ = "0.0.fake"
CALLS = []


def _log(entry):
    CALLS.append(entry)
    if os.environ.get("FAKE_VLLM_LOG"):
        with open(os.environ["FAKE_VLLM_LOG"], "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")


class SamplingParams:  # pylint: disable=too-few-public-methods
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _Done:  # pylint: disable=too-few-public-methods
    def __init__(self, text, token_ids, finish_reason, stop_reason, logprobs=None):
        self.text = text
        self.token_ids = token_ids
        self.finish_reason = finish_reason
        self.stop_reason = stop_reason
        self.logprobs = logprobs


class _Logprob:  # pylint: disable=too-few-public-methods
    def __init__(self, logprob):
        self.logprob = logprob


def _effect(lora):
    """How far an adapter moves the log-probabilities: its fake-effect.txt, else 1.0."""
    if lora is None:
        return 0.0
    path = os.path.join(lora.lora_path, "fake-effect.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return float(f.read())
    return 1.0


class _Output:  # pylint: disable=too-few-public-methods
    def __init__(self, done, prompt_tokens=0):
        self.outputs = [done]
        self.prompt_token_ids = [0] * prompt_tokens


class LLM:
    def __init__(self, **kwargs):
        import time  # pylint: disable=import-outside-toplevel

        time.sleep(float(os.environ.get("FAKE_VLLM_LOAD_SECONDS") or 0))
        _log({"call": "init", "kwargs": kwargs})
        self.calls = 0

    def generate(self, inputs, params, lora_request=None, use_tqdm=True):  # pylint: disable=W0613
        self.calls += 1
        limit = int(os.environ.get("FAKE_VLLM_FAIL_AFTER") or 0)
        if limit and self.calls > limit:
            raise RuntimeError("the fake engine stops here")
        loras = lora_request if isinstance(lora_request, list) else [lora_request] * len(inputs)
        sizes = [
            list(i["multi_modal_data"]["image"].size) if "multi_modal_data" in i else None
            for i in inputs
        ]
        each = params if isinstance(params, list) else None
        params = params[0] if isinstance(params, list) else params
        _log(
            {
                "call": "generate",
                "prompts": [i["prompt"] for i in inputs],
                "images": sizes,
                "params": params.kwargs,
                "each_params": [p.kwargs for p in each] if each else None,
                "loras": [l.lora_name if l else None for l in loras],
                "env": {
                    k: os.environ.get(k) for k in ("PYTHONPATH", "LD_LIBRARY_PATH", "VIRTUAL_ENV")
                },
            }
        )
        out = []
        for n, (given, size, lora) in enumerate(zip(inputs, sizes, loras)):
            if params.kwargs.get("logprobs"):
                moved = _effect(lora)
                ranked = {t: _Logprob(-(t + 1) - moved * (t % 2)) for t in range(5)}
                out.append(_Output(_Done("", [0], "length", None, [ranked])))
                continue
            text = given["prompt"].upper() + (f" +image {size[0]}x{size[1]}" if size else "")
            if lora:
                text += f" +lora {lora.lora_name}"
            seen = len(given["prompt"].split()) + (100 if size else 0)
            if n % 2 == 0:
                out.append(_Output(_Done(text, [n, n + 1], "stop", 99), seen))
            else:
                out.append(_Output(_Done(text, [n, n + 1, n + 2], "length", None), seen))
        return out
