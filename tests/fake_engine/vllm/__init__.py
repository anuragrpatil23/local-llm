"""A stand-in for vLLM in the tests: records how it was called and answers without a GPU.

Each reply is the prompt in capitals (with " +image WxH" when it had a picture); the even
prompts end on stop token 99 (left out of token_ids, to check it is put back), the odd ones
reach the length limit. FAKE_VLLM_LOG, when set, is a file each call is appended to as JSON.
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
    def __init__(self, text, token_ids, finish_reason, stop_reason):
        self.text = text
        self.token_ids = token_ids
        self.finish_reason = finish_reason
        self.stop_reason = stop_reason


class _Output:  # pylint: disable=too-few-public-methods
    def __init__(self, done):
        self.outputs = [done]


class LLM:
    def __init__(self, **kwargs):
        _log({"call": "init", "kwargs": kwargs})

    def generate(self, inputs, params):
        sizes = [
            list(i["multi_modal_data"]["image"].size) if "multi_modal_data" in i else None
            for i in inputs
        ]
        _log(
            {
                "call": "generate",
                "prompts": [i["prompt"] for i in inputs],
                "images": sizes,
                "params": params.kwargs,
                "env": {
                    k: os.environ.get(k) for k in ("PYTHONPATH", "LD_LIBRARY_PATH", "VIRTUAL_ENV")
                },
            }
        )
        out = []
        for n, (given, size) in enumerate(zip(inputs, sizes)):
            text = given["prompt"].upper() + (f" +image {size[0]}x{size[1]}" if size else "")
            if n % 2 == 0:
                out.append(_Output(_Done(text, [n, n + 1], "stop", 99)))
            else:
                out.append(_Output(_Done(text, [n, n + 1, n + 2], "length", None)))
        return out
