"""generate() with vLLM stood in for (tests/fake_engine): in this process, and in a venv.

Run: python3 -m unittest discover -s tests
"""

import importlib
import json
import os
import stat
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FAKE = os.path.join(HERE, "fake_engine")
sys.path.insert(0, os.path.dirname(HERE))

from local_llm import generation  # pylint: disable=wrong-import-position
from local_llm import generate  # pylint: disable=wrong-import-position


class InProcess(unittest.TestCase):
    """vLLM importable here, no venv named: one engine, one generate call."""

    def setUp(self):
        sys.path.insert(0, FAKE)
        for name in ("vllm", "transformers"):
            sys.modules.pop(name, None)
        self.vllm = importlib.import_module("vllm")
        self.env = mock.patch.dict(os.environ, {generation.VENV_ENV: ""})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        sys.path.remove(FAKE)
        for name in ("vllm", "transformers"):
            sys.modules.pop(name, None)

    def test_one_engine_one_call_in_order(self):
        prompts = ["one two", "three four five", "six"]
        replies = generate(prompts, "/models/qwen", 50, stop_token_ids=[99])
        calls = self.vllm.CALLS
        self.assertEqual([c["call"] for c in calls], ["init", "generate"])
        self.assertEqual(calls[1]["prompts"], prompts)
        self.assertEqual([r.text for r in replies], ["ONE TWO", "THREE FOUR FIVE", "SIX"])
        self.assertEqual(replies.engine, {"name": "vllm", "version": "0.0.fake"})

    def test_max_model_len_is_longest_prompt_plus_max_tokens(self):
        generate(["one two", "three four five"], "/models/qwen", 50)
        args = self.vllm.CALLS[0]["kwargs"]
        self.assertEqual(args["max_model_len"], 3 + 50)
        self.assertEqual(args["limit_mm_per_prompt"], {"image": 0})
        self.assertNotIn("revision", args)

    def test_a_picture_counts_its_tokens(self):
        picture = Image.new("RGB", (8, 4))
        replies = generate([{"prompt": "a b", "image": picture}, "c"], "m", 10, revision="abc")
        args = self.vllm.CALLS[0]["kwargs"]
        self.assertEqual(args["max_model_len"], 2 + 100 + 10)
        self.assertEqual(args["limit_mm_per_prompt"], {"image": 1})
        self.assertEqual(args["revision"], "abc")
        self.assertEqual(replies[0].text, "A B +image 8x4")

    def test_sampling_settings(self):
        generate(["x"], "m", 7, temperature=0.0, stop_token_ids=[99], seed=3)
        params = self.vllm.CALLS[1]["params"]
        self.assertEqual(params["temperature"], 0.0)
        self.assertEqual(params["max_tokens"], 7)
        self.assertEqual(params["stop_token_ids"], [99])

    def test_stop_token_is_kept_in_token_ids(self):
        replies = generate(["a", "b"], "m", 5, stop_token_ids=[99])
        self.assertEqual(replies[0].token_ids, [0, 1, 99])
        self.assertEqual(replies[0].finish_reason, "stop")
        self.assertEqual(replies[1].token_ids, [1, 2, 3])
        self.assertEqual(replies[1].finish_reason, "length")

    def test_engine_args_from_env_and_code(self):
        extra = json.dumps({"max_cudagraph_capture_size": 256, "gpu_memory_utilization": 0.8})
        with mock.patch.dict(os.environ, {"LOCAL_LLM_VLLM_ARGS": extra}):
            generate(["x"], "m", 5, engine_args={"gpu_memory_utilization": 0.85})
        args = self.vllm.CALLS[0]["kwargs"]
        self.assertEqual(args["max_cudagraph_capture_size"], 256)
        self.assertEqual(args["gpu_memory_utilization"], 0.85)

    def test_no_prompts_starts_nothing(self):
        self.assertEqual(generate([], "m", 5), [])
        self.assertEqual(self.vllm.CALLS, [])


class Refusals(unittest.TestCase):
    def test_unknown_backend(self):
        with self.assertRaises(ValueError):
            generate(["x"], "m", 5, backend="mlx")

    def test_bad_prompt(self):
        with self.assertRaises(ValueError):
            generate([{"text": "x"}], "m", 5)

    def test_no_vllm_and_no_venv(self):
        with (
            mock.patch.dict(os.environ, {generation.VENV_ENV: ""}),
            mock.patch.object(generation.importlib.util, "find_spec", return_value=None),
        ):
            with self.assertRaises(RuntimeError) as caught:
                generate(["x"], "m", 5)
        self.assertIn(generation.VENV_ENV, str(caught.exception))


class InVenv(unittest.TestCase):
    """LOCAL_LLM_VLLM_VENV names a venv: its Python runs vllm_engine.py as a child."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.venv = os.path.join(self.tmp.name, "venv")
        os.makedirs(os.path.join(self.venv, "bin"))
        self.seen = os.path.join(self.tmp.name, "seen.txt")
        self.log = os.path.join(self.tmp.name, "calls.jsonl")
        python = os.path.join(self.venv, "bin", "python")
        with open(python, "w", encoding="utf-8") as f:
            # what the caller left in the environment, then the fake vLLM on the path
            f.write(
                "#!/bin/sh\n"
                f'echo "PYTHONPATH=$PYTHONPATH" > "{self.seen}"\n'
                f'PYTHONPATH="{FAKE}" exec "{sys.executable}" "$@"\n'
            )
        os.chmod(python, os.stat(python).st_mode | stat.S_IXUSR)
        with open(os.path.join(self.venv, generation.VENV_RECORD), "w", encoding="utf-8") as f:
            json.dump({"libdir": "/opt/python-3.12/lib"}, f)
        self.env = mock.patch.dict(
            os.environ,
            {
                generation.VENV_ENV: self.venv,
                "PYTHONPATH": "/the/callers/packages",
                "LD_LIBRARY_PATH": "/before",
                "FAKE_VLLM_LOG": self.log,
            },
        )
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def calls(self):
        with open(self.log, encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    def test_replies_come_back_in_order_with_the_engine(self):
        picture = Image.new("RGB", (6, 3), "red")
        replies = generate(
            ["a b", {"prompt": "c", "image": picture}, "d"], "m", 20, stop_token_ids=[99]
        )
        self.assertEqual([r.text for r in replies], ["A B", "C +image 6x3", "D"])
        self.assertEqual(replies[0].token_ids, [0, 1, 99])
        self.assertEqual(replies.engine, {"name": "vllm", "version": "0.0.fake"})
        self.assertEqual(replies.engine_args["max_model_len"], 101 + 20)
        self.assertEqual([c["call"] for c in self.calls()], ["init", "generate"])

    def test_child_environment(self):
        generate(["x"], "m", 5)
        with open(self.seen, encoding="utf-8") as f:
            self.assertEqual(f.read().strip(), "PYTHONPATH=")
        env = self.calls()[1]["env"]
        self.assertEqual(env["LD_LIBRARY_PATH"], "/opt/python-3.12/lib" + os.pathsep + "/before")
        self.assertEqual(env["VIRTUAL_ENV"], self.venv)

    def test_a_failed_engine_raises(self):
        with mock.patch.dict(os.environ, {"LOCAL_LLM_VLLM_ARGS": "[1]"}):
            with self.assertRaises(RuntimeError):
                generate(["x"], "m", 5)


if __name__ == "__main__":
    unittest.main()
