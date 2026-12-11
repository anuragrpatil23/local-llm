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
        self.assertEqual([c["call"] for c in calls], ["init", "enqueue"])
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

    def test_chunks_are_handed_back_in_order(self):
        """chunk_size 2 of 5 prompts: added to one engine's stream a chunk at a time, each chunk
        handed to on_chunk once whole (the fake finishes later replies first), in order, with
        where it starts and the engine."""
        seen = []
        prompts = ["a", "b", "c", "d", "e"]
        replies = generate(prompts, "m", 5, chunk_size=2, on_chunk=seen.append)
        calls = self.vllm.CALLS
        self.assertEqual([c["call"] for c in calls], ["init"] + ["enqueue"] * 3)
        self.assertEqual([c["prompts"] for c in calls[1:]], [["a", "b"], ["c", "d"], ["e"]])
        self.assertEqual([chunk.start for chunk in seen], [0, 2, 4])
        self.assertEqual(
            [[r.text for r in chunk] for chunk in seen], [["A", "B"], ["C", "D"], ["E"]]
        )
        self.assertEqual(seen[0].engine, {"name": "vllm", "version": "0.0.fake"})
        self.assertEqual([r.text for r in replies], ["A", "B", "C", "D", "E"])
        self.assertEqual(calls[0]["kwargs"]["max_model_len"], 1 + 5)

    def test_without_chunk_size_one_call(self):
        seen = []
        generate(["a", "b", "c"], "m", 5, on_chunk=seen.append)
        self.assertEqual([c["call"] for c in self.vllm.CALLS], ["init", "enqueue"])
        self.assertEqual([len(chunk) for chunk in seen], [3])

    def test_adapters_per_prompt(self):
        """Two adapters and none, mixed: LoRA on with room for both at a rank vLLM allows, each
        adapter's probes put into the stream first and the prompts right behind them, with no
        wait for the check in between, then each prompt asked with its own."""
        with tempfile.TemporaryDirectory() as tmp:
            one, two = make_adapter(tmp, "one", 100), make_adapter(tmp, "two", 16)
            prompts = [
                {"prompt": "a", "adapter": one},
                "b",
                {"prompt": "c", "adapter": two},
                {"prompt": "d", "adapter": one},
            ]
            replies = generate(prompts, "m", 5)
        args = self.vllm.CALLS[0]["kwargs"]
        self.assertEqual(
            (args["enable_lora"], args["max_loras"], args["max_lora_rank"]), (True, 2, 128)
        )
        calls = self.vllm.CALLS
        self.assertEqual([c["call"] for c in calls], ["init", "enqueue", "enqueue"])
        # the probes: base and adapter on each adapter's first two prompts, one token each
        probes = calls[1]
        self.assertEqual(probes["prompts"], ["a", "d", "a", "d", "c", "c"])
        self.assertEqual(probes["loras"], [None, None, "adapter-1", "adapter-1", None, "adapter-2"])
        self.assertEqual(probes["params"]["max_tokens"], 1)
        self.assertTrue(probes["params"]["logprobs"])
        self.assertEqual(calls[2]["loras"], ["adapter-1", None, "adapter-2", "adapter-1"])
        self.assertEqual(
            [r.text for r in replies],
            ["A +lora adapter-1", "B", "C +lora adapter-2", "D +lora adapter-1"],
        )
        self.assertEqual(replies.adapter_checks[one], {"prompts": 2, "largest_difference": 1.0})
        self.assertEqual(replies.adapter_checks[two], {"prompts": 1, "largest_difference": 1.0})

    def test_an_adapter_that_changes_nothing_stops_the_run(self):
        """Outside a pack, a failed check still stops the run, and no reply is handed back."""
        seen = []
        with tempfile.TemporaryDirectory() as tmp:
            dead = make_adapter(tmp, "dead", 8, effect=0.0)
            with self.assertRaises(RuntimeError) as caught:
                generate([{"prompt": "a", "adapter": dead}, "b"], "m", 5, on_chunk=seen.append)
        self.assertIn("did not change the model", str(caught.exception))
        self.assertEqual(seen, [])
        self.assertNotIn("generate", [c["call"] for c in self.vllm.CALLS])


def make_adapter(folder, name, rank, effect=None):
    """A folder with an adapter_config.json of this rank (and fake-effect.txt for the fake)."""
    path = os.path.join(folder, name)
    os.makedirs(path)
    with open(os.path.join(path, "adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump({"r": rank, "lora_alpha": rank}, f)
    if effect is not None:
        with open(os.path.join(path, "fake-effect.txt"), "w", encoding="utf-8") as f:
            f.write(str(effect))
    return path


class Stream(unittest.TestCase):
    """vllm_engine.chunks on a mocked vLLM 0.35 (LLM.enqueue and llm_engine.step): one stream of
    requests, handed back in chunks, in order, each prompt with its own limits and adapter."""

    class Params:  # pylint: disable=too-few-public-methods
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class Output:  # pylint: disable=too-few-public-methods
        """A finished request; a probe (logprobs asked) has its first token's log-probabilities,
        -1, -2, -3 ..., with the odd tokens moved by the adapter's effect."""

        def __init__(self, request_id, prompt, probe=False, moved=0.0):
            self.request_id, self.finished, self.prompt = request_id, True, prompt
            done = mock.Mock(text=prompt.upper(), token_ids=[1], finish_reason="length")
            done.stop_reason = None
            done.logprobs = None
            if probe:
                done.logprobs = [
                    {t: mock.Mock(logprob=-(t + 1) - moved * (t % 2)) for t in range(5)}
                ]
            self.outputs = [done]

    # how far each fake LoRA request moves the log-probabilities
    EFFECT = {"LORA": 1.0, "DEAD": 0.0}

    class LLM:
        """Finishes two requests a step, the newest first, so later replies come in first."""

        def __init__(self, events):
            self.events, self.waiting, self.number = events, [], 0
            self.llm_engine = self

        def enqueue(self, inputs, params, lora_request=None, use_tqdm=True):
            assert use_tqdm is False
            ids = []
            for n, given in enumerate(inputs):
                self.number += 1
                ids.append(f"{self.number}-abcd1234")
                lora = lora_request[n] if isinstance(lora_request, list) else lora_request
                each = params[n] if isinstance(params, list) else params
                probe = bool(each.kwargs.get("logprobs"))
                self.waiting.append((str(self.number), given["prompt"], probe, lora))
                self.events.append(
                    (
                        "probe" if probe else "add",
                        given["prompt"],
                        each.kwargs["max_tokens"],
                        each.kwargs.get("stop_token_ids"),
                        lora,
                    )
                )
            return ids

        def has_unfinished_requests(self):
            return bool(self.waiting)

        def abort_request(self, request_ids, internal=False):
            assert internal is True
            gone = {r.split("-", 1)[0] for r in request_ids}
            self.events.append(("abort", sorted(p for rid, p, _, _ in self.waiting if rid in gone)))
            self.waiting = [w for w in self.waiting if w[0] not in gone]

        oldest_first = False  # finish the oldest requests first instead

        def step(self):
            if self.oldest_first:
                done, self.waiting = list(reversed(self.waiting[:2])), self.waiting[2:]
            else:
                done, self.waiting = self.waiting[-2:], self.waiting[:-2]
            out = []
            for rid, prompt, probe, lora in reversed(done):
                self.events.append(("finish", prompt, probe))
                moved = Stream.EFFECT.get(lora, 0.0)
                out.append(Stream.Output(rid, prompt, probe, moved))
            return out

    oldest_first = False

    def run_stream(
        self, prompts, chunk_size, ahead, requests=None, info=None, keep_going=False
    ):  # pylint: disable=too-many-arguments
        from local_llm import vllm_engine  # pylint: disable=import-outside-toplevel

        events = []
        llm = self.LLM(events)
        llm.oldest_first = self.oldest_first
        sampling = vllm_engine.Sampling(self.Params, max_tokens=5, temperature=0.0)
        requests = {"/lora": "LORA"} if requests is None else requests
        with mock.patch.dict(os.environ, {vllm_engine.AHEAD_ENV: str(ahead)}):
            for first, replies in vllm_engine.chunks(
                llm, prompts, sampling, requests, chunk_size, info=info, keep_going=keep_going
            ):
                events.append(("chunk", first, [r.get("text", r.get("failed")) for r in replies]))
        return events

    def test_chunks_in_order_with_their_own_limits(self):
        prompts = [
            {"prompt": "a", "image": None, "max_tokens": 7, "stop_token_ids": [9]},
            {"prompt": "b", "image": None, "adapter": "/lora"},
            {"prompt": "c", "image": None, "max_tokens": 3},
            {"prompt": "d", "image": None},
            {"prompt": "e", "image": None, "adapter": "/lora", "max_tokens": 40},
        ]
        events = self.run_stream(prompts, chunk_size=2, ahead=1)
        added = [e[1:] for e in events if e[0] == "add"]
        self.assertEqual(
            added,
            [
                ("a", 7, [9], None),
                ("b", 5, None, "LORA"),
                ("c", 3, None, None),
                ("d", 5, None, None),
                ("e", 40, None, "LORA"),
            ],
        )
        chunks = [e[1:] for e in events if e[0] == "chunk"]
        self.assertEqual(chunks, [(0, ["A", "B"]), (2, ["C", "D"]), (4, ["E"])])

    def test_the_next_chunk_is_in_before_the_last_one_ends(self):
        """With room for the next chunk, it is added before the one before is handed back, so
        the engine never empties at a chunk's end."""
        prompts = [{"prompt": c, "image": None} for c in "abcdef"]
        events = self.run_stream(prompts, chunk_size=2, ahead=4)
        order = [e[1] if e[0] == "add" else f"chunk {e[1]}" for e in events]
        self.assertLess(order.index("c"), order.index("chunk 0"))
        self.assertLess(order.index("e"), order.index("chunk 2"))
        self.assertEqual(
            [e[2] for e in events if e[0] == "chunk"], [["A", "B"], ["C", "D"], ["E", "F"]]
        )

    def test_the_check_runs_alongside_generating(self):
        """The probes go in first and the prompts right behind them: replies finish before the
        check is in, no chunk is handed back until it is, and no probe is handed back as a
        reply. The check's record has the shape run.json keeps."""
        prompts = [
            {"prompt": "a", "image": None, "adapter": "/lora"},
            {"prompt": "b", "image": None},
            {"prompt": "c", "image": None, "adapter": "/lora"},
            {"prompt": "d", "image": None, "adapter": "/lora"},
        ]
        info = {"adapter_checks": None}
        events = self.run_stream(prompts, chunk_size=2, ahead=8, info=info)
        kinds = [e[0] for e in events]
        # every probe is added before any prompt, and no prompt waits for a probe to finish
        self.assertEqual(kinds[:8], ["probe"] * 4 + ["add"] * 4)
        finished = [(e[1], e[2]) for e in events if e[0] == "finish"]
        last_probe = max(i for i, (_, probe) in enumerate(finished) if probe)
        first_reply = min(i for i, (_, probe) in enumerate(finished) if not probe)
        self.assertLess(first_reply, last_probe)
        self.assertGreater(
            kinds.index("chunk"), max(i for i, e in enumerate(events) if e[0] == "finish" and e[2])
        )
        chunks = [e[1:] for e in events if e[0] == "chunk"]
        self.assertEqual(chunks, [(0, ["A", "B"]), (2, ["C", "D"])])
        self.assertEqual(
            info["adapter_checks"], {"/lora": {"prompts": 2, "largest_difference": 1.0}}
        )
        self.assertIn("adapters_checked_at", info["times"])
        self.assertIn("first_reply_at", info["times"])

    def test_a_failed_adapter_fails_only_its_own_prompts(self):
        """keep_going (a pack's): an adapter that fails the check has its prompts in the engine
        aborted and its later prompts never added; each comes back as {"failed": why}, and the
        other prompts are answered."""
        prompts = [
            {"prompt": "a", "image": None, "adapter": "/dead"},
            {"prompt": "b", "image": None},
            {"prompt": "c", "image": None, "adapter": "/dead"},
            {"prompt": "d", "image": None, "adapter": "/lora"},
            {"prompt": "e", "image": None},
            {"prompt": "f", "image": None, "adapter": "/dead"},
        ]
        self.oldest_first = True
        info = {"adapter_checks": None}
        events = self.run_stream(
            prompts,
            chunk_size=2,
            ahead=4,
            requests={"/dead": "DEAD", "/lora": "LORA"},
            info=info,
            keep_going=True,
        )
        self.assertIn(("abort", ["a", "c"]), events)
        self.assertNotIn("f", [e[1] for e in events if e[0] == "add"])
        chunks = {e[1]: e[2] for e in events if e[0] == "chunk"}
        self.assertEqual(chunks[0][1], "B")
        self.assertEqual((chunks[2][1], chunks[4][0]), ("D", "E"))
        for why in (chunks[0][0], chunks[2][0], chunks[4][1]):
            self.assertIn("the adapter /dead did not change the model", why)
        self.assertEqual(info["adapter_checks"]["/dead"], {"prompts": 2, "largest_difference": 0.0})
        # finishing the newest first, the adapter's prompts finish before its probes do: their
        # replies are still never handed back
        self.oldest_first = False
        events = self.run_stream(
            prompts,
            chunk_size=2,
            ahead=4,
            requests={"/dead": "DEAD", "/lora": "LORA"},
            keep_going=True,
        )
        finished = [e[1] for e in events if e[0] == "finish" and not e[2]]
        self.assertIn("a", finished)
        chunks = {e[1]: e[2] for e in events if e[0] == "chunk"}
        self.assertEqual([chunks[0][1], chunks[2][1], chunks[4][0]], ["B", "D", "E"])
        for why in (chunks[0][0], chunks[2][0], chunks[4][1]):
            self.assertIn("the adapter /dead did not change the model", why)

    def test_a_failed_adapter_stops_the_stream_without_keep_going(self):
        prompts = [
            {"prompt": "a", "image": None, "adapter": "/dead"},
            {"prompt": "b", "image": None},
        ]
        with self.assertRaises(RuntimeError) as caught:
            self.run_stream(prompts, chunk_size=1, ahead=4, requests={"/dead": "DEAD"})
        self.assertIn("did not change the model", str(caught.exception))

    def test_stream_off_checks_the_adapters_first(self):
        """Without the stream the check runs before generating, as it did before."""
        from local_llm import vllm_engine  # pylint: disable=import-outside-toplevel

        order = []

        def answer(inputs, params, lora_request=None, use_tqdm=True):  # pylint: disable=W0613
            probe = bool(params.kwargs.get("logprobs")) if not isinstance(params, list) else False
            order.append("probe" if probe else "generate")
            moved = 1.0 if probe and lora_request else 0.0
            return [self.Output(str(n), i["prompt"], probe, moved) for n, i in enumerate(inputs)]

        llm = mock.Mock(spec=["generate"])
        llm.generate.side_effect = answer
        sampling = vllm_engine.Sampling(self.Params, max_tokens=5)
        prompts = [{"prompt": "a", "image": None, "adapter": "/lora"}]
        info = {}
        with mock.patch.dict(os.environ, {vllm_engine.STREAM_ENV: "0"}):
            got = list(vllm_engine.chunks(llm, prompts, sampling, {"/lora": "LORA"}, 1, info=info))
        self.assertEqual(order, ["probe", "probe", "generate"])
        self.assertEqual([r["text"] for _, rs in got for r in rs], ["A"])
        self.assertEqual(
            info["adapter_checks"], {"/lora": {"prompts": 1, "largest_difference": 1.0}}
        )

    def test_stream_off_is_one_generate_call_per_chunk(self):
        from local_llm import vllm_engine  # pylint: disable=import-outside-toplevel

        llm = mock.Mock()
        llm.generate.side_effect = lambda inputs, params, lora_request=None: [
            self.Output(str(n), i["prompt"]) for n, i in enumerate(inputs)
        ]
        sampling = vllm_engine.Sampling(self.Params, max_tokens=5)
        prompts = [{"prompt": c, "image": None} for c in "abc"]
        with mock.patch.dict(os.environ, {vllm_engine.STREAM_ENV: "0"}):
            got = list(vllm_engine.chunks(llm, prompts, sampling, {}, 2))
        self.assertEqual(
            [(f, [r["text"] for r in rs]) for f, rs in got], [(0, ["A", "B"]), (2, ["C"])]
        )
        self.assertEqual(llm.generate.call_count, 2)
        llm.enqueue.assert_not_called()


class Refusals(unittest.TestCase):
    def test_unknown_backend(self):
        with self.assertRaises(ValueError):
            generate(["x"], "m", 5, backend="mlx")

    def test_bad_prompt(self):
        with self.assertRaises(ValueError):
            generate([{"text": "x"}], "m", 5)

    def test_adapter_without_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                generate([{"prompt": "x", "adapter": tmp}], "m", 5)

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
        self.poll = mock.patch.object(generation, "POLL_SECONDS", 0.05)
        self.poll.start()

    def tearDown(self):
        self.poll.stop()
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
        self.assertEqual([c["call"] for c in self.calls()], ["init", "enqueue"])

    def test_child_environment(self):
        generate(["x"], "m", 5)
        with open(self.seen, encoding="utf-8") as f:
            self.assertEqual(f.read().strip(), "PYTHONPATH=")
        env = self.calls()[1]["env"]
        self.assertEqual(env["LD_LIBRARY_PATH"], "/opt/python-3.12/lib" + os.pathsep + "/before")
        self.assertEqual(env["VIRTUAL_ENV"], self.venv)

    def test_chunks_come_back_while_it_runs(self):
        seen = []
        replies = generate(["a", "b", "c"], "m", 5, chunk_size=2, on_chunk=seen.append)
        self.assertEqual(
            [(c.start, [r.text for r in c]) for c in seen], [(0, ["A", "B"]), (2, ["C"])]
        )
        self.assertEqual(seen[1].engine, {"name": "vllm", "version": "0.0.fake"})
        self.assertEqual(len(replies), 3)
        self.assertEqual([c["call"] for c in self.calls()], ["init", "enqueue", "enqueue"])

    def test_chunks_finished_before_a_failure_are_kept(self):
        """The engine fails on its second chunk: the first was already handed over."""
        seen = []
        with mock.patch.dict(os.environ, {"FAKE_VLLM_FAIL_AFTER": "1"}):
            with self.assertRaises(RuntimeError) as caught:
                generate(["a", "b", "c"], "m", 5, chunk_size=2, on_chunk=seen.append)
        self.assertEqual([[r.text for r in c] for c in seen], [["A", "B"]])
        self.assertIn("after 1 of 2 chunks", str(caught.exception))

    def test_adapter_goes_through_the_request(self):
        adapter = make_adapter(self.tmp.name, "one", 64)
        replies = generate([{"prompt": "a", "adapter": adapter}], "m", 5)
        self.assertEqual(replies[0].text, "A +lora adapter-1")
        self.assertEqual(replies.engine_args["max_lora_rank"], 64)
        self.assertEqual(replies.adapter_checks[adapter]["prompts"], 1)

    def test_a_failed_engine_raises(self):
        with mock.patch.dict(os.environ, {"LOCAL_LLM_VLLM_ARGS": "[1]"}):
            with self.assertRaises(RuntimeError):
                generate(["x"], "m", 5)


if __name__ == "__main__":
    unittest.main()
