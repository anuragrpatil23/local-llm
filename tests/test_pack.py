"""A pack (local_llm.pack): several jobs' generate() calls answered by one engine.

Each "job" here is a thread calling generate() with LOCAL_LLM_PACK_DIR set, as labbook runs each
job of a pack as its own process; the server then answers what they handed in. vLLM is the fake
in tests/fake_engine, run in a venv as on Minerva.

Run: python3 -m unittest discover -s tests
"""

import glob
import json
import os
import shutil
import stat
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FAKE = os.path.join(HERE, "fake_engine")
sys.path.insert(0, os.path.dirname(HERE))

from local_llm import generation, pack  # pylint: disable=wrong-import-position
from local_llm import generate  # pylint: disable=wrong-import-position


class Job(threading.Thread):
    """One job of a pack: generate() on its prompts, its chunks kept as they come."""

    def __init__(self, prompts, model="m", max_tokens=5, **kwargs):
        super().__init__(daemon=True)
        self.args = (prompts, model, max_tokens)
        self.kwargs = kwargs
        self.chunks = []
        self.replies = None
        self.error = None

    def run(self):
        try:
            self.replies = generate(*self.args, on_chunk=self.chunks.append, **self.kwargs)
        except RuntimeError as error:
            self.error = error


class InVenv(unittest.TestCase):
    """A pack's server in a fake generation venv: the setting and helpers."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.venv = os.path.join(self.tmp.name, "venv")
        os.makedirs(os.path.join(self.venv, "bin"))
        python = os.path.join(self.venv, "bin", "python")
        with open(python, "w", encoding="utf-8") as f:
            f.write(f'#!/bin/sh\nPYTHONPATH="{FAKE}" exec "{sys.executable}" "$@"\n')
        os.chmod(python, os.stat(python).st_mode | stat.S_IXUSR)
        self.log = os.path.join(self.tmp.name, "calls.jsonl")
        self.dir = os.path.join(self.tmp.name, "pack")
        self.env = mock.patch.dict(
            os.environ,
            {
                generation.VENV_ENV: self.venv,
                generation.PACK_ENV: self.dir,
                "FAKE_VLLM_LOG": self.log,
            },
        )
        self.env.start()
        self.poll = mock.patch.object(generation, "POLL_SECONDS", 0.02)
        self.poll.start()

    def tearDown(self):
        self.poll.stop()
        self.env.stop()
        self.tmp.cleanup()

    def calls(self):
        with open(self.log, encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    def handed_in(self, jobs):
        """Start the jobs one after another (their order is the pack's), and give the request
        folders once each has handed its request in."""
        folders = []
        for job in jobs:
            job.start()
            for _ in range(500):
                ready = sorted(glob.glob(os.path.join(self.dir, "request-*", generation.READY)))
                new = [os.path.dirname(r) for r in ready if os.path.dirname(r) not in folders]
                if new:
                    folders += new
                    break
                time.sleep(0.01)
        self.assertEqual(len(folders), len(jobs))
        return folders

    def serve(self, folders):
        summary = os.path.join(self.tmp.name, "summary.json")
        answered = pack.serve(folders, summary)
        with open(summary, encoding="utf-8") as f:
            return answered, json.load(f)

    def finish(self, jobs):
        for job in jobs:
            job.join(10)
            self.assertFalse(job.is_alive())


class Pack(InVenv):
    """A pack in a fake generation venv."""

    def test_one_engine_answers_every_job_in_order(self):
        """Two jobs, each with its own reply limit and chunk size: one engine, their prompts one
        list in the jobs' order, each prompt with its own job's limit, and each job given its
        own replies at its own chunk size."""
        first = Job(["a", "b", "c"], max_tokens=5, chunk_size=2, stop_token_ids=[99])
        second = Job(["d e", "f"], max_tokens=40, chunk_size=1)
        folders = self.handed_in([first, second])
        with mock.patch.dict(os.environ, {"LOCAL_LLM_VLLM_BATCH": "1"}):
            answered, summary = self.serve(folders)
        self.finish([first, second])
        self.assertTrue(answered)
        calls = self.calls()
        # the engine's chunks are the smallest any job asked for: one prompt (added one a time)
        self.assertEqual([c["call"] for c in calls], ["init"] + ["enqueue"] * 5)
        self.assertEqual(calls[0]["kwargs"]["max_model_len"], 2 + 40)
        self.assertEqual([p for c in calls[1:] for p in c["prompts"]], ["a", "b", "c", "d e", "f"])
        limits = [p["max_tokens"] for c in calls[1:] for p in c["each_params"]]
        self.assertEqual(limits, [5, 5, 5, 40, 40])
        stops = [p["stop_token_ids"] for c in calls[1:] for p in c["each_params"]]
        self.assertEqual(stops, [[99], [99], [99], None, None])
        self.assertIsNone(first.error)
        self.assertEqual([r.text for r in first.replies], ["A", "B", "C"])
        self.assertEqual([c.start for c in first.chunks], [0, 2])
        self.assertEqual([r.text for r in second.replies], ["D E", "F"])
        self.assertEqual([c.start for c in second.chunks], [0, 1])
        self.assertEqual(second.replies.engine, {"name": "vllm", "version": "0.0.fake"})
        self.assertEqual(summary["groups"][0]["prompts"], 5)
        self.assertEqual(summary["groups"][0]["requests"], 2)
        self.assertIsNotNone(summary["groups"][0]["engine_ready_seconds"])
        for folder in folders:
            self.assertTrue(os.path.exists(os.path.join(folder, generation.DONE)))

    def test_pictures_are_read_where_they_were_written(self):
        job = Job([{"prompt": "a", "image": Image.new("RGB", (6, 3))}, "b"])
        answered, _ = self.serve(self.handed_in([job]))
        self.finish([job])
        self.assertTrue(answered)
        self.assertEqual([r.text for r in job.replies], ["A +image 6x3", "B"])

    def test_a_stopped_engine_keeps_the_jobs_that_finished(self):
        """The engine stops on its second batch, the second chunk: the first job's replies were
        all in the first chunk, so it is whole; the second job gets an error naming the stop."""
        first = Job(["a", "b"], chunk_size=2)
        second = Job(["c", "d"], chunk_size=2)
        folders = self.handed_in([first, second])
        with mock.patch.dict(
            os.environ, {"FAKE_VLLM_FAIL_AFTER": "1", "LOCAL_LLM_VLLM_BATCH": "2"}
        ):
            answered, summary = self.serve(folders)
        self.finish([first, second])
        self.assertFalse(answered)
        self.assertIsNone(first.error)
        self.assertEqual([r.text for r in first.replies], ["A", "B"])
        self.assertIn("the pack's engine stopped after 0 of 1 chunks", str(second.error))
        self.assertIn("exit status", summary["groups"][0]["error"])
        with open(os.path.join(folders[1], generation.FAILED), encoding="utf-8") as f:
            self.assertIn("vLLM", f.read())

    def test_copies_of_one_adapter_share_a_slot(self):
        """Two jobs, each with its own copy of the same adapter: one LoRA slot, and each job's
        adapter check is reported under its own copy's folder."""
        one = make_adapter(self.tmp.name, "copy-one", 16)
        two = os.path.join(self.tmp.name, "copy-two")
        shutil.copytree(one, two)
        first = Job([{"prompt": "a", "adapter": one}])
        second = Job([{"prompt": "b", "adapter": two}, "c"])
        answered, _ = self.serve(self.handed_in([first, second]))
        self.finish([first, second])
        self.assertTrue(answered)
        args = self.calls()[0]["kwargs"]
        self.assertEqual(args["max_loras"], 1)
        self.assertEqual([r.text for r in second.replies], ["B +lora adapter-1", "C"])
        self.assertEqual(list(first.replies.adapter_checks), [one])
        self.assertEqual(list(second.replies.adapter_checks), [two])

    def test_another_model_gets_its_own_engine(self):
        first = Job(["a"], model="m1")
        second = Job(["b"], model="m2")
        answered, summary = self.serve(self.handed_in([first, second]))
        self.finish([first, second])
        self.assertTrue(answered)
        inits = [c["kwargs"]["model"] for c in self.calls() if c["call"] == "init"]
        self.assertEqual(inits, ["m1", "m2"])
        self.assertEqual([g["model"] for g in summary["groups"]], ["m1", "m2"])
        self.assertEqual((first.replies[0].text, second.replies[0].text), ("A", "B"))


class EarlyStart(InVenv):
    """An engine started before the jobs hand their requests in (pack.serve_early)."""

    def setUp(self):
        super().setUp()
        self.model = os.path.join(self.tmp.name, "model")
        os.makedirs(self.model)
        with open(os.path.join(self.model, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"vision_config": {}, "text_config": {"max_position_embeddings": 1000}}, f)
        self.round = os.path.join(self.tmp.name, "work", "round-1")
        self.summary = os.path.join(self.tmp.name, "work", "round-1.json")
        self.answered = None

    def start_early(self, adapters=()):
        """serve_early in a thread, as labbook.packrun starts it before the jobs hand in."""
        os.makedirs(os.path.dirname(self.round), exist_ok=True)
        plan = os.path.join(self.tmp.name, "work", "early.json")
        with open(plan, "w", encoding="utf-8") as f:
            json.dump({"model": self.model, "adapters": list(adapters)}, f)

        def run():
            self.answered = pack.serve_early(plan, self.round, self.summary)

        server = threading.Thread(target=run, daemon=True)
        server.start()
        return server

    def give_round(self, server, folders):
        """Write the round file, as labbook.packrun does, and wait for the server to end."""
        with open(self.round, "w", encoding="utf-8") as f:
            json.dump({"folders": folders}, f)
        server.join(20)
        self.assertFalse(server.is_alive())
        with open(self.summary, encoding="utf-8") as f:
            return json.load(f)

    def test_the_engine_starts_before_the_requests_and_answers_them(self):
        """The engine is started from the plan while the jobs build their prompts; it then
        answers them as one engine of their own would, adapter and pictures included."""
        adapter = make_adapter(self.tmp.name, "adapter", 16)
        copy = os.path.join(self.tmp.name, "copy")
        shutil.copytree(adapter, copy)
        server = self.start_early([adapter])
        for _ in range(500):  # the engine starts with no request handed in yet
            if any(c["call"] == "init" for c in (self.calls() if os.path.exists(self.log) else [])):
                break
            time.sleep(0.01)
        first = Job(
            [{"prompt": "a", "adapter": copy}, {"prompt": "b", "image": Image.new("RGB", (4, 2))}],
            model=self.model,
            chunk_size=1,
        )
        second = Job(["c d"], model=self.model, max_tokens=7)
        summary = self.give_round(server, self.handed_in([first, second]))
        self.finish([first, second])
        self.assertTrue(self.answered)
        calls = self.calls()
        self.assertEqual([c["call"] for c in calls].count("init"), 1)
        args = calls[0]["kwargs"]
        self.assertEqual(args["max_model_len"], 1000)
        self.assertEqual(args["limit_mm_per_prompt"], {"image": 1})
        self.assertEqual((args["max_loras"], args["max_lora_rank"]), (1, 16))
        self.assertEqual([r.text for r in first.replies], ["A +lora adapter-1", "B +image 4x2"])
        self.assertEqual([r.text for r in second.replies], ["C D"])
        self.assertEqual(list(first.replies.adapter_checks), [copy])
        group = summary["groups"][0]
        self.assertTrue(group["early"])
        self.assertTrue(summary["early"]["used"])
        self.assertEqual(group["prompts"], 3)
        self.assertIsNotNone(group["early_engine_loaded_seconds"])

    def test_an_adapter_that_fails_its_check_fails_only_its_own_requests(self):
        """The early engine, as labbook runs it: one job's adapter changes nothing. Its request
        gets FAILED with the check's message (the job ends with that error); the other jobs,
        on another adapter and on none, are answered whole, and no probe is written as a
        reply. The summary names the adapter and has the times."""
        good = make_adapter(self.tmp.name, "good", 16)
        dead = make_adapter(self.tmp.name, "dead", 16)
        with open(os.path.join(dead, "fake-effect.txt"), "w", encoding="utf-8") as f:
            f.write("0.0")
        with open(os.path.join(dead, "adapter_model.safetensors"), "wb") as f:
            f.write(b"other weights")  # not a copy of good, so a slot of its own
        server = self.start_early([good, dead])
        first = Job([{"prompt": "a", "adapter": good}, "b"], model=self.model, chunk_size=1)
        broken = Job(
            [{"prompt": "c", "adapter": dead}, {"prompt": "d", "adapter": dead}],
            model=self.model,
        )
        last = Job(["e f"], model=self.model)
        summary = self.give_round(server, self.handed_in([first, broken, last]))
        self.finish([first, broken, last])
        self.assertTrue(self.answered)
        self.assertIsNone(first.error)
        self.assertEqual([r.text for r in first.replies], ["A +lora adapter-1", "B"])
        self.assertEqual(
            first.replies.adapter_checks, {good: {"prompts": 1, "largest_difference": 1.0}}
        )
        self.assertEqual([r.text for r in last.replies], ["E F"])
        self.assertIn(f"the adapter {dead} did not change the model", str(broken.error))
        self.assertIsNone(broken.replies)
        calls = self.calls()
        self.assertNotIn("generate", [c["call"] for c in calls])
        self.assertEqual(calls[1]["params"]["max_tokens"], 1)  # the probes first
        group = summary["groups"][0]
        self.assertIsNone(group["error"])
        self.assertEqual(group["failed_adapters"], [dead])
        # what the check found reaches the summary too, not only each request's engine.json
        self.assertEqual(
            group["adapter_checks"],
            {
                good: {"prompts": 1, "largest_difference": 1.0},
                dead: {"prompts": 2, "largest_difference": 0.0},
            },
        )
        for name in (
            "reading_prompts_seconds",
            "adding_prompts_seconds",
            "writing_request_seconds",
            "engine_ready_seconds",
            "generating_began_seconds",
            "all_prompts_added_seconds",
            "adapters_checked_seconds",
            "first_reply_seconds",
            "first_chunk_seconds",
        ):
            self.assertIsNotNone(group[name], name)
        self.assertLessEqual(group["engine_ready_seconds"], group["first_chunk_seconds"])
        self.assertEqual(group["engine_ready_seconds"], group["generating_began_seconds"])

    def test_requests_it_does_not_fit_get_an_engine_of_their_own(self):
        """Another model than the plan's: the early engine is stopped, and the requests are
        answered as without an early start."""
        server = self.start_early()
        job = Job(["a"], model="elsewhere")
        summary = self.give_round(server, self.handed_in([job]))
        self.finish([job])
        self.assertTrue(self.answered)
        inits = [c["kwargs"]["model"] for c in self.calls() if c["call"] == "init"]
        self.assertEqual(inits, [self.model, "elsewhere"])
        self.assertEqual(job.replies[0].text, "A")
        self.assertFalse(summary["groups"][0]["early"])
        self.assertIn("another model", summary["early"]["notes"][0])

    def test_no_requests_stops_the_engine(self):
        """Every job ended before handing a request in: the engine is stopped, nothing asked."""
        with mock.patch.dict(os.environ, {"FAKE_VLLM_LOAD_SECONDS": "0.3"}):
            server = self.start_early()
            summary = self.give_round(server, [])
        self.assertTrue(self.answered)
        self.assertEqual(summary["groups"], [])
        self.assertNotIn("generate", [c["call"] for c in self.calls()])

    def test_a_prompt_that_does_not_fit_max_model_len_is_never_handed_back(self):
        """A prompt whose length and reply limit pass the early engine's max_model_len would
        have its reply cut short: the run stops before that chunk is handed back."""
        with mock.patch.dict(os.environ, {pack.MAX_LEN_ENV: "8"}):
            server = self.start_early()
            fits = Job(["a"], model=self.model, max_tokens=6)
            too_long = Job(["a b c"], model=self.model, max_tokens=6)
            summary = self.give_round(server, self.handed_in([fits, too_long]))
        self.finish([fits, too_long])
        self.assertFalse(self.answered)
        self.assertIn("does not fit the early engine", summary["groups"][0]["error"])
        self.assertIsNotNone(too_long.error)


class PromptSampling(unittest.TestCase):
    """vllm_engine in this process: a prompt's own sampling settings."""

    def setUp(self):
        sys.path.insert(0, FAKE)
        for name in ("vllm", "transformers"):
            sys.modules.pop(name, None)

    def tearDown(self):
        sys.path.remove(FAKE)
        for name in ("vllm", "transformers"):
            sys.modules.pop(name, None)

    def test_own_limits_per_prompt_and_in_max_model_len(self):
        from local_llm import vllm_engine  # pylint: disable=import-outside-toplevel

        prompts = [
            {"prompt": "a b", "image": None, "adapter": None, "max_tokens": 9},
            {"prompt": "c", "image": None, "adapter": None},
        ]
        replies, info = vllm_engine.run(prompts, model="m", max_tokens=4)
        self.assertEqual(info["args"]["max_model_len"], 2 + 9)
        import vllm  # pylint: disable=import-outside-toplevel

        each = vllm.CALLS[1]["each_params"]
        self.assertEqual([p["max_tokens"] for p in each], [9, 4])
        self.assertEqual(len(replies), 2)


def make_adapter(folder, name, rank):
    """A folder with an adapter_config.json of this rank and a few weight bytes."""
    path = os.path.join(folder, name)
    os.makedirs(path)
    with open(os.path.join(path, "adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump({"r": rank, "lora_alpha": rank}, f)
    with open(os.path.join(path, "adapter_model.safetensors"), "wb") as f:
        f.write(b"weights")
    return path


if __name__ == "__main__":
    unittest.main()
