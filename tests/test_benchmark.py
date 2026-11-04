from collections import Counter
from os.path import commonprefix
import unittest
from unittest.mock import patch

from rift.benchmark import MODEL, make_trials, run_benchmark


class FakeOllama:
    base_url = "http://localhost:11434"

    def __init__(self, answers, *, include_cache_counts=True, incorrect_repeats=False):
        self.answers = answers
        self.include_cache_counts = include_cache_counts
        self.incorrect_repeats = incorrect_repeats
        self.previous_prompt = ""
        self.requests = Counter()

    def request(self, path, payload=None):
        self.requests[path] += 1
        if path == "/api/version":
            return {"version": "0.40.10"}
        if path in ("/api/tags", "/api/ps"):
            return {"models": [{"name": MODEL, "digest": "fake-digest"}]}

        prompt = payload["prompt"]
        prompt_tokens = len(prompt) // 4
        cached_tokens = min(len(commonprefix((prompt, self.previous_prompt))) // 4, prompt_tokens - 1)
        if prompt == self.previous_prompt and self.incorrect_repeats:
            answer = "BAD"
        else:
            answer = self.answers.get(prompt, "OK")
        self.previous_prompt = prompt
        result = {
            "done": True,
            "response": f" {answer}\n",
            "context": [1] * prompt_tokens,
            "prompt_eval_count": prompt_tokens,
            "prompt_eval_duration": (prompt_tokens - cached_tokens) * 100_000,
            "eval_count": 3,
            "eval_duration": 3_000_000,
        }
        if self.include_cache_counts:
            result["prompt_eval_cached_count"] = cached_tokens
        return result


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.run_id = "fixture"
        self.repetitions = 3
        self.records = 80
        self.seed = 42

    def _run(self, *, explicit_run_id=False, **kwargs):
        answers = {}
        for index in range(self.repetitions):
            for trial in make_trials(self.run_id, index, self.records, self.seed):
                answers[trial.prompt] = trial.expected
                if trial.followup is not None:
                    answers[trial.followup] = trial.followup_expected
        client = FakeOllama(answers, **kwargs)
        with patch("rift.benchmark.secrets.token_hex", return_value=self.run_id) as token_hex:
            report = run_benchmark(
                client, MODEL, self.repetitions, self.records, 4096, self.seed,
                run_id=self.run_id if explicit_run_id else None,
            )
            self.assertEqual(token_hex.called, not explicit_run_id)
        self.assertEqual(client.requests["/api/generate"], 1 + 7 * self.repetitions)
        return report

    def test_trials_preserve_registry_while_changing_the_retrieval_answer(self):
        trials = make_trials(self.run_id, 0, self.records, self.seed)
        namespaces = {trial.prompt.splitlines()[0] for trial in trials}
        self.assertEqual(len(namespaces), 3)
        self.assertEqual(trials, make_trials(self.run_id, 0, self.records, self.seed))
        retrieval = trials[1]
        self.assertEqual(retrieval.prompt.splitlines()[:-1], retrieval.followup.splitlines()[:-1])
        self.assertNotEqual(retrieval.expected, retrieval.followup_expected)

    def test_reports_confirmed_hits_and_paired_prefill_speedups(self):
        report = self._run()
        long = report["summary"]["long_retrieval"]
        self.assertEqual(long["verified_identical_prompt_pairs"], self.repetitions)
        self.assertGreater(long["median_identical_prompt_prefill_speedup"], 10)
        self.assertEqual(long["conditions"]["shared_prefix_new_query"]["confirmed_hits"], self.repetitions)
        self.assertTrue(all(row["exact_match"] for row in report["samples"]))
        self.assertTrue(all(row["decode_tokens_per_second"] == 1000 for row in report["samples"]))

    def test_missing_telemetry_leaves_speedup_unverified(self):
        report = self._run(include_cache_counts=False)
        self.assertTrue(all(row["observed_cache"] == "unverified" for row in report["samples"]))
        self.assertIsNone(report["summary"]["long_retrieval"]["median_identical_prompt_prefill_speedup"])

    def test_run_id_reproduces_prompt_bytes_for_isolated_comparisons(self):
        first = self._run()
        second = self._run(explicit_run_id=True)
        self.assertEqual(first["run_id"], second["run_id"])
        self.assertEqual(
            [row["prompt_sha256"] for row in first["samples"]],
            [row["prompt_sha256"] for row in second["samples"]],
        )

    def test_output_regression_excludes_paired_wall_speedup(self):
        report = self._run(incorrect_repeats=True)
        long = report["summary"]["long_retrieval"]
        self.assertEqual(long["conditions"]["identical_repeat"]["exact_matches"], 0)
        self.assertIsNone(long["median_identical_prompt_wall_speedup_with_exact_output"])


if __name__ == "__main__":
    unittest.main()
