"""Tests for reproducibility manifests, hashes, and run metadata."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import unittest

import config
import run_logging


class HashTests(unittest.TestCase):
    def test_sha256_text_matches_hashlib(self):
        text = "EmpathyRAG — evidence-grounded support"
        self.assertEqual(
            run_logging.sha256_text(text),
            hashlib.sha256(text.encode("utf-8")).hexdigest(),
        )

    def test_sha256_file_matches_hashlib(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "corpus.csv")
            with open(path, "wb") as handle:
                handle.write(b"a,b\n1,2\n")
            expected = hashlib.sha256(b"a,b\n1,2\n").hexdigest()
            self.assertEqual(run_logging.sha256_file(path), expected)

    def test_prompt_hashes_cover_every_prompt_block(self):
        hashes = run_logging.prompt_hashes()
        self.assertEqual(
            hashes["system_prompt"], run_logging.sha256_text(config.SYSTEM_PROMPT)
        )
        self.assertEqual(
            hashes["context_block"], run_logging.sha256_text(config.CONTEXT_BLOCK)
        )
        self.assertEqual(hashes["combined"], run_logging.sha256_text(
            "\n".join(
                [config.SYSTEM_PROMPT, config.CONTEXT_BLOCK, config.CONTEXT_USAGE_NOTE]
            )
        ))

    def test_corpus_hashes_flag_missing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            present = os.path.join(tmp, "present.csv")
            with open(present, "wb") as handle:
                handle.write(b"text\nhello\n")
            hashes = run_logging.corpus_hashes(
                files=("present.csv", "missing.csv"), project_root=tmp
            )
            self.assertEqual(hashes["present.csv"]["status"], "present")
            self.assertEqual(hashes["present.csv"]["bytes"], len(b"text\nhello\n"))
            self.assertEqual(hashes["missing.csv"]["status"], "missing")


class RunIdTests(unittest.TestCase):
    def test_run_id_is_readable_and_collision_resistant(self):
        first = run_logging.make_run_id("eval")
        second = run_logging.make_run_id("eval")
        self.assertRegex(first, r"^eval-\d{8}T\d{6}Z-[0-9a-f]{6}$")
        self.assertNotEqual(first, second)

    def test_config_snapshot_is_json_serialisable(self):
        snapshot = run_logging.config_snapshot()
        self.assertIn("MODEL_ID", snapshot)
        self.assertIn("AUTO_EVAL_SEEDS", snapshot)
        json.dumps(snapshot)  # must not raise

    def test_package_versions_reports_installed_and_missing(self):
        versions = run_logging.package_versions(("pandas", "not-a-real-package-xyz"))
        self.assertNotEqual(versions["pandas"], "not installed")
        self.assertEqual(versions["not-a-real-package-xyz"], "not installed")


class RunContextTests(unittest.TestCase):
    def test_manifest_records_start_finish_outputs_and_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = run_logging.RunContext(
                kind="unit_test",
                output_dir=tmp,
                seeds=[42],
                argv=["--limit", "1"],
                prefix="test",
                manifest_name="test_run.json",
                extra={"note": "synthetic"},
            )
            manifest = run.start()
            self.assertEqual(manifest["status"], "running")
            self.assertEqual(manifest["run_id"], run.run_id)
            self.assertEqual(manifest["seeds"], [42])
            self.assertEqual(manifest["argv"], ["--limit", "1"])
            self.assertEqual(manifest["note"], "synthetic")
            self.assertIn("python", manifest["environment"])
            self.assertIn("packages", manifest["environment"])
            self.assertIn("combined", manifest["prompt_hashes"])
            self.assertTrue(manifest["corpus_hashes"])

            run.update(progress="half")
            finished = run.finish(
                status="complete",
                outputs=["results.csv"],
                rows=3,
            )
            self.assertEqual(finished["status"], "complete")
            self.assertEqual(finished["progress"], "half")
            self.assertEqual(finished["outputs"], ["results.csv"])
            self.assertIsNotNone(finished["finished_at"])

            path = os.path.join(tmp, "test_run.json")
            stored = run_logging.read_manifest(path)
            self.assertEqual(stored["run_id"], run.run_id)
            self.assertEqual(stored["status"], "complete")
            self.assertEqual(stored["rows"], 3)

            log_path = os.path.join(tmp, "run.log")
            self.assertTrue(os.path.isfile(log_path))
            with open(log_path, encoding="utf-8") as handle:
                log_text = handle.read()
            self.assertIn(run.run_id, log_text)
            self.assertIn("finished", log_text)

    def test_json_safe_handles_nested_non_json_values(self):
        payload = run_logging._json_safe(
            {"values": [1, {"ok": True, "bad": object()}], "tuple": (1, 2)}
        )
        json.dumps(payload)
        self.assertEqual(payload["tuple"], [1, 2])
        self.assertTrue(isinstance(payload["values"][1]["bad"], str))

    def test_run_id_format_is_stable_in_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = run_logging.RunContext(kind="unit_test", output_dir=tmp, prefix="x")
            manifest = run.start()
            run.finish()
            self.assertRegex(manifest["run_id"], re.compile(r"^x-\d{8}T\d{6}Z-[0-9a-f]{6}$"))


if __name__ == "__main__":
    unittest.main()
