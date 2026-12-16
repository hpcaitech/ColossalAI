"""Offline file-integrity tests; no torch, model download, or accelerator required."""

import copy
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "language" / "qwen3_moe" / "model_manifest.py"
spec = importlib.util.spec_from_file_location("model_manifest", SCRIPT)
manifest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manifest)


class ModelManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "snapshot"
        self.root.mkdir()
        (self.root / "config.json").write_bytes(b"{}")
        (self.root / "nested").mkdir()
        (self.root / "nested" / "model-00001.safetensors").write_bytes(b"weights")

    def create(self, **kwargs):
        return manifest.create_manifest(self.root, "Qwen/Qwen3-30B-A3B", "fixed-revision", **kwargs)

    def cli(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True)

    def write_tsv(self, rows, header=None):
        source = Path(self.temp.name) / "MANIFEST.tsv"
        if header is None:
            header = ["type", "repo", "revision", "path", "bytes", "sha256", "hub_check"]
        with source.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(header)
            writer.writerows(rows)
        return source

    def test_records_exact_file_bytes_and_relative_sorted_paths(self):
        result = self.create()
        self.assertEqual(result["schema_version"], 1)
        self.assertEqual(result["model_id"], "Qwen/Qwen3-30B-A3B")
        self.assertEqual(result["revision"], "fixed-revision")
        self.assertEqual(
            result["files"],
            [
                {"path": "config.json", "size": 2, "sha256": hashlib.sha256(b"{}").hexdigest()},
                {
                    "path": "nested/model-00001.safetensors",
                    "size": 7,
                    "sha256": hashlib.sha256(b"weights").hexdigest(),
                },
            ],
        )
        self.assertNotIn(str(self.root), json.dumps(result))

    def test_file_timestamps_do_not_change_manifest(self):
        before = self.create()
        os.utime(self.root / "config.json", (1234567890, 1234567890))
        self.assertEqual(self.create(), before)

    def test_create_cli_excludes_existing_output_inside_snapshot(self):
        output = self.root / "manifest.json"
        for _ in range(2):
            process = self.cli(
                "create", "--root", self.root, "--model-id", "qwen", "--revision", "rev", "--output", output
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            data = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(
                [item["path"] for item in data["files"]], ["config.json", "nested/model-00001.safetensors"]
            )

    def test_follows_file_symlink_used_by_huggingface_snapshots(self):
        blob = Path(self.temp.name) / "blob"
        blob.write_bytes(b"external cached weights")
        link = self.root / "cached.safetensors"
        try:
            link.symlink_to(blob)
        except OSError as error:
            self.skipTest(f"OS does not permit creating a file symlink: {error}")
        entry = next(item for item in self.create()["files"] if item["path"] == link.name)
        self.assertEqual(entry["sha256"], hashlib.sha256(blob.read_bytes()).hexdigest())
        self.assertNotIn(str(blob), json.dumps(entry))

    def test_directory_read_error_fails_instead_of_omission(self):
        with patch.object(manifest.os, "scandir", side_effect=PermissionError("denied")):
            with self.assertRaises(PermissionError):
                self.create()

    def test_broken_symlink_fails_instead_of_omission(self):
        link = self.root / "broken"
        try:
            link.symlink_to(self.root / "absent")
        except OSError as error:
            self.skipTest(f"OS does not permit creating a file symlink: {error}")
        with self.assertRaises(FileNotFoundError):
            self.create()

    def test_empty_or_missing_root_fails(self):
        with self.assertRaises(FileNotFoundError):
            manifest.create_manifest(self.root / "absent", "qwen", "rev")
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaises(ValueError):
                manifest.create_manifest(empty, "qwen", "rev")

    def test_comparison_reports_metadata_missing_added_and_changed_files(self):
        expected = self.create()
        actual = copy.deepcopy(expected)
        actual["revision"] = "different-revision"
        actual["model_id"] = "different-model"
        actual["files"][0]["sha256"] = "0" * 64
        actual["files"][0]["size"] = 99
        actual["files"][1]["path"] = "extra.safetensors"
        result = manifest.compare_manifests(expected, actual)
        self.assertFalse(result["match"])
        self.assertEqual({item["field"] for item in result["metadata_mismatches"]}, {"model_id", "revision"})
        self.assertEqual(result["missing_files"], ["nested/model-00001.safetensors"])
        self.assertEqual(result["unexpected_files"], ["extra.safetensors"])
        self.assertEqual([item["path"] for item in result["changed_files"]], ["config.json"])

    def test_comparison_ignores_optional_timestamps_and_file_order(self):
        expected = self.create()
        actual = copy.deepcopy(expected)
        actual["created_at"] = "ignored"
        actual["files"].reverse()
        self.assertTrue(manifest.compare_manifests(expected, actual)["match"])

    def test_rejects_ambiguous_or_malformed_manifests(self):
        for path in ("/absolute", "../escape", "x/../escape", "C:/absolute", "a\\b", "a//b", "./file", "a/\x00b"):
            malformed = self.create()
            malformed["files"][0]["path"] = path
            with self.subTest(path=path), self.assertRaises(ValueError):
                manifest.compare_manifests(malformed, self.create())
        for field, value in (("sha256", "abc"), ("size", -1), ("size", True)):
            malformed = self.create()
            malformed["files"][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                manifest.compare_manifests(malformed, self.create())
        malformed = self.create()
        malformed["files"].append(copy.deepcopy(malformed["files"][0]))
        with self.assertRaises(ValueError):
            manifest.compare_manifests(malformed, self.create())

    def test_compare_cli_exit_codes_and_report(self):
        expected = Path(self.temp.name) / "expected.json"
        actual = Path(self.temp.name) / "actual.json"
        report = Path(self.temp.name) / "report.json"
        expected.write_text(json.dumps(self.create()), encoding="utf-8")
        actual.write_bytes(expected.read_bytes())
        process = self.cli("compare", "--expected", expected, "--actual", actual, "--output", report)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertTrue(json.loads(report.read_text(encoding="utf-8"))["match"])
        changed = self.create()
        changed["revision"] = "other-rev"
        actual.write_text(json.dumps(changed), encoding="utf-8")
        process = self.cli("compare", "--expected", expected, "--actual", actual, "--output", report)
        self.assertEqual(process.returncode, 1, process.stderr)
        self.assertFalse(json.loads(report.read_text(encoding="utf-8"))["match"])
        actual.write_text("not json", encoding="utf-8")
        process = self.cli("compare", "--expected", expected, "--actual", actual)
        self.assertEqual(process.returncode, 2)

    def test_comparison_refuses_to_overwrite_input_manifest(self):
        expected = Path(self.temp.name) / "expected.json"
        actual = Path(self.temp.name) / "actual.json"
        contents = json.dumps(self.create())
        expected.write_text(contents, encoding="utf-8")
        actual.write_text(contents, encoding="utf-8")
        for output in (expected, actual):
            with self.subTest(output=output.name):
                process = self.cli("compare", "--expected", expected, "--actual", actual, "--output", output)
                self.assertEqual(process.returncode, 2)
                self.assertEqual(output.read_text(encoding="utf-8"), contents)

    def test_input_error_replaces_previous_success_report(self):
        expected = Path(self.temp.name) / "expected.json"
        actual = Path(self.temp.name) / "actual.json"
        report = Path(self.temp.name) / "report.json"
        contents = json.dumps(self.create())
        expected.write_text(contents, encoding="utf-8")
        actual.write_text(contents, encoding="utf-8")
        args = ("compare", "--expected", expected, "--actual", actual, "--output", report)
        success = self.cli(*args)
        self.assertEqual(success.returncode, 0, success.stderr)
        self.assertTrue(json.loads(report.read_text(encoding="utf-8"))["match"])
        actual.write_text("not json", encoding="utf-8")
        failure = self.cli(*args)
        self.assertEqual(failure.returncode, 2, failure.stderr)
        result = json.loads(report.read_text(encoding="utf-8"))
        self.assertFalse(result["match"])
        self.assertEqual(result["status"], "error")
        self.assertTrue(result["error"])
        actual.unlink()
        failure = self.cli(*args)
        self.assertEqual(failure.returncode, 2, failure.stderr)
        self.assertEqual(json.loads(report.read_text(encoding="utf-8"))["status"], "error")

    def test_import_tsv_selects_exact_identity_and_preserves_complete_file_metadata(self):
        expected = self.create()
        rows = [
            ["model", expected["model_id"], expected["revision"], entry["path"], entry["size"], entry["sha256"], "ok"]
            for entry in reversed(expected["files"])
        ]
        rows += [
            ["model", expected["model_id"] + "-Base", expected["revision"], "other.bin", 1, "0" * 64, "ok"],
            ["model", expected["model_id"], expected["revision"] + "-new", "other.bin", 1, "0" * 64, "ok"],
        ]
        source = self.write_tsv(rows)
        before = source.read_bytes()
        actual = manifest.import_2g1_tsv(source, expected["model_id"], expected["revision"])
        self.assertEqual(actual, expected)
        self.assertTrue(manifest.compare_manifests(expected, actual)["match"])
        self.assertEqual(source.read_bytes(), before)
        self.assertNotIn(str(self.temp.name), json.dumps(actual))

    def test_import_tsv_rejects_duplicate_or_invalid_selected_entries(self):
        good = ["model", "qwen", "rev", "model.safetensors", "7", "0" * 64, "ok"]
        for field, value in (
            (3, "../escape"),
            (3, "/absolute"),
            (3, "C:/absolute"),
            (3, "a\\b"),
            (3, "a/\x00b"),
            (4, "-1"),
            (4, "1.5"),
            (4, " 7"),
            (4, ""),
            (5, "bad"),
            (5, "A" * 64),
        ):
            invalid = list(good)
            invalid[field] = value
            with self.subTest(field=field, value=value):
                source = self.write_tsv([])
                # Write the malformed row verbatim: Python 3.10's csv.writer rejects NUL before validation.
                with source.open("a", encoding="utf-8", newline="") as stream:
                    stream.write("\t".join(invalid) + "\n")
                with self.assertRaises(ValueError):
                    manifest.import_2g1_tsv(source, "qwen", "rev")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            manifest.import_2g1_tsv(self.write_tsv([good, good]), "qwen", "rev")

    def test_import_tsv_rejects_empty_selection_without_inferred_revision(self):
        source = self.write_tsv([["model", "qwen", "pinned-revision", "a", 0, "0" * 64, "ok"]])
        for model_id, revision in (("qwen", "main"), ("qwen-prefix", "pinned-revision"), ("", "")):
            with self.subTest(model_id=model_id, revision=revision), self.assertRaises(ValueError):
                manifest.import_2g1_tsv(source, model_id, revision)
        with self.assertRaises(ValueError):
            manifest.import_2g1_tsv(self.write_tsv([]), "qwen", "rev")

    def test_import_tsv_rejects_missing_duplicate_headers_and_bad_field_counts(self):
        header = ["repo", "revision", "path", "bytes", "sha256"]
        row = ["qwen", "rev", "a", "0", "0" * 64]
        for invalid_header, rows in (
            (header[:-1], [row[:-1]]),
            (header + ["sha256"], [row + ["0" * 64]]),
            (header, [row[:-1]]),
            (header, [row + ["extra"]]),
        ):
            with self.subTest(header=invalid_header, rows=rows), self.assertRaises(ValueError):
                manifest.import_2g1_tsv(self.write_tsv(rows, header=invalid_header), "qwen", "rev")
        source = Path(self.temp.name) / "empty.tsv"
        source.write_bytes(b"")
        with self.assertRaises(ValueError):
            manifest.import_2g1_tsv(source, "qwen", "rev")

    def test_import_tsv_rejects_invalid_quoting_and_ignores_other_models_file_metadata(self):
        source = Path(self.temp.name) / "MANIFEST.tsv"
        source.write_text('repo\trevision\tpath\tbytes\tsha256\nqwen\trev\t"unterminated\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Malformed TSV"):
            manifest.import_2g1_tsv(source, "qwen", "rev")
        source = self.write_tsv(
            [
                ["model", "other", "rev", "../bad", "unknown", "not-a-hash", "unknown"],
                ["model", "qwen", "rev", "a", "0", "0" * 64, "ok"],
            ]
        )
        result = manifest.import_2g1_tsv(source, "qwen", "rev")
        self.assertEqual(result["files"], [{"path": "a", "size": 0, "sha256": "0" * 64}])

    def test_import_tsv_cli_writes_reference_and_protects_input_and_existing_output_on_error(self):
        source = self.write_tsv([["model", "qwen", "rev", "a", "0", "0" * 64, "ok"]])
        output = Path(self.temp.name) / "gpu-reference.json"
        args = ("import-tsv", "--input", source, "--model-id", "qwen", "--revision", "rev", "--output", output)
        process = self.cli(*args)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["files"][0]["size"], 0)
        previous = output.read_bytes()
        process = self.cli(*args, "--revision", "missing")
        self.assertEqual(process.returncode, 2)
        self.assertEqual(output.read_bytes(), previous)
        before = source.read_bytes()
        process = self.cli(*args, "--output", source)
        self.assertEqual(process.returncode, 2)
        self.assertEqual(source.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
