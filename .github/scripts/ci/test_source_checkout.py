import ast
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

from check_pr_runner_policy import load_workflow


@unittest.skipUnless(os.name == "posix", "source checkout runs in Linux Bash")
class SourceCheckoutTests(unittest.TestCase):
    def test_relay_uses_hosted_producer_and_its_immutable_artifact_id(self):
        workflow = load_workflow(Path(__file__).resolve().parents[2] / "workflows/ci_reusable_gpu_batches.yml")
        producer = workflow["jobs"]["prepare-source"]
        consumer = workflow["jobs"]["run-batches"]
        self.assertEqual(producer["runs-on"], "ubuntu-latest")
        self.assertEqual(consumer["needs"], "prepare-source")
        download = next(
            step for step in consumer["steps"] if step.get("uses", "").startswith("actions/download-artifact@")
        )
        self.assertEqual(download["with"]["artifact-ids"], "${{ needs.prepare-source.outputs.artifact_id }}")
        self.assertNotIn("name", download["with"])
        self.assertNotIn("run-id", download["with"])
        checkout = next(step for step in producer["steps"] if step.get("uses", "").startswith("actions/checkout@"))
        self.assertEqual(checkout["with"]["ref"], "${{ inputs.source_sha }}")
        self.assertEqual(checkout["with"]["persist-credentials"], "false")

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.origin = self.root / "origin"
        self.git("init", "--quiet", str(self.origin))
        self.git(
            "-C",
            str(self.origin),
            "-c",
            "user.name=CI",
            "-c",
            "user.email=ci@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--quiet",
            "--allow-empty",
            "-m",
            "parent",
        )
        self.parent = self.git("-C", str(self.origin), "rev-parse", "HEAD")
        (self.origin / "tracked.txt").write_text("pinned source\n")
        (self.origin / "executable.sh").write_text("#!/bin/sh\nexit 0\n")
        (self.origin / "executable.sh").chmod(0o755)
        (self.origin / "linked.txt").symlink_to("tracked.txt")
        self.git("-C", str(self.origin), "add", "--all")
        self.git("-C", str(self.origin), "update-index", "--add", "--cacheinfo", f"160000,{'1' * 40},vendor/submodule")
        self.git(
            "-C",
            str(self.origin),
            "-c",
            "user.name=CI checkout test",
            "-c",
            "user.email=ci-checkout@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "--quiet",
            "-m",
            "test source",
        )
        self.sha = self.git("-C", str(self.origin), "rev-parse", "HEAD")
        self.environment = self.root / "github-env"
        self.environment.touch()
        shallow = self.root / "shallow"
        self.git("clone", "--quiet", "--depth=1", self.origin.as_uri(), str(shallow))
        prepared = self.run_script(self.step_script("Pack the pinned source objects"), cwd=shallow)
        self.assertEqual(prepared.returncode, 0, prepared.stderr)
        self.pack = self.root / "source-objects/source.pack"

    @staticmethod
    def git(*args):
        return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()

    @staticmethod
    def step_script(name):
        workflow = Path(__file__).resolve().parents[2] / "workflows/ci_reusable_gpu_batches.yml"
        step = re.split(r"\n      - (?:name|uses):", workflow.read_text().split(f"- name: {name}\n", 1)[1], 1)[0]
        return textwrap.dedent(step.split("run: |\n", 1)[1])

    def run_script(self, script, cwd=None, **environment):
        return subprocess.run(
            ["bash", "-c", script],
            env={
                **os.environ,
                "CI_SOURCE_SHA": self.sha,
                "RUNNER_TEMP": str(self.root),
                "GITHUB_ENV": str(self.environment),
                "SOURCE_OBJECT_PACK": str(self.pack) if hasattr(self, "pack") else "",
                **environment,
            },
            capture_output=True,
            text=True,
            cwd=cwd,
            timeout=30,
        )

    def checkout(self, sha=None, wrapper=None, transport="artifact"):
        # Exercise both production scripts using real shallow Git objects.
        script = self.step_script("Fetch and verify the exact source commit")
        script = script.replace('"https://github.com/$GITHUB_REPOSITORY.git"', shlex.quote(self.origin.as_uri()))
        environment = {"SOURCE_TRANSPORT": transport}
        if wrapper is not None:
            binary = self.root / "bin"
            binary.mkdir()
            executable = binary / "git"
            executable.write_text(
                "#!/usr/bin/env python3\nimport os, subprocess, sys\n"
                + "real_git = "
                + repr(shutil.which("git"))
                + "\n"
                + textwrap.dedent(wrapper)
            )
            executable.chmod(0o755)
            environment["PATH"] = str(binary) + os.pathsep + os.environ["PATH"]
        return self.run_script(script, CI_SOURCE_SHA=sha or self.sha, **environment)

    def assert_rejected(self, result):
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.environment.read_text(), "")

    def test_pinned_checkout_retains_git_metadata_in_private_copy(self):
        checked_out = self.checkout()
        self.assertEqual(checked_out.returncode, 0, checked_out.stderr)
        source = Path(self.environment.read_text().strip().split("=", 1)[1])
        private = self.root / "private-copy"
        shutil.copytree(source, private, symlinks=True)
        self.assertTrue((private / ".git").is_dir())
        self.assertFalse((private / ".git/objects/info/alternates").exists())
        self.assertEqual(self.git("-C", str(private), "rev-parse", "HEAD"), self.sha)
        self.assertEqual(self.git("-C", str(private), "-c", "protocol.allow=never", "status", "--porcelain"), "")
        self.assertEqual((private / "tracked.txt").read_text(), "pinned source\n")
        self.assertTrue(os.access(private / "executable.sh", os.X_OK))
        self.assertTrue((private / "linked.txt").is_symlink())
        self.assertTrue(self.git("-C", str(private), "ls-files", "--stage", "vendor/submodule").startswith("160000 "))
        self.assertEqual(
            self.git("-C", str(private), "-c", "protocol.allow=never", "show", "HEAD:tracked.txt"), "pinned source"
        )
        config = self.git("-C", str(private), "config", "--local", "--list").lower()
        self.assertNotIn("extraheader", config)
        self.assertNotIn("credential", config)
        self.assertNotIn("promisor", config)
        (private / "tracked.txt").write_text("changed source\n")
        self.assertIn(
            "tracked.txt", self.git("-C", str(private), "-c", "protocol.allow=never", "status", "--porcelain")
        )
        self.assertIn("Source commit: " + self.sha, checked_out.stdout)
        self.assertEqual(self.git("-C", str(private), "rev-parse", "--is-shallow-repository"), "true")
        parent = subprocess.run(["git", "-C", str(private), "cat-file", "-e", self.parent], capture_output=True)
        self.assertNotEqual(parent.returncode, 0, "Relay unexpectedly contains full history")
        self.assertEqual(self.git("-C", str(private), "remote"), "")

    def test_missing_commit_never_falls_back_to_current_branch(self):
        self.assert_rejected(self.checkout("0" * 40))

    def test_default_git_route_needs_no_object_pack(self):
        self.pack.unlink()
        result = self.checkout(transport="git")
        self.assertEqual(result.returncode, 0, result.stderr)
        source = Path(self.environment.read_text().strip().split("=", 1)[1])
        self.assertEqual(self.git("-C", str(source), "rev-parse", "HEAD"), self.sha)
        self.assertEqual(
            self.git("-C", str(source), "rev-parse", "HEAD^{tree}"),
            self.git("-C", str(self.origin), "rev-parse", "HEAD^{tree}"),
        )
        self.assertTrue((source / "linked.txt").is_symlink())
        self.assertTrue(os.access(source / "executable.sh", os.X_OK))

    def test_git_retries_only_the_same_pinned_commit(self):
        marker = self.root / "fetch-attempts"
        result = self.checkout(
            transport="git",
            wrapper=f"""
            from pathlib import Path
            if 'fetch' in sys.argv:
                path = Path({str(marker)!r})
                previous = path.read_text() if path.exists() else ''
                path.write_text(previous + sys.argv[-1] + '\\n')
                if not previous:
                    sys.exit(1)
            os.execv(real_git, [real_git, *sys.argv[1:]])
        """,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(marker.read_text().splitlines(), [self.sha, self.sha])

    def test_git_rejects_unavailable_commit(self):
        self.assert_rejected(self.checkout("0" * 40, transport="git"))

    def test_git_rejects_fetch_head_substitution(self):
        self.assert_rejected(
            self.checkout(
                transport="git",
                wrapper="""
            if sys.argv[-2:] == ['rev-parse', 'FETCH_HEAD']:
                print('0' * 40)
                sys.exit(0)
            os.execv(real_git, [real_git, *sys.argv[1:]])
        """,
            )
        )

    def test_unknown_transport_does_not_fall_back(self):
        self.assert_rejected(self.checkout(transport="unknown"))

    def test_invalid_commit_is_rejected_before_fetch(self):
        self.assert_rejected(self.checkout("main"))
        self.assertEqual(list(self.root.glob("colossalai-source.*")), [])

    def test_corrupt_object_pack_is_rejected(self):
        self.pack.write_bytes(self.pack.read_bytes()[:40])
        self.assert_rejected(self.checkout())

    def test_missing_object_pack_is_rejected(self):
        self.pack.unlink()
        self.assert_rejected(self.checkout())

    def test_pack_cannot_be_substituted_for_another_commit(self):
        self.assert_rejected(self.checkout(self.parent))

    def test_fetched_commit_mismatch_is_rejected(self):
        result = self.checkout(
            wrapper="""
            if sys.argv[-2:] == ['rev-parse', 'HEAD']:
                print('0' * 40)
                sys.exit(0)
            os.execv(real_git, [real_git, *sys.argv[1:]])
        """
        )
        self.assert_rejected(result)

    def test_modified_checkout_is_rejected(self):
        result = self.checkout(
            wrapper="""
            from pathlib import Path
            if 'checkout' in sys.argv:
                subprocess.run([real_git, *sys.argv[1:]], check=True)
                repo = Path(sys.argv[sys.argv.index('-C') + 1])
                (repo / 'tracked.txt').write_text('uncommitted modification')
                sys.exit(0)
            os.execv(real_git, [real_git, *sys.argv[1:]])
        """
        )
        self.assert_rejected(result)
        self.assertIn("differs from the pinned commit", result.stderr)


@unittest.skipUnless(os.name == "posix", "source admission runs in Linux Bash")
class SourceAdmissionTests(unittest.TestCase):
    def test_producer_failure_and_invalid_artifact_id_fail_the_gpu_job_gate(self):
        workflow = load_workflow(Path(__file__).resolve().parents[2] / "workflows/ci_reusable_gpu_batches.yml")
        script = workflow["jobs"]["run-batches"]["steps"][0]["run"]
        for key, value in (("inputs.layer", "source-audit"), ("github.run_id", "1"), ("github.run_attempt", "1")):
            script = script.replace("${{ " + key + " }}", value)
        cases = [
            ("git", "skipped", "", True),
            ("artifact", "success", "123", True),
            ("invalid", "skipped", "", False),
            ("", "skipped", "", False),
        ]
        cases += [("artifact", result, "123", False) for result in ("failure", "cancelled", "skipped", "")]
        cases += [("artifact", "success", identity, False) for identity in ("", "0", "-1", "12,13", "bad")]
        for mode, result, identity, allowed in cases:
            with (
                self.subTest(mode=mode, producer=result, artifact=identity),
                tempfile.TemporaryDirectory() as directory,
            ):
                env_file = Path(directory) / "github-env"
                process = subprocess.run(
                    ["bash", "-c", script],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    env={
                        **os.environ,
                        "SOURCE_TRANSPORT": mode,
                        "SOURCE_PREPARE_RESULT": result,
                        "SOURCE_ARTIFACT_ID": identity,
                        "COLOSSAL_CI_IMAGE": "sha256:" + "a" * 64,
                        "CI_GPU_LOCK": str(Path(directory) / "gpu.lock"),
                        "GPU_POOL_VARIABLE": "COLOSSAL_GPU_POOL",
                        "COLOSSAL_GPU_POOL": "0,1",
                        "RUNNER_TEMP": directory,
                        "GITHUB_ENV": str(env_file),
                    },
                )
                self.assertEqual(process.returncode == 0, allowed, process.stdout + process.stderr)
                if not allowed:
                    self.assertFalse(env_file.exists(), "Rejected preparation exported a runnable source")

    def test_git_is_default_and_producer_failure_is_not_silently_skipped(self):
        workflow = load_workflow(Path(__file__).resolve().parents[2] / "workflows/ci_reusable_gpu_batches.yml")
        self.assertEqual(workflow["on"]["workflow_call"]["inputs"]["source_transport"]["default"], "git")
        self.assertEqual(workflow["jobs"]["prepare-source"]["if"], "inputs.source_transport == 'artifact'")
        consumer = workflow["jobs"]["run-batches"]
        self.assertEqual(consumer["if"], "${{ always() && !cancelled() }}")
        download = next(s for s in consumer["steps"] if s.get("uses", "").startswith("actions/download-artifact@"))
        self.assertEqual(download["if"], "env.SOURCE_TRANSPORT == 'artifact'")
        self.assertEqual(download["with"]["digest-mismatch"], "error")
        self.assertEqual(download["timeout-minutes"], "5")

    def test_source_transport_opt_in_does_not_change_triggers_or_default_layer3(self):
        workflows = Path(__file__).resolve().parents[2] / "workflows"
        layer2 = load_workflow(workflows / "ci_layer_2_gpu_pr.yml")
        self.assertEqual(layer2["on"]["workflow_dispatch"]["inputs"]["source_transport"]["default"], "git")
        self.assertNotIn("labeled", layer2["on"]["pull_request"]["types"])
        self.assertNotIn("unlabeled", layer2["on"]["pull_request"]["types"])
        for job in layer2["jobs"].values():
            expression = job["with"]["source_transport"]
            # Evaluate the production selector's restricted and/or/contains
            # expression on the finite values accepted by manual dispatch.
            python = expression.removeprefix("${{").removesuffix("}}").strip()
            python = (
                python.replace("inputs.source_transport", "manual")
                .replace("github.event.pull_request.labels.*.name", "labels")
                .replace("||", " or ")
                .replace("&&", " and ")
            )
            allowed_nodes = (ast.Expression, ast.BoolOp, ast.Or, ast.And, ast.Call, ast.Name, ast.Load, ast.Constant)
            self.assertTrue(all(isinstance(node, allowed_nodes) for node in ast.walk(ast.parse(python, mode="eval"))))
            for manual, labels, expected in (
                ("", [], "git"),
                ("", ["module: ci"], "git"),
                ("", ["ci/source-relay"], "artifact"),
                ("git", ["ci/source-relay"], "git"),
                ("artifact", [], "artifact"),
            ):
                with self.subTest(manual=manual, labels=labels):
                    actual = eval(
                        python,
                        {"__builtins__": {}},
                        {"manual": manual, "labels": labels, "contains": lambda values, value: value in values},
                    )
                    self.assertEqual(actual, expected)
        for name in ("ci_layer_3_full.yml", "ci_gpu_idle_monitor.yml"):
            for job in load_workflow(workflows / name)["jobs"].values():
                if job.get("uses") == "./.github/workflows/ci_reusable_gpu_batches.yml":
                    self.assertNotIn("source_transport", job["with"])


if __name__ == "__main__":
    unittest.main()
