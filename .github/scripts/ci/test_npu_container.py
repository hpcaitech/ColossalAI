"""Exercise the host launcher without Docker, Ascend hardware, or network access."""

import fcntl
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

IMAGE = "sha256:" + "a" * 64
CID = "c" * 64
SCRIPT = Path(__file__).with_name("run_npu_container.sh")
FAKE_DOCKER = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
with open(os.environ["CALLS"], "a") as calls:
    calls.write(json.dumps(args) + "\\n")
if args[:2] == ["image", "inspect"]:
    print("sha256:" + "a" * 64)
elif args[0] == "create":
    if "/dev/davinci999" in args:
        sys.exit(125)
    for arg in args:
        if arg.startswith("type=bind,") and ",dst=/etc/passwd" in arg:
            source = arg.split("src=", 1)[1].split(",", 1)[0]
            with open(os.environ["CALLS"], "a") as calls:
                calls.write(json.dumps(["account", Path(source).read_text().splitlines()[-1]]) + "\\n")
    Path(args[args.index("--cidfile") + 1]).write_text("c" * 64)
elif args[0] == "run":
    # The launcher copies the image's own passwd and group out before it starts anything, so it
    # can append the runner's uid. Ascend's trace layer needs that entry or HCCL will not start.
    print("root:x:0:0:root:/root:/bin/bash" if args[-1].endswith("passwd") else "root:x:0:")
elif args[0] == "start":
    sys.exit(int(os.environ.get("ATTACH_EXIT", 0)))
elif args[0] == "inspect":
    print(os.environ.get("CONTAINER_STATE", "exited 0"))
elif args[0] == "rm":
    sys.exit(int(os.environ.get("REMOVE_EXIT", 0)))
else:
    raise SystemExit("unexpected Docker invocation")
"""


FAKE_SELECTOR = """import json, os, sys
from pathlib import Path

with open(os.environ["CALLS"], "a") as calls:
    calls.write(json.dumps(["select", *sys.argv[1:]]) + "\\n")
code = int(os.environ.get("SELECT_EXIT", "0"))
if code:
    sys.exit(code)
print(os.environ.get("SELECT_DEVICES", "2,3"))
"""


class NPUContainerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "source"
        self.script = self.source / ".github/scripts/ci/run_npu_container.sh"
        self.script.parent.mkdir(parents=True)
        shutil.copyfile(SCRIPT, self.script)
        self.results = self.root / "out"
        self.calls = self.root / "calls.jsonl"
        self.lock = self.root / "pool.lock"
        self.executable("docker", FAKE_DOCKER)

    def executable(self, name, contents):
        path = self.root / name
        path.write_text(contents)
        path.chmod(0o755)

    def launch(self, *selectors, results=None, pass_fds=(), **environment):
        self.calls.write_text("")
        # Drop every name the launcher reads from the ambient environment before setting the ones
        # a case wants. The reserved 910B2 host has to set COLOSSAL_NPU_SECCOMP and
        # COLOSSAL_NPU_INIT in the shell profile its runs are launched from, and inheriting
        # those turned the two default-behaviour cases below red on exactly the machine the
        # suite is meant to protect. A test should state the launcher's inputs, not inherit them.
        # The first fix here filtered COLOSSAL_NPU_* alone, which left ASCEND_UB_CAPACITY_BITS --
        # added to the launcher afterwards, and exported by that same host -- inherited again, so
        # match on every prefix the launcher forwards rather than on one family of names.
        env = dict(
            {k: v for k, v in os.environ.items() if not k.startswith(("COLOSSAL_", "ASCEND_"))},
            PATH=f"{self.root}:{os.environ['PATH']}",
            COLOSSAL_NPU_IMAGE=IMAGE,
            COLOSSAL_NPU_DEVICES="4,7",
            COLOSSAL_NPU_PROFILE="core",
            COLOSSAL_NPU_LOCK=str(self.lock),
            CALLS=str(self.calls),
        )
        env.update(environment)
        result = subprocess.run(
            ["bash", str(self.script), str(results or self.results), *selectors],
            env=env,
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=10,
            pass_fds=pass_fds,
        )
        calls = [json.loads(line) for line in self.calls.read_text().splitlines()]
        return result, calls

    def test_reserved_cards_and_literal_selectors(self):
        selectors = ["tests/some test.py::test_name[a b]", "tests/x.py::test_name[$(printf literal)]"]
        result, calls = self.launch(*selectors)
        self.assertEqual(result.returncode, 0, result.stderr)
        create = next(call for call in calls if call[0] == "create")
        exposed = [create[i + 1] for i, flag in enumerate(create) if flag == "--device"]
        self.assertCountEqual(
            exposed, ["/dev/davinci4", "/dev/davinci7", "/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc"]
        )
        self.assertEqual(create[-3:], ["2", *selectors])
        self.assertIn(f"type=bind,src={self.source},dst=/ci-source,readonly", create)
        self.assertIn(f"type=bind,src={self.results},dst=/ci-results", create)
        # The resolved local image ID is what runs; see test_launcher_avoids_flags_newer_than_docker_18_09.
        self.assertIn(IMAGE, create)
        self.assertIn("COLOSSAL_NPU_PROFILE=core", create)
        self.assertIn(["rm", "-f", CID], calls)
        self.assertFalse(list(self.root.glob(".npu-ci.*")))

    def test_moe_opt_in_switches_reach_the_container_only_for_this_accelerator(self):
        """The Ascend MoE suites skip themselves unless their own switch is set.

        The container environment is an explicit allowlist, so a selector naming one of those
        suites without its switch forwarded is a silent skip, which is indistinguishable from a
        run that passed. Each suite also accepts a _CUDA switch, which names a device no Ascend
        container exposes, so only the NPU names belong here.
        """
        _, calls = self.launch()
        create = next(call for call in calls if call[0] == "create")
        self.assertNotIn("COLOSSAL_RUN_MOE", " ".join(create))

        _, calls = self.launch(COLOSSAL_RUN_MOE_ZERO1_NPU="1", COLOSSAL_RUN_MOE_ZERO2_NPU="1")
        create = next(call for call in calls if call[0] == "create")
        self.assertIn("COLOSSAL_RUN_MOE_ZERO1_NPU=1", create)
        self.assertIn("COLOSSAL_RUN_MOE_ZERO2_NPU=1", create)

        _, calls = self.launch(COLOSSAL_RUN_MOE_ZERO1_CUDA="1", COLOSSAL_RUN_MOE_ZERO2_CUDA="1")
        create = next(call for call in calls if call[0] == "create")
        self.assertNotIn("COLOSSAL_RUN_MOE", " ".join(create))

        for value in ("0", "true", "yes", "1 "):
            result, calls = self.launch(COLOSSAL_RUN_MOE_ZERO1_NPU=value)
            self.assertEqual(result.returncode, 2, f"{value!r} was accepted")
            self.assertNotIn("create", [call[0] for call in calls])

    def test_moe_ddp_world_size_follows_the_boards_the_run_selected(self):
        """The suite asserts the visible device count equals the world size it is given.

        The boards are chosen inside the pool lock from whatever is idle, so the launcher is the
        only place that knows the answer. A caller-supplied world size would be a second source
        of truth, and the nightly, which asks for a number of boards rather than named ones,
        would fail the suite on its configuration whenever the two disagreed.
        """
        _, calls = self.launch(COLOSSAL_MOE_DDP_DEVICE="npu", COLOSSAL_NPU_DEVICES="4,7")
        create = next(call for call in calls if call[0] == "create")
        self.assertIn("COLOSSAL_MOE_DDP_DEVICE=npu", create)
        self.assertIn("COLOSSAL_MOE_DDP_WORLD_SIZE=2", create)

        _, calls = self.launch(COLOSSAL_MOE_DDP_DEVICE="npu", COLOSSAL_NPU_DEVICES="4")
        create = next(call for call in calls if call[0] == "create")
        self.assertIn("COLOSSAL_MOE_DDP_WORLD_SIZE=1", create)

        # Auto selection decides the count after this launcher starts, which is the case a
        # caller could not have answered in advance.
        self.selector()
        _, calls = self.launch(
            COLOSSAL_MOE_DDP_DEVICE="npu",
            COLOSSAL_NPU_DEVICES="auto",
            COLOSSAL_NPU_DEVICE_COUNT="2",
            SELECT_DEVICES="2,3",
        )
        create = next(call for call in calls if call[0] == "create")
        self.assertIn("COLOSSAL_MOE_DDP_WORLD_SIZE=2", create)

        _, calls = self.launch()
        create = next(call for call in calls if call[0] == "create")
        self.assertNotIn("COLOSSAL_MOE_DDP", " ".join(create))

        result, calls = self.launch(COLOSSAL_MOE_DDP_DEVICE="cuda")
        self.assertEqual(result.returncode, 2, result.stdout)
        self.assertNotIn("create", [call[0] for call in calls])

        result, calls = self.launch(COLOSSAL_MOE_DDP_DEVICE="npu", COLOSSAL_MOE_DDP_WORLD_SIZE="2")
        self.assertEqual(result.returncode, 2, "a caller-supplied world size was accepted")
        self.assertNotIn("create", [call[0] for call in calls])

    def test_a_case_does_not_inherit_the_switches_the_host_exports(self):
        """Every default-behaviour assertion in this file depends on this.

        The reserved 910B2 host exports COLOSSAL_NPU_SECCOMP, COLOSSAL_NPU_INIT and
        ASCEND_UB_CAPACITY_BITS from the profile its runs are launched from, and the MoE switches
        join them once a nightly round enables those suites. Inheriting any of them turns the
        strict-default cases red on exactly the machine this suite protects.
        """
        exported = {
            "COLOSSAL_NPU_SECCOMP": "unconfined",
            "COLOSSAL_NPU_INIT": "0",
            "ASCEND_UB_CAPACITY_BITS": "1572864",
            "COLOSSAL_RUN_MOE_ZERO1_NPU": "1",
            "COLOSSAL_RUN_MOE_ZERO2_NPU": "1",
            "COLOSSAL_MOE_DDP_DEVICE": "npu",
        }
        with mock.patch.dict(os.environ, exported):
            result, calls = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        create = next(call for call in calls if call[0] == "create")
        self.assertNotIn("seccomp=unconfined", create)
        self.assertIn("--init", create)
        for name in ("ASCEND_UB_CAPACITY_BITS", "COLOSSAL_RUN_MOE", "COLOSSAL_MOE_DDP"):
            self.assertNotIn(name, " ".join(create), f"{name} was inherited from the host")

    def test_launcher_avoids_flags_newer_than_docker_18_09(self):
        """The reserved 910B2 hosts ship Docker 18.09, so the launcher must stay inside that CLI.

        --pull only reached docker create in 20.10, and 18.09 rejects an unknown flag before it
        creates anything, so every NPU job on those hosts failed to start. The fake Docker here
        accepts any argument, which is why the earlier suite passed while the real host could not
        run a single container.
        """
        introduced_after = {
            "--pull": "20.10",
            "--cgroupns": "20.10",
            "--platform": "19.03",
            "--gpus": "19.03",
            "--annotation": "25.0",
        }
        result, calls = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(calls)
        for call in calls:
            for argument in call:
                flag = argument.split("=", 1)[0]
                self.assertNotIn(
                    flag,
                    introduced_after,
                    f"docker {call[0]} passes {flag}, which Docker {introduced_after.get(flag)} introduced",
                )

    def test_seccomp_stays_on_the_daemon_profile_unless_a_host_opts_out(self):
        """Only a host whose runc cannot load a filter should relax seccomp, and only explicitly.

        An openEuler 22.03 5.10 host can be such a host: its kernel returns errno 524 and docker create exits
        125 for every container. Relaxing the profile there is the difference between CI running
        and CI not running at all, but the default must stay confined for every other runner.
        """
        _, calls = self.launch()
        create = next(call for call in calls if call[0] == "create")
        self.assertNotIn("seccomp=unconfined", create)
        self.assertIn("--security-opt=no-new-privileges", create)

        _, calls = self.launch(COLOSSAL_NPU_SECCOMP="unconfined")
        create = next(call for call in calls if call[0] == "create")
        self.assertIn("seccomp=unconfined", create)
        # The other limits must survive the opt-out.
        self.assertIn("--security-opt=no-new-privileges", create)
        self.assertIn("none", create)
        self.assertIn(f"type=bind,src={self.source},dst=/ci-source,readonly", create)

        profile = self.root / "profile.json"
        profile.write_text("{}")
        _, calls = self.launch(COLOSSAL_NPU_SECCOMP=str(profile))
        create = next(call for call in calls if call[0] == "create")
        self.assertIn(f"seccomp={profile}", create)

        result, calls = self.launch(COLOSSAL_NPU_SECCOMP=str(self.root / "missing.json"))
        self.assertEqual(result.returncode, 2)
        self.assertEqual(calls, [])

    def test_ub_capacity_is_forwarded_only_when_the_host_sets_a_positive_integer(self):
        # FLA cannot read the Unified Buffer size inside the image and quietly settles for a
        # third of a 910B2's, so the host passes the real figure. The container environment is
        # an allowlist, so check the name crosses the boundary and nothing else comes with it.
        _, calls = self.launch()
        create = next(call for call in calls if call[0] == "create")
        self.assertNotIn("ASCEND_UB_CAPACITY_BITS", " ".join(create))

        _, calls = self.launch(ASCEND_UB_CAPACITY_BITS="1572864")
        create = next(call for call in calls if call[0] == "create")
        self.assertIn("ASCEND_UB_CAPACITY_BITS=1572864", create)

        for bad in ("0", "-8", "196608 bytes", "1e6", ""):
            result, calls = self.launch(ASCEND_UB_CAPACITY_BITS=bad)
            if bad == "":
                self.assertNotIn("ASCEND_UB_CAPACITY_BITS", " ".join(sum(calls, [])))
                continue
            self.assertEqual(result.returncode, 2, bad)
            self.assertIn("positive integer", result.stderr)
            self.assertEqual(calls, [])

    def test_init_defaults_on_and_can_be_dropped_for_a_daemon_without_docker_init(self):
        """--init is right by default, but a daemon with no docker-init binary cannot accept it.

        The openEuler 18.09 package on the reserved host ships no docker-init and offers none in
        its repositories, so docker create there fails with 'exec: "docker-init": executable file
        not found in $PATH' and no NPU job starts.
        """
        _, calls = self.launch()
        create = next(call for call in calls if call[0] == "create")
        self.assertIn("--init", create)

        _, calls = self.launch(COLOSSAL_NPU_INIT="0")
        create = next(call for call in calls if call[0] == "create")
        self.assertNotIn("--init", create)
        # Dropping the init process must not drop any other guard.
        self.assertIn("--security-opt=no-new-privileges", create)
        self.assertIn(f"type=bind,src={self.source},dst=/ci-source,readonly", create)

        result, calls = self.launch(COLOSSAL_NPU_INIT="yes")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(calls, [])

    def test_invalid_pool_and_mutable_image(self):
        for pool in ("", "4,4", "-1", "04", "0,", "4, 7"):
            with self.subTest(pool=pool):
                result, calls = self.launch(COLOSSAL_NPU_DEVICES=pool)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(calls, [])
        result, calls = self.launch(COLOSSAL_NPU_IMAGE="ci:latest")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(calls, [])

    def test_gdn_profile_is_forwarded_and_unknown_profiles_fail(self):
        result, calls = self.launch(COLOSSAL_NPU_PROFILE="gdn")
        self.assertEqual(result.returncode, 0, result.stderr)
        create = next(call for call in calls if call[0] == "create")
        self.assertIn("COLOSSAL_NPU_PROFILE=gdn", create)
        result, calls = self.launch(COLOSSAL_NPU_PROFILE="other")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(calls, [])

    def test_unknown_card_fails_without_fallback(self):
        result, calls = self.launch(COLOSSAL_NPU_DEVICES="999")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(any(call[0] in ("start", "rm") for call in calls))
        self.assertFalse(list(self.root.glob(".npu-ci.*")))

    def test_busy_pool_does_not_reach_docker(self):
        # Retain the kernel lock behavior while avoiding the production wait time.
        self.executable("flock", '#!/usr/bin/env bash\nexec /usr/bin/flock -n "${!#}"\n')
        with self.lock.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result, calls = self.launch()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(calls, [])
        result, _ = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_nightly_holds_pool_lock_through_container_and_propagates_partial_coverage(self):
        with self.lock.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            result, calls = self.launch(
                "--qwen-l1",
                "--qwen3-5",
                "tests/dense.py::test_l1",
                pass_fds=(lock.fileno(),),
                COLOSSAL_NPU_POOL_FD=str(lock.fileno()),
                CONTAINER_STATE="exited 2",
            )
        self.assertEqual(result.returncode, 2, result.stderr)
        create = next(call for call in calls if call[0] == "create")
        self.assertEqual(create[-3:], ["--qwen-l1", "--qwen3-5", "tests/dense.py::test_l1"])
        other = self.root / "another-pool"
        with other.open("a") as different:
            result, calls = self.launch(pass_fds=(different.fileno(),), COLOSSAL_NPU_POOL_FD=str(different.fileno()))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(calls, [])

    def test_cleanup_after_test_or_attach_failure(self):
        for failure in ({"CONTAINER_STATE": "exited 5"}, {"ATTACH_EXIT": "7"}):
            with self.subTest(failure=failure):
                result, calls = self.launch(**failure)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(["rm", "-f", CID], calls)
                self.assertFalse(list(self.root.glob(".npu-ci.*")))

    def test_failed_removal_fails_job_and_retains_container_id(self):
        result, calls = self.launch(REMOVE_EXIT="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(["rm", "-f", CID], calls)
        [retained] = self.root.glob(".npu-ci.*/cid")
        self.assertEqual(retained.read_text(), CID)

    def test_source_and_results_must_be_disjoint(self):
        nested = self.source / "nested-results"
        alias = self.root / "symlink-to-source"
        alias.symlink_to(self.source)
        for path in (self.root, self.source, nested, alias / "nested-results", self.root / "unsafe,results"):
            with self.subTest(results=path):
                result, calls = self.launch(results=path)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(calls, [])
        self.assertFalse(nested.exists())

    def test_the_container_can_resolve_the_uid_it_runs_as(self):
        # Ascend's trace layer resolves the caller through getpwuid while the device initialises.
        # With no entry for the runner's uid it fails, and HCCL then dies at hcclGetRootInfo with
        # "ra init failed, return[19]" -- which a single-card smoke never notices, because it
        # builds no process group. Keep the account in place.
        result, calls = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        create = next(call for call in calls if call[0] == "create")
        mounted = [arg for arg in create if arg.startswith("type=bind,")]
        for destination in ("/etc/passwd", "/etc/group"):
            with self.subTest(destination=destination):
                self.assertTrue(
                    any(f",dst={destination}," in arg and arg.endswith("readonly") for arg in mounted),
                    f"{destination} is not provided to the container",
                )
        account = next(call for call in calls if call[0] == "account")
        self.assertEqual(account[1].split(":")[2:4], [str(os.getuid()), str(os.getgid())])

    def selector(self):
        """Stand in for check_idle_npus.py. The rule it applies is covered by test_npu_devices.py;
        what matters here is that the launcher asks, obeys the answer, and only asks once it holds
        the pool lock."""
        path = self.script.parent / "check_idle_npus.py"
        path.write_text(FAKE_SELECTOR)
        path.chmod(0o755)

    def test_auto_takes_the_boards_the_selector_returns(self):
        self.selector()
        result, calls = self.launch(COLOSSAL_NPU_DEVICES="auto", COLOSSAL_NPU_POOL="2,3,6", SELECT_DEVICES="2,3")
        self.assertEqual(result.returncode, 0, result.stderr)
        select = next(call for call in calls if call[0] == "select")
        self.assertIn("--no-lock", select)
        self.assertIn("--print-devices", select)
        self.assertEqual(select[select.index("--pool") + 1], "2,3,6")
        create = next(call for call in calls if call[0] == "create")
        exposed = [create[i + 1] for i, flag in enumerate(create) if flag == "--device"]
        self.assertCountEqual(
            exposed, ["/dev/davinci2", "/dev/davinci3", "/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc"]
        )

    def test_auto_steps_aside_without_starting_a_container_when_no_board_is_free(self):
        self.selector()
        result, calls = self.launch(COLOSSAL_NPU_DEVICES="auto", SELECT_EXIT="2")
        self.assertEqual(result.returncode, 2)
        self.assertEqual([call for call in calls if call[0] == "create"], [])

    def test_named_boards_never_consult_the_selector(self):
        self.selector()
        result, calls = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([call for call in calls if call[0] == "select"], [])

    def test_a_busy_pool_is_never_sampled(self):
        # Selection has to happen inside the lock, or the boards it reports are already stale by
        # the time the container starts. If the lock is held, nothing should look at the hardware.
        self.selector()
        self.executable("flock", '#!/usr/bin/env bash\nexec /usr/bin/flock -n "${!#}"\n')
        with self.lock.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result, calls = self.launch(COLOSSAL_NPU_DEVICES="auto")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(calls, [])

    def test_a_board_count_that_is_not_a_positive_integer_fails_before_queuing(self):
        self.selector()
        for value in ("0", "-1", "two", "1.5", "1,2"):
            with self.subTest(count=value):
                result, calls = self.launch(COLOSSAL_NPU_DEVICES="auto", COLOSSAL_NPU_DEVICE_COUNT=value)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(calls, [])

    def test_an_unset_board_count_means_one_board(self):
        # Actions hands an unconfigured repository variable through as an empty string, so empty
        # has to mean the default here rather than an error, as it does for the other optional
        # switches this launcher reads.
        self.selector()
        result, calls = self.launch(COLOSSAL_NPU_DEVICES="auto", COLOSSAL_NPU_DEVICE_COUNT="")
        self.assertEqual(result.returncode, 0, result.stderr)
        select = next(call for call in calls if call[0] == "select")
        self.assertEqual(select[select.index("--devices") + 1], "1")


if __name__ == "__main__":
    unittest.main()
