#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="${COLOSSAL_REPO:-$(cd -- "${SCRIPT_DIR}/../../.." && pwd)}"
RESULTS_ROOT="${COLOSSAL_RESULTS:-${RUNNER_TEMP:-/tmp}/colossalai-fork-pr-results}"
PYTHON="${COLOSSAL_PYTHON:-python}"
# "index/total": run only this slice of TESTS. The timeout below is per shard, so
# splitting the list across runners buys headroom without blunting the hang detector.
COLOSSAL_SHARD="${COLOSSAL_SHARD:-1/1}"

TESTS=(
    .github/workflows/scripts/example_checks/test_run_test_ci.py
    docker/torch213/test_verify_image.py
    tests/test_benchmark/test_benchmark_failure_phase.py
    tests/test_benchmark/test_benchmark_npu_runtime_metadata.py
    tests/test_benchmark/test_benchmark_trace_evidence.py
    tests/test_benchmark/test_benchmark_moe.py
    tests/test_benchmark/test_benchmark_moe_path.py
    tests/test_benchmark/test_benchmark_moe_report.py
    tests/test_benchmark/test_benchmark_tp_batch.py
    tests/test_booster/test_plugin/test_qwen3_l1.py
    tests/test_booster/test_plugin/test_gemini_plugin_pin_memory_cpu.py
    tests/test_checkpoint_io/test_optimizer_safetensors_v2.py
    tests/test_config/test_load_config.py
    tests/test_diffusion/test_objective.py
    tests/test_diffusion/test_categorical.py
    tests/test_infer/test_async_engine/test_request_tracer.py
    tests/test_benchmark/test_benchmark_compare.py
    tests/test_benchmark/test_benchmark_core.py
    tests/test_benchmark/test_benchmark_search.py
    tests/test_benchmark/test_benchmark_scaling.py
    tests/test_benchmark/test_benchmark_tp_metrics.py
    tests/test_benchmark/test_benchmark_npu_gmm_flops.py
    tests/test_benchmark/test_benchmark_matmul_backward_flops.py
    tests/test_benchmark/test_benchmark_global_flops.py
    tests/test_lazy/test_chatglm_cpu.py
    tests/test_moe/test_ep_moe_layer_cpu.py
    tests/test_numerics/test_numerics_acceptance.py
    tests/test_moe/test_ep_moe_layer_vs_hf.py
    tests/test_moe/test_grad_sync_plan.py
    tests/test_moe/test_model_manifest.py
    tests/test_moe/test_moe_backend_selection.py
    tests/test_moe/test_moe_combine.py
    tests/test_moe/test_moe_combine_wiring.py
    tests/test_moe/test_npu_dispatcher.py
    tests/test_moe/test_npu_experts.py
    tests/test_moe/test_npu_combine.py
    tests/test_moe/test_npu_combine_dispatch.py
    tests/test_moe/test_tp_expert_weights.py
    tests/test_moe/test_zero_devices.py
    tests/test_moe/test_zero_checkpoint_state.py
    tests/test_moe/test_moe_zero2_config.py
    tests/test_moe/test_moe_zero2_schedule.py
    tests/test_moe/test_moe_zero2_local.py
    tests/test_numerics/test_numerics_core.py
    tests/test_numerics/test_numerics_frozen.py
    tests/test_model_zoo/test_gemma4.py
    tests/test_diffusiongemma
    tests/test_model_zoo/test_gemma4_moe.py
    tests/test_numerics/test_numerics_data_parallel.py
    tests/test_numerics/test_worker_process_group.py
    tests/test_numerics/test_numerics_independent_impl.py
    tests/test_numerics/test_numerics_resume.py
    tests/test_numerics/test_qwen3_gradient_equivalence.py
    tests/test_optimizer/test_dist_muon.py
    tests/test_optimizer/test_dist_optim_lr_scheduler.py
    tests/test_optimizer/test_lr_scheduler.py
    tests/test_optimizer/test_muon.py
    tests/test_optimizer/test_orscale.py
    tests/test_optimizer/test_torch_adam_update.py
    tests/test_pipeline/test_pipeline_utils/test_t5_pipeline_utils.py
    tests/test_pipeline/test_pipeline_utils/test_whisper_pipeline_utils.py
    tests/test_pipeline/test_schedule/test_pipeline_schedule_utils.py
    tests/test_shardformer/test_layer/test_gated_delta_rule.py
    tests/test_shardformer/test_layer/test_segmented_attn.py
    tests/test_shardformer/test_layer/test_two_way_attn.py
    tests/test_shardformer/test_npu_attention_args.py
    tests/test_shardformer/test_layer/test_attention_backends.py
    tests/test_shardformer/test_qwen3_moe_policy_cpu.py
    tests/test_shardformer/test_model/test_shard_qwen3_5.py
    tests/test_shardformer/test_model/test_shard_qwen3_5_moe.py
    tests/test_shardformer/test_model/test_shard_qwen4_moe.py
    tests/test_tensor/test_dtensor/test_dtensor_sharding_spec.py
    tests/test_tensor/test_shape_consistency.py
    tests/test_tensor/test_sharding_spec.py
    tests/test_zero/test_gemini/test_post_accumulate_grad.py
    tests/test_zero/test_low_level/test_ordered_gradients.py
    tests/test_multimodal/test_attention_plan_and_mot_cp.py
    tests/test_zero/test_gemini/test_composite_param_op.py::test_gemini_param_op_rejects_dunder
    tests/test_zero/test_gemini/test_composite_param_op.py::test_gemini_param_op_cpu_interception_and_no_recursion
    tests/test_zero/test_gemini/test_composite_param_op.py::test_run_module_as_param_op_cpu_interception
    tests/test_zero/test_gemini/test_composite_param_op.py::test_run_module_as_param_op_restores_parameters_on_error
    tests/test_zero/test_gemini/test_composite_param_op.py::test_enable_restore_hf_experts_skips_plain_module
    tests/test_zero/test_gemini/test_composite_param_op.py::test_hf_experts_implementation_round_trip_and_config_save
    tests/test_zero/test_gemini/test_placement_policy_cpu.py
    examples/worldmodel/cloudrobo_wm/tests/test_policy12.py
    examples/worldmodel/cloudrobo_wm/tests/test_flat_zero2.py
    examples/worldmodel/cloudrobo_wm/tests/test_sampling12.py
    examples/worldmodel/cloudrobo_wm/tests/test_accumulation12.py
    examples/worldmodel/cloudrobo_wm/tests/test_zero2_accumulation12.py
    examples/worldmodel/cloudrobo_wm/tests/test_opt12.py
    examples/worldmodel/cosmos3/tests/test_check_checkpoint_complete.py
    examples/worldmodel/cosmos3/tests/test_launch_scripts.py
    examples/worldmodel/cosmos3/tests/test_numa_affinity.py
    examples/worldmodel/cosmos3/tests/test_resume_sampler.py
    examples/worldmodel/cosmos3/tests/test_training_entry.py
    examples/worldmodel/cosmos3/tests/test_video_uint8.py
    examples/worldmodel/cosmos3/tests/test_visit_randomness.py
    examples/worldmodel/cosmos3_harness/tests/test_resume.py
    examples/worldmodel/cosmos3_harness/tests/test_run_control.py
    examples/worldmodel/cosmos3_harness/tests/test_training_hooks.py
    examples/worldmodel/cosmos3_harness/tests/test_training_metrics.py
    tests/test_zero/test_low_level/test_offload_writeback_lifetime.py
    tests/test_zero/test_low_level/test_offload_writeback_plugin_forwarding.py
)

if [[ ! "${COLOSSAL_SHARD}" =~ ^[0-9]+/[0-9]+$ ]]; then
    printf 'COLOSSAL_SHARD must be "index/total", got: %s\n' "${COLOSSAL_SHARD}" >&2
    exit 2
fi
SHARD_INDEX="${COLOSSAL_SHARD%%/*}"
SHARD_TOTAL="${COLOSSAL_SHARD##*/}"
if (( SHARD_TOTAL < 1 || SHARD_INDEX < 1 || SHARD_INDEX > SHARD_TOTAL )); then
    printf 'COLOSSAL_SHARD out of range: %s\n' "${COLOSSAL_SHARD}" >&2
    exit 2
fi

# Round-robin, not a contiguous cut: these files differ by more than an order of
# magnitude in runtime, so alternating keeps the slices closer in length.
SHARD_TESTS=()
for index in "${!TESTS[@]}"; do
    if (( index % SHARD_TOTAL == SHARD_INDEX - 1 )); then
        SHARD_TESTS+=("${TESTS[index]}")
    fi
done
if (( ${#SHARD_TESTS[@]} == 0 )); then
    printf 'Shard %s selected no tests out of %s\n' "${COLOSSAL_SHARD}" "${#TESTS[@]}" >&2
    exit 2
fi

if [[ ! -d "${REPO}/tests" ]]; then
    printf 'Repository not found: %s\n' "${REPO}" >&2
    exit 2
fi

if ! command -v "${PYTHON}" >/dev/null 2>&1; then
    printf 'Python executable not found: %s\n' "${PYTHON}" >&2
    exit 2
fi

export CUDA_VISIBLE_DEVICES=""
export FAST_TEST="${FAST_MODE:-1}"
export PYTHONPATH="${SCRIPT_DIR}/cpu_tracebacks:${REPO}${PYTHONPATH:+:${PYTHONPATH}}"
export COLOSSAL_CI_TRACEBACK_DIR="${RESULTS_ROOT}/tracebacks"

mkdir -p "${RESULTS_ROOT}"
cd "${REPO}"

"${PYTHON}" - <<'PY'
import os
import sys

import torch

print("python:", sys.executable)
print("torch:", torch.__version__)
print("torch CUDA:", torch.version.cuda)
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("visible GPU count:", torch.cuda.device_count())
assert not torch.cuda.is_available(), "CPU gate unexpectedly has CUDA access"
assert torch.cuda.device_count() == 0
PY

printf 'shard %s of %s: %s of %s test files\n' \
    "${SHARD_INDEX}" "${SHARD_TOTAL}" "${#SHARD_TESTS[@]}" "${#TESTS[@]}"
printf '  %s\n' "${SHARD_TESTS[@]}"

RESULT_PREFIX="${RESULTS_ROOT}/cpu-${GITHUB_RUN_ID:-local}-${GITHUB_RUN_ATTEMPT:-1}-shard${SHARD_INDEX}of${SHARD_TOTAL}"
set +e
timeout --signal=TERM --kill-after=60s 15m \
    "${PYTHON}" -m pytest \
    -v -ra --tb=short \
    --maxfail=10 \
    --durations=20 \
    --junitxml="${RESULT_PREFIX}.xml" \
    "${SHARD_TESTS[@]}" \
    2>&1 | tee "${RESULT_PREFIX}.log"
PYTEST_STATUS="${PIPESTATUS[0]}"
set -e

printf 'pytest_exit_code=%s\n' "${PYTEST_STATUS}"
exit "${PYTEST_STATUS}"
