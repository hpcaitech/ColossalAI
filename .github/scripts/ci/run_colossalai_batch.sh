#!/usr/bin/env bash

set -Euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="${COLOSSAL_REPO:-$(cd -- "${SCRIPT_DIR}/../../.." && pwd)}"
RESULTS_ROOT="${COLOSSAL_RESULTS:-${RUNNER_TEMP:-/tmp}/colossalai-ci-results}"
BATCH="${1:-list}"
GPU_LIST="${2:-}"
FAST_MODE="${FAST_MODE:-1}"
MAXFAIL="${MAXFAIL:-10}"

BATCH="$(printf '%s' "${BATCH}" | tr '[:upper:]' '[:lower:]')"

print_manifest() {
    cat <<'EOF'
Usage:
  run_colossalai_batch.sh <batch> [physical_gpu_list]

Batches:
  cpu  CPU-only configuration, pipeline and tensor logic (no visible GPU)
  2    Single-GPU accelerator, FP16, LazyTensor and inference structures
  3    Single-GPU Adam/CPUAdam/HybridAdam compiled kernels
  4a   Single-GPU FP8 cast/linear/hook
  4b   Single-GPU inference CUDA kernels
  4c   Single-GPU Triton inference kernels
  4d   Single-GPU SmoothQuant tests
  4e   Single-GPU flash-decoding-attention parameter matrix
  4f   Single-GPU strict FA3 training attention (requires the optional FA3 package)
  5    Two-GPU DDP/FSDP/LowLevelZeRO/LoRA
  6    Four-GPU DeviceMesh/DTensor/communication foundations
  7    Four-GPU FP8 collectives and DDP/FSDP communication hooks
  8    Four-GPU Booster/Gemini/checkpoint/pipeline/ZeRO/MoE/optimizers
  9    Four-GPU non-largedist ShardFormer/inference/model tests
  9q   Four-GPU non-largedist Qwen2 ShardFormer matrix
  10   Eight-GPU tests marked largedist
  11   Two-GPU Apex-dependent Gemini regression files

Environment:
  COLOSSAL_REPO                 source tree to test
  COLOSSAL_VENV                 Python virtual environment (optional)
  COLOSSAL_PYTHON               Python executable (optional)
  COLOSSAL_RESULTS              result directory
  COLOSSAL_EXPECT_TORCH_PREFIX  required torch version prefix (optional)
  COLOSSAL_CUDA_HOME            CUDA toolkit root (optional)
  COLOSSAL_CACHE_ROOT           local root for per-batch compiler caches (optional)
  COLOSSAL_HF_OFFLINE=0         allow Hub-backed integration tests (default: hermetic/offline)
  FAST_MODE=0                   run the full model matrix
  TIMEOUT_MIN                   override the per-batch timeout
  MAXFAIL                       override pytest --maxfail (default: 10)
EOF
}

if [[ "${BATCH}" == "list" || "${BATCH}" == "help" || "${BATCH}" == "-h" || "${BATCH}" == "--help" ]]; then
    print_manifest
    exit 0
fi

declare -a TESTS=()
declare -a PYTEST_EXTRA=()
EXPECTED_GPUS=0
DEFAULT_TIMEOUT_MIN=60
LABEL=""
DESCRIPTION=""
NEEDS_CUDA_TOOLKIT=0
RUN_DDP_HOOK_SUPPLEMENT=0

case "${BATCH}" in
    cpu|1|01)
        LABEL="01-cpu-core"
        DESCRIPTION="CPU-only configuration, pipeline and tensor logic"
        EXPECTED_GPUS=0
        DEFAULT_TIMEOUT_MIN=30
        TESTS=(
            docker/torch213/test_verify_image.py
            tests/test_checkpoint_io/test_optimizer_safetensors_v2.py
            tests/test_checkpoint_io/test_hf_weight_mapping.py
            tests/test_checkpoint_io/test_optimizer_resume_compatibility.py
            tests/test_config/test_load_config.py
            tests/test_diffusion/test_objective.py
            tests/test_diffusion/test_categorical.py
            tests/test_infer/test_async_engine/test_request_tracer.py
            tests/test_infer/test_transformers_configs.py
            tests/test_benchmark/test_benchmark_compare.py
            tests/test_benchmark/test_benchmark_core.py
            tests/test_benchmark/test_benchmark_search.py
            tests/test_benchmark/test_benchmark_scaling.py
            tests/test_benchmark/test_benchmark_failure_phase.py
            tests/test_benchmark/test_benchmark_npu_runtime_metadata.py
            tests/test_benchmark/test_benchmark_trace_evidence.py
            tests/test_benchmark/test_benchmark_moe.py
            tests/test_benchmark/test_benchmark_moe_path.py
            tests/test_benchmark/test_benchmark_moe_report.py
            tests/test_benchmark/test_benchmark_tp_batch.py
            tests/test_booster/test_plugin/test_gemini_plugin_pin_memory_cpu.py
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
            tests/test_model_zoo/test_gemma4.py
            tests/test_diffusiongemma
            tests/test_model_zoo/test_gemma4_moe.py
            tests/test_numerics/test_numerics_data_parallel.py
            tests/test_numerics/test_worker_process_group.py
            tests/test_numerics/test_numerics_independent_impl.py
            tests/test_numerics/test_numerics_resume.py
            tests/test_optimizer/test_dist_optim_lr_scheduler.py
            tests/test_optimizer/test_lr_scheduler.py
            tests/test_optimizer/test_torch_adam_update.py
            tests/test_pipeline/test_pipeline_utils/test_t5_pipeline_utils.py
            tests/test_pipeline/test_pipeline_utils/test_whisper_pipeline_utils.py
            tests/test_pipeline/test_schedule/test_pipeline_schedule_utils.py
            tests/test_shardformer/test_layer/test_gated_delta_rule.py
            tests/test_shardformer/test_layer/test_segmented_attn.py
            tests/test_shardformer/test_layer/test_two_way_attn.py
            tests/test_shardformer/test_npu_attention_args.py
            tests/test_shardformer/test_layer/test_attention_backends.py
            tests/test_shardformer/test_model/test_minimax_h3.py
            tests/test_shardformer/test_qwen3_moe_policy_cpu.py
            tests/test_tensor/test_dtensor/test_dtensor_sharding_spec.py
            tests/test_tensor/test_shape_consistency.py
            tests/test_tensor/test_sharding_spec.py
            tests/test_zero/test_gemini/test_post_accumulate_grad.py
            tests/test_zero/test_gemini/test_composite_param_op.py::test_gemini_param_op_rejects_dunder
            tests/test_zero/test_gemini/test_composite_param_op.py::test_gemini_param_op_cpu_interception_and_no_recursion
            tests/test_zero/test_gemini/test_composite_param_op.py::test_run_module_as_param_op_cpu_interception
            tests/test_zero/test_gemini/test_composite_param_op.py::test_run_module_as_param_op_restores_parameters_on_error
            tests/test_zero/test_gemini/test_composite_param_op.py::test_enable_restore_hf_experts_skips_plain_module
            tests/test_zero/test_gemini/test_composite_param_op.py::test_hf_experts_implementation_round_trip_and_config_save
            tests/test_zero/test_gemini/test_placement_policy_cpu.py
            tests/test_zero/test_low_level/test_offload_writeback_lifetime.py
            tests/test_zero/test_low_level/test_offload_writeback_plugin_forwarding.py
        )
        ;;
    2|02)
        LABEL="02-single-gpu-core"
        DESCRIPTION="Accelerator, native FP16, LazyTensor and inference data structures"
        EXPECTED_GPUS=1
        DEFAULT_TIMEOUT_MIN=40
        TESTS=(
            tests/test_booster/test_accelerator.py
            tests/test_booster/test_mixed_precision/test_fp16_torch.py
            tests/test_lazy/test_ops.py
            tests/test_lazy/test_models.py
            tests/test_infer/test_batch_bucket.py
            tests/test_infer/test_config_and_struct.py
            tests/test_infer/test_kvcache_manager.py
            tests/test_infer/test_request_handler.py
            tests/test_infer/test_runtime_compatibility.py
        )
        ;;
    3|03)
        LABEL="03-adam-kernels"
        DESCRIPTION="FusedAdam, CPUAdam and HybridAdam compiled kernels"
        EXPECTED_GPUS=1
        DEFAULT_TIMEOUT_MIN=90
        NEEDS_CUDA_TOOLKIT=1
        TESTS=(
            tests/test_optimizer/test_adam_kernel.py
            tests/test_optimizer/test_adam_optim.py
        )
        ;;
    4a|04a)
        LABEL="04a-fp8-single-gpu"
        DESCRIPTION="FP8 cast, linear and parameter hook"
        EXPECTED_GPUS=1
        DEFAULT_TIMEOUT_MIN=30
        TESTS=(
            tests/test_fp8/test_fp8_cast.py
            tests/test_fp8/test_fp8_hook.py
            tests/test_fp8/test_fp8_linear.py
        )
        ;;
    4b|04b)
        LABEL="04b-inference-cuda-kernels"
        DESCRIPTION="InferenceOps CUDA kernels except flash decoding attention"
        EXPECTED_GPUS=1
        DEFAULT_TIMEOUT_MIN=90
        NEEDS_CUDA_TOOLKIT=1
        TESTS=(
            tests/test_infer/test_kernels/cuda/test_convert_fp8.py
            tests/test_infer/test_kernels/cuda/test_get_cos_and_sin.py
            tests/test_infer/test_kernels/cuda/test_kv_cache_memcpy.py
            tests/test_infer/test_kernels/cuda/test_rms_layernorm.py
            tests/test_infer/test_kernels/cuda/test_rotary_embdding_unpad.py
            tests/test_infer/test_kernels/cuda/test_silu_and_mul.py
        )
        ;;
    4c|04c)
        LABEL="04c-triton-inference-kernels"
        DESCRIPTION="Triton context/decoding attention, cache, RMSNorm and rotary kernels"
        EXPECTED_GPUS=1
        DEFAULT_TIMEOUT_MIN=90
        NEEDS_CUDA_TOOLKIT=1
        TESTS=(tests/test_infer/test_kernels/triton)
        ;;
    4d|04d)
        LABEL="04d-smoothquant"
        DESCRIPTION="SmoothQuant INT8 linear, attention, MLP and rotary tests"
        EXPECTED_GPUS=1
        DEFAULT_TIMEOUT_MIN=30
        NEEDS_CUDA_TOOLKIT=1
        TESTS=(tests/test_smoothquant)
        ;;
    4e|04e)
        LABEL="04e-flash-decoding-attention"
        DESCRIPTION="Flash decoding attention full parameter matrix"
        EXPECTED_GPUS=1
        DEFAULT_TIMEOUT_MIN=90
        NEEDS_CUDA_TOOLKIT=1
        TESTS=(tests/test_infer/test_kernels/cuda/test_flash_decoding_attention.py)
        ;;
    4f|04f)
        LABEL="04f-fa3-training-attention"
        DESCRIPTION="Strict FA3 dense/varlen forward, backward and numerical alignment"
        EXPECTED_GPUS=1
        DEFAULT_TIMEOUT_MIN=30
        TESTS=(
            tests/test_shardformer/test_layer/test_attention_backends.py
            tests/test_shardformer/test_model/test_minimax_h3.py
        )
        PYTEST_EXTRA=(-k gpu -o junit_family=xunit1)
        # This is acceptance for a requested backend, not an optional discovery
        # run. Missing FA3/CUDA must fail rather than produce a green skip.
        export COLOSSALAI_TEST_ATTENTION_BACKEND=fa3
        export COLOSSALAI_ATTENTION_TRACE_DIR="${RESULTS_ROOT}/fa3-traces"
        ;;
    5|05)
        LABEL="05-booster-lora-2gpu"
        DESCRIPTION="DDP, FSDP, LowLevelZeRO, LoRA, and the numerical alignment and benchmark tools on these plugins"
        EXPECTED_GPUS=2
        DEFAULT_TIMEOUT_MIN=90
        NEEDS_CUDA_TOOLKIT=1
        TESTS=(
            tests/test_benchmark
            tests/test_booster/test_plugin/test_dp_plugin_base.py
            tests/test_booster/test_plugin/test_torch_ddp_plugin.py
            tests/test_booster/test_plugin/test_torch_fsdp_plugin.py
            tests/test_booster/test_plugin/test_low_level_zero_plugin.py
            tests/test_booster/test_plugin/test_gemma4_training.py
            tests/test_booster/test_plugin/test_gemma4_moe_training.py
            tests/test_diffusiongemma/test_cuda_preparation.py
            tests/test_diffusiongemma/test_cuda_shared_experts.py
            tests/test_diffusiongemma/test_cuda_distributed.py
            tests/test_booster/test_plugin/test_gemma4_alignment.py
            tests/test_shardformer/test_model/test_minimax_h3.py::test_booster_training_step
            tests/test_booster/test_plugin/test_ouro.py
            tests/test_booster/test_plugin/test_llada2.py
            tests/test_model_zoo/test_llada2_model_zoo.py
            tests/test_model_zoo/test_ouro_model_zoo.py
            tests/test_checkpoint_io/test_gemini_offload_export.py
            tests/test_booster/test_mixed_precision/test_bf16.py
            tests/test_checkpoint_io/test_low_level_zero_master_resume.py
            tests/test_checkpoint_io/test_gemini_master_resume.py
            tests/test_checkpoint_io/test_hybrid_parallel_resume.py
            tests/test_zero/test_gemini/test_gemini_pin_memory.py
            tests/test_zero/test_gemini/test_grad_accum_reduction.py
            tests/test_zero/test_gemini/test_static_placement_policy.py
            tests/test_zero/test_gemini/test_tied_accumulation_resume.py
            tests/test_lora/test_lora.py
            tests/test_numerics
        )
        ;;
    6|06)
        LABEL="06-distributed-tensor-4gpu"
        DESCRIPTION="DeviceMesh, process groups, DTensor and communication specifications"
        EXPECTED_GPUS=4
        DEFAULT_TIMEOUT_MIN=60
        TESTS=(
            tests/test_cluster/test_device_mesh_manager.py
            tests/test_cluster/test_process_group_mesh.py
            tests/test_device/test_alpha_beta.py
            tests/test_device/test_device_mesh.py
            tests/test_device/test_extract_alpha_beta.py
            tests/test_device/test_init_logical_pg.py
            tests/test_device/test_search_logical_device_mesh.py
            tests/test_tensor/test_comm_spec_apply.py
            tests/test_tensor/test_dtensor/test_comm_spec.py
            tests/test_tensor/test_dtensor/test_dtensor.py
            tests/test_tensor/test_dtensor/test_layout_converter.py
            tests/test_tensor/test_mix_gather.py
            tests/test_tensor/test_padded_tensor.py
            tests/test_tensor/test_shape_consistency_apply.py
        )
        ;;
    7|07)
        LABEL="07-fp8-collectives-4gpu"
        DESCRIPTION="FP8 collectives and DDP/FSDP communication hooks"
        EXPECTED_GPUS=4
        DEFAULT_TIMEOUT_MIN=45
        RUN_DDP_HOOK_SUPPLEMENT=1
        TESTS=(
            tests/test_fp8/test_all_to_all_single.py
            tests/test_fp8/test_fp8_all_to_all.py
            tests/test_fp8/test_fp8_all_to_all_single.py
            tests/test_fp8/test_fp8_allgather.py
            tests/test_fp8/test_fp8_allreduce.py
            tests/test_fp8/test_fp8_fsdp_comm_hook.py
            tests/test_fp8/test_fp8_reduce_scatter.py
        )
        ;;
    8|08)
        LABEL="08-distributed-training-4gpu"
        DESCRIPTION="Booster, Gemini, checkpoint, pipeline, ZeRO, MoE and distributed optimizers"
        EXPECTED_GPUS=4
        DEFAULT_TIMEOUT_MIN=240
        NEEDS_CUDA_TOOLKIT=1
        TESTS=(
            tests/test_booster
            tests/test_checkpoint_io
            tests/test_pipeline
            tests/test_optimizer
            tests/test_zero
            tests/test_moe
        )
        PYTEST_EXTRA=(
            -m "not largedist"
            --ignore=tests/test_booster/test_accelerator.py
            --ignore=tests/test_booster/test_mixed_precision/test_fp16_torch.py
            --ignore=tests/test_booster/test_plugin/test_dp_plugin_base.py
            --ignore=tests/test_booster/test_plugin/test_gemini_plugin_pin_memory_cpu.py
            --ignore=tests/test_booster/test_plugin/test_torch_ddp_plugin.py
            --ignore=tests/test_booster/test_plugin/test_torch_fsdp_plugin.py
            --ignore=tests/test_booster/test_plugin/test_low_level_zero_plugin.py
            --ignore=tests/test_booster/test_plugin/test_gemma4_training.py
            --ignore=tests/test_booster/test_plugin/test_gemma4_moe_training.py
            --ignore=tests/test_booster/test_plugin/test_gemma4_alignment.py
            --ignore=tests/test_booster/test_mixed_precision/test_bf16.py
            --ignore=tests/test_checkpoint_io/test_low_level_zero_master_resume.py
            --ignore=tests/test_checkpoint_io/test_gemini_master_resume.py
            --ignore=tests/test_checkpoint_io/test_hybrid_parallel_resume.py
            --ignore=tests/test_checkpoint_io/test_hf_weight_mapping.py
            --ignore=tests/test_checkpoint_io/test_optimizer_resume_compatibility.py
            --ignore=tests/test_zero/test_gemini/test_gemini_pin_memory.py
            --ignore=tests/test_zero/test_gemini/test_grad_accum_reduction.py
            --ignore=tests/test_zero/test_gemini/test_placement_policy_cpu.py
            --ignore=tests/test_zero/test_gemini/test_static_placement_policy.py
            --ignore=tests/test_zero/test_gemini/test_tied_accumulation_resume.py
            --ignore=tests/test_optimizer/test_lr_scheduler.py
            --ignore=tests/test_optimizer/test_torch_adam_update.py
            --ignore=tests/test_optimizer/test_adam_kernel.py
            --ignore=tests/test_optimizer/test_adam_optim.py
            --ignore=tests/test_pipeline/test_pipeline_utils/test_t5_pipeline_utils.py
            --ignore=tests/test_pipeline/test_pipeline_utils/test_whisper_pipeline_utils.py
            --ignore=tests/test_pipeline/test_schedule/test_pipeline_schedule_utils.py
            --ignore=tests/test_zero/test_gemini/test_grad_accum.py
            --ignore=tests/test_zero/test_gemini/test_grad_clip.py
        )
        ;;
    9|09)
        LABEL="09-model-and-inference-4gpu"
        DESCRIPTION="Non-largedist ShardFormer, inference engine and external-model tests"
        EXPECTED_GPUS=4
        DEFAULT_TIMEOUT_MIN=120
        NEEDS_CUDA_TOOLKIT=1
        TESTS=(
            tests/test_infer
            tests/test_lazy
            tests/test_shardformer
        )
        PYTEST_EXTRA=(
            -m "not largedist"
            --ignore=tests/test_infer/test_async_engine/test_request_tracer.py
            --ignore=tests/test_infer/test_transformers_configs.py
            --ignore=tests/test_infer/test_batch_bucket.py
            --ignore=tests/test_infer/test_config_and_struct.py
            --ignore=tests/test_infer/test_kvcache_manager.py
            --ignore=tests/test_infer/test_request_handler.py
            --ignore=tests/test_infer/test_kernels/cuda
            --ignore=tests/test_infer/test_kernels/triton
            --ignore=tests/test_lazy/test_models.py
            --ignore=tests/test_lazy/test_ops.py
            # This legacy ChatGLM matrix deadlocks under the pinned PyTorch
            # 2.13 environment.  Its 8-GPU 3D path remains in batch 10.
            --ignore=tests/test_shardformer/test_model/test_shard_chatglm2.py
            # Qwen2 has a large internal configuration matrix, so run its
            # four-GPU path separately in batch 9q instead of timing out all
            # remaining batch-9 coverage.  Its 8-GPU path remains in batch 10.
            --ignore=tests/test_shardformer/test_model/test_shard_qwen2.py
        )
        ;;
    9q|09q)
        LABEL="09q-qwen2-4gpu"
        DESCRIPTION="Non-largedist Qwen2 ShardFormer configuration matrix"
        EXPECTED_GPUS=4
        DEFAULT_TIMEOUT_MIN=240
        NEEDS_CUDA_TOOLKIT=1
        TESTS=(tests/test_shardformer/test_model/test_shard_qwen2.py)
        PYTEST_EXTRA=(-m "not largedist")
        ;;
    10)
        LABEL="10-largedist-8gpu"
        DESCRIPTION="All tests marked largedist"
        EXPECTED_GPUS=8
        DEFAULT_TIMEOUT_MIN=360
        NEEDS_CUDA_TOOLKIT=1
        TESTS=(tests/test_infer tests/test_shardformer)
        PYTEST_EXTRA=(-m largedist)
        ;;
    11)
        LABEL="11-apex-gemini-2gpu"
        DESCRIPTION="Apex-dependent Gemini gradient accumulation and clipping"
        EXPECTED_GPUS=2
        DEFAULT_TIMEOUT_MIN=150
        NEEDS_CUDA_TOOLKIT=1
        TESTS=(
            tests/test_zero/test_gemini/test_grad_accum.py
            tests/test_zero/test_gemini/test_grad_clip.py
        )
        ;;
    *)
        printf 'Unknown batch: %s\n' "${BATCH}" >&2
        print_manifest >&2
        exit 2
        ;;
esac

if [[ ! -d "${REPO}/tests" ]]; then
    printf 'Repository not found: %s\n' "${REPO}" >&2
    exit 2
fi

if [[ -n "${COLOSSAL_VENV:-}" ]]; then
    if [[ ! -x "${COLOSSAL_VENV}/bin/python" ]]; then
        printf 'Virtual environment not found: %s\n' "${COLOSSAL_VENV}" >&2
        exit 2
    fi
    # shellcheck disable=SC1091
    source "${COLOSSAL_VENV}/bin/activate"
fi

PYTHON="${COLOSSAL_PYTHON:-python}"
if ! command -v "${PYTHON}" >/dev/null 2>&1; then
    printf 'Python executable not found: %s\n' "${PYTHON}" >&2
    exit 2
fi

if [[ "${EXPECTED_GPUS}" -eq 0 ]]; then
    if [[ -n "${GPU_LIST}" ]]; then
        printf 'CPU batch does not accept a GPU list.\n' >&2
        exit 2
    fi
    export CUDA_VISIBLE_DEVICES=""
else
    if [[ -z "${GPU_LIST}" ]]; then
        printf 'Batch %s requires %s physical GPU number(s).\n' "${BATCH}" "${EXPECTED_GPUS}" >&2
        exit 2
    fi
    IFS=',' read -r -a GPU_ARRAY <<< "${GPU_LIST}"
    if [[ "${#GPU_ARRAY[@]}" -ne "${EXPECTED_GPUS}" ]]; then
        printf 'Batch %s requires exactly %s visible GPU(s), got: %s\n' "${BATCH}" "${EXPECTED_GPUS}" "${GPU_LIST}" >&2
        exit 2
    fi
    export CUDA_VISIBLE_DEVICES="${GPU_LIST}"
fi

export PYTHONPATH="${REPO}${PYTHONPATH:+:${PYTHONPATH}}"
if [[ "${EXPECTED_GPUS}" -eq 0 ]]; then
    export PYTHONPATH="${SCRIPT_DIR}/cpu_tracebacks:${PYTHONPATH}"
    export COLOSSAL_CI_TRACEBACK_DIR="${RESULTS_ROOT}/tracebacks"
fi
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
export MAX_JOBS="${MAX_JOBS:-4}"
# Single-process batches safely reuse the runner's warm cache; this keeps the
# 1,584-case batch 4e matrix practical.  Distributed batches use local storage
# so their ranks do not race on BeeGFS cache metadata.
if [[ "${EXPECTED_GPUS}" -le 1 ]]; then
    DEFAULT_TRITON_CACHE="${RUNNER_TEMP:-/tmp}/triton-cache"
    DEFAULT_INDUCTOR_CACHE="${RUNNER_TEMP:-/tmp}/torchinductor-cache"
else
    COMPILE_CACHE_ROOT="${COLOSSAL_CACHE_ROOT:-${TMPDIR:-/tmp}/colossalai-ci-cache}"
    DEFAULT_TRITON_CACHE="${COMPILE_CACHE_ROOT}/triton"
    DEFAULT_INDUCTOR_CACHE="${COMPILE_CACHE_ROOT}/torchinductor"
fi
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${DEFAULT_TRITON_CACHE}}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${DEFAULT_INDUCTOR_CACHE}}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${RUNNER_TEMP:-/tmp}/torch-extensions}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export PYTHONDONTWRITEBYTECODE="${PYTHONDONTWRITEBYTECODE:-1}"

if [[ "${FAST_MODE}" == "1" ]]; then
    export FAST_TEST=1
else
    unset FAST_TEST
fi

if [[ -n "${COLOSSAL_CUDA_HOME:-}" ]]; then
    export CUDA_HOME="${COLOSSAL_CUDA_HOME}"
fi
if [[ -n "${CUDA_HOME:-}" ]]; then
    export PATH="${CUDA_HOME}/bin:${PATH}"
fi
if [[ "${NEEDS_CUDA_TOOLKIT}" == "1" && ( -z "${CUDA_HOME:-}" || ! -x "${CUDA_HOME}/bin/nvcc" ) ]]; then
    printf 'Batch %s requires CUDA_HOME with an executable bin/nvcc.\n' "${BATCH}" >&2
    exit 2
fi

# GPU runners are intentionally hermetic.  Keep locally constructible model
# tests enabled and omit only remote-code integrations whose Hub snapshots are
# not present on the runner.  Set COLOSSAL_HF_OFFLINE=0 on a networked runner
# to exercise those integrations as well.
if [[ ( "${BATCH}" == "9" || "${BATCH}" == "10" ) && "${COLOSSAL_HF_OFFLINE:-1}" != "0" ]]; then
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
    if ! "${PYTHON}" -c 'from transformers import AutoConfig; AutoConfig.from_pretrained("deepseek-ai/deepseek-moe-16b-base", trust_remote_code=True, local_files_only=True)' >/dev/null 2>&1; then
        printf 'Skipping DeepSeek remote-code integration: no local Hub snapshot.\n'
        PYTEST_EXTRA+=(--ignore=tests/test_shardformer/test_model/test_shard_deepseek.py)
    fi
    if ! "${PYTHON}" -c 'from transformers import AutoConfig; AutoConfig.from_pretrained("deepseek-ai/DeepSeek-V3", trust_remote_code=True, local_files_only=True)' >/dev/null 2>&1; then
        printf 'Skipping DeepSeek-V3 remote-code integration: no local Hub snapshot.\n'
        PYTEST_EXTRA+=(--ignore=tests/test_shardformer/test_model/test_shard_deepseek_v3.py)
    fi
fi

ALLOW_EMPTY_PYTEST=0
if [[ "${BATCH}" == "11" ]] && ! "${PYTHON}" -c 'import apex.amp' >/dev/null 2>&1; then
    printf 'Apex is not installed; the optional Gemini/Apex batch will be reported as skipped.\n'
    ALLOW_EMPTY_PYTEST=1
fi

mkdir -p "${RESULTS_ROOT}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${TORCH_EXTENSIONS_DIR}"
cd "${REPO}"

EXPECTED_GPUS="${EXPECTED_GPUS}" COLOSSAL_EXPECT_TORCH_PREFIX="${COLOSSAL_EXPECT_TORCH_PREFIX:-}" "${PYTHON}" - <<'PY'
import os
import sys

import torch

expected = int(os.environ["EXPECTED_GPUS"])
prefix = os.environ.get("COLOSSAL_EXPECT_TORCH_PREFIX")
print("python:", sys.executable)
print("torch:", torch.__version__)
print("torch CUDA:", torch.version.cuda)
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("visible GPU count:", torch.cuda.device_count())
if prefix:
    assert torch.__version__.startswith(prefix), (torch.__version__, prefix)
if expected == 0:
    assert not torch.cuda.is_available(), "CPU batch unexpectedly has CUDA access"
    assert torch.cuda.device_count() == 0
else:
    assert torch.cuda.is_available(), "CUDA is not available"
    assert torch.cuda.device_count() == expected, (torch.cuda.device_count(), expected)
    for index in range(expected):
        print(f"cuda:{index}:", torch.cuda.get_device_name(index), torch.cuda.get_device_capability(index))
PY

if [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
    printf 'CUDA_HOME=%s\n' "${CUDA_HOME}"
    "${CUDA_HOME}/bin/nvcc" --version | tail -4
fi

TIMEOUT_MIN="${TIMEOUT_MIN:-${DEFAULT_TIMEOUT_MIN}}"
if [[ ! "${TIMEOUT_MIN}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'TIMEOUT_MIN must be a positive integer number of minutes\n' >&2
    exit 2
fi
RUN_ID="${GITHUB_RUN_ID:-local}-$(date -u +%Y%m%dT%H%M%SZ)"
RESULT_PREFIX="${RESULTS_ROOT}/${RUN_ID}-${LABEL}"

printf 'batch=%s\n' "${BATCH}"
printf 'description=%s\n' "${DESCRIPTION}"
printf 'physical_gpus=%s\n' "${GPU_LIST:-none}"
printf 'FAST_TEST=%s\n' "${FAST_TEST-unset}"
printf 'timeout_minutes=%s\n' "${TIMEOUT_MIN}"
printf 'result_prefix=%s\n' "${RESULT_PREFIX}"

run_pytest_batch() {
    set +e
    "${PYTHON}" "${SCRIPT_DIR}/run_with_timeout.py" --timeout-seconds "$((TIMEOUT_MIN * 60))" -- \
        "${PYTHON}" -m pytest \
        -v -s -ra --tb=short \
        --maxfail="${MAXFAIL}" \
        --durations=20 \
        --junitxml="${RESULT_PREFIX}.xml" \
        "${PYTEST_EXTRA[@]}" \
        "${TESTS[@]}" \
        2>&1 | tee "${RESULT_PREFIX}.log"
    local pytest_status="${PIPESTATUS[0]}"
    set -e
    return "${pytest_status}"
}

if run_pytest_batch; then
    MAIN_STATUS=0
else
    MAIN_STATUS=$?
fi

if [[ "${ALLOW_EMPTY_PYTEST}" == "1" && "${MAIN_STATUS}" -eq 5 ]]; then
    MAIN_STATUS=0
fi

SUPPLEMENT_STATUS=0
if [[ "${RUN_DDP_HOOK_SUPPLEMENT}" == "1" ]]; then
    DDP_HOOK_FILE="tests/test_fp8/test_fp8_ddp_comm_hook.py"
    set +e
    COLLECT_OUTPUT="$("${PYTHON}" -m pytest --collect-only -q "${DDP_HOOK_FILE}" 2>&1)"
    COLLECT_STATUS=$?
    set -e
    if [[ "${COLLECT_STATUS}" -eq 0 && "${COLLECT_OUTPUT}" == *"::test_"* ]]; then
        set +e
        "${PYTHON}" "${SCRIPT_DIR}/run_with_timeout.py" --timeout-seconds "$((TIMEOUT_MIN * 60))" -- \
            "${PYTHON}" -m pytest -v -s -ra --tb=short --maxfail="${MAXFAIL}" \
            --junitxml="${RESULT_PREFIX}-ddp-hook.xml" "${DDP_HOOK_FILE}" \
            2>&1 | tee "${RESULT_PREFIX}-ddp-hook.log"
        SUPPLEMENT_STATUS="${PIPESTATUS[0]}"
        set -e
    else
        set +e
        "${PYTHON}" "${SCRIPT_DIR}/run_with_timeout.py" --timeout-seconds "$((TIMEOUT_MIN * 60))" -- \
            "${PYTHON}" "${DDP_HOOK_FILE}" 2>&1 | tee "${RESULT_PREFIX}-ddp-hook.log"
        SUPPLEMENT_STATUS="${PIPESTATUS[0]}"
        set -e
    fi
fi

printf 'main_exit_code=%s\n' "${MAIN_STATUS}"
printf 'supplement_exit_code=%s\n' "${SUPPLEMENT_STATUS}"
if [[ "${MAIN_STATUS}" -eq 0 && "${SUPPLEMENT_STATUS}" -eq 0 ]]; then
    printf '%s_exit_code=0\n' "${LABEL}"
    exit 0
fi
printf '%s_exit_code=1\n' "${LABEL}"
exit 1
