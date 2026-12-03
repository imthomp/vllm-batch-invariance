import torch

from vllm import LLM, SamplingParams
from vllm.model_executor.determinism import batch_invariant_configs as bi_configs
from vllm.platforms import current_platform


model = "Qwen/Qwen2.5-7B-Instruct"
llm = LLM(
    model,
    dtype="bfloat16",
    max_model_len=512,
    max_num_seqs=8,
    gpu_memory_utilization=0.85,
    enable_prefix_caching=False,
    seed=1234,
)

vllm_config = llm.llm_engine.vllm_config
assert vllm_config.compilation_config.use_breakable_cudagraph
assert vllm_config.model_config.dtype == torch.bfloat16
assert vllm_config.model_config.quantization is None

capability = current_platform.get_device_capability()
family = bi_configs._get_tuned_matmul_arch_family(capability)
assert family == "hopper", f"expected Hopper, got {family}"

shape = (4608, 3584)  # Qwen2.5-7B qkv projection (N, K).
assert shape not in bi_configs._BATCH_INVARIANT_MATMUL_TUNED_CONFIGS[family]
generic = bi_configs._get_matmul_config(
    4,
    *shape,
    torch.bfloat16,
    {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8,
        "num_warps": 4,
        "num_stages": 3,
    },
)
assert generic["BLOCK_SIZE_K"] == 128
print("breakable CUDA graphs enabled; generic qkv config:", generic, flush=True)

target = "Write one short sentence about a mountain."
prompts = [
    "Write one short sentence about a river.",
    "Write one short sentence about a forest.",
    target,
    "Write one short sentence about a cloud.",
]
sampling_params = SamplingParams(temperature=0, max_tokens=8)
alone = llm.generate([target], sampling_params, use_tqdm=False)[0]
batched = llm.generate(prompts, sampling_params, use_tqdm=False)[2]
alone_tokens = alone.outputs[0].token_ids
batched_tokens = batched.outputs[0].token_ids
assert alone_tokens == batched_tokens, (alone_tokens, batched_tokens)
print("PASS: target tokens match alone and in a mixed batch", flush=True)

