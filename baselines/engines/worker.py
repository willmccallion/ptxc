"""An engine's side of `ptxc-baselines bench-generation`, run by the Python
of the engine's own environment. It loads the model, then answers each line
of its standard input, `{"prompt": [ids], "new": n}`, with the seconds the
request took and the tokens it gave, on the file descriptor it is passed;
the engines log to standard output."""

import argparse
import json
import os
import sys
import time


def vllm_request(model: str, room: int):
    from vllm import LLM, SamplingParams

    engine = LLM(
        model,
        dtype="bfloat16",
        max_model_len=room,
        max_num_seqs=1,
        gpu_memory_utilization=0.7,
        enable_prefix_caching=False,
    )

    def request(prompt, new):
        greedy = SamplingParams(temperature=0, max_tokens=new, ignore_eos=True)
        return engine.generate({"prompt_token_ids": prompt}, greedy, use_tqdm=False)[0]

    return request


def tensorrt_llm_request(model: str, room: int):
    from tensorrt_llm import LLM, SamplingParams
    from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig

    # It takes the precision from the model's config.json, bf16 for Qwen3,
    # whatever `dtype` asks (D158).
    engine = LLM(
        model,
        max_seq_len=room,
        max_num_tokens=room,
        max_batch_size=1,
        cuda_graph_config=CudaGraphConfig(batch_sizes=[1]),
        kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.5, enable_block_reuse=False),
    )

    def request(prompt, new):
        greedy = SamplingParams(temperature=0, max_tokens=new, ignore_eos=True)
        return engine.generate([prompt], greedy, use_tqdm=False)[0]

    return request


REQUESTS = {"vllm": vllm_request, "tensorrt-llm": tensorrt_llm_request}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=sorted(REQUESTS))
    parser.add_argument("model", help="the model's directory")
    parser.add_argument("room", type=int, help="the most tokens a conversation holds")
    parser.add_argument("replies", type=int, help="the file descriptor replies are written to")
    args = parser.parse_args()
    with os.fdopen(args.replies, "w") as replies:
        request = REQUESTS[args.engine](args.model, args.room)
        print(json.dumps({"ready": True}), file=replies, flush=True)
        for line in sys.stdin:
            asked = json.loads(line)
            start = time.perf_counter()
            answer = request(asked["prompt"], asked["new"])
            seconds = time.perf_counter() - start
            tokens = list(answer.outputs[0].token_ids)
            print(json.dumps({"seconds": seconds, "tokens": tokens}), file=replies, flush=True)


# The engines start processes that import this file.
if __name__ == "__main__":
    main()
