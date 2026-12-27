# Text generation against TensorRT-LLM, vLLM and llama.cpp

NVIDIA GeForce RTX 4060 Ti, driver 620.85.02, SM at 2295 MHz.

- llama.cpp 12359-b1b770d, commit `ac85a0d34def`
- ptxc 0.3.0, commit `dcf5bba3416e`
- tensorrt-llm 1.3.0, commit `dcf5bba3416e`
- vllm 0.35.0, commit `dcf5bba3416e`

## Reading the prompt

| Model | Type | Prompt tokens | ptxc ms | p10 to p90 | TensorRT-LLM ms | p10 to p90 | vLLM ms | p10 to p90 | llama.cpp ms | p10 to p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen3-0.6b | bf16 | 128 | 6.99 | 6.98 to 7.00 | 8.85 | 8.77 to 9.19 | 7.95 | 7.88 to 8.37 | 7.99 | 7.97 to 8.01 |
| qwen3-0.6b | bf16 | 512 | 18.11 | 18.09 to 18.14 | 18.60 | 18.52 to 18.74 | 18.85 | 18.72 to 18.95 | 23.00 | 22.99 to 23.03 |
| qwen3-0.6b | bf16 | 2,048 | 75.97 | 75.88 to 76.02 | 77.96 | 77.83 to 78.35 | 78.08 | 77.94 to 78.34 | 97.90 | 97.81 to 98.00 |
| qwen3-0.6b | bf16-int8 | 128 | 7.33 | 7.32 to 7.34 | – | – | – | – | – | – |
| qwen3-0.6b | bf16-int8 | 512 | 19.26 | 19.25 to 19.28 | – | – | – | – | – | – |
| qwen3-0.6b | bf16-int8 | 2,048 | 80.39 | 80.28 to 80.44 | – | – | – | – | – | – |
| qwen3-0.6b | bf16-int4 | 128 | 7.24 | 7.21 to 7.33 | – | – | – | – | – | – |
| qwen3-0.6b | bf16-int4 | 512 | 20.72 | 20.70 to 20.74 | – | – | – | – | – | – |
| qwen3-0.6b | bf16-int4 | 2,048 | 85.23 | 85.19 to 85.29 | – | – | – | – | – | – |
| qwen3-0.6b | bf16-smooth-int8 | 128 | 5.40 | 5.40 to 5.41 | – | – | – | – | – | – |
| qwen3-0.6b | bf16-smooth-int8 | 512 | 13.27 | 13.24 to 13.29 | – | – | – | – | – | – |
| qwen3-0.6b | bf16-smooth-int8 | 2,048 | 56.38 | 56.29 to 56.45 | – | – | – | – | – | – |

## Writing a token after it

| Model | Type | Prompt tokens | ptxc ms | p10 to p90 | TensorRT-LLM ms | p10 to p90 | vLLM ms | p10 to p90 | llama.cpp ms | p10 to p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen3-0.6b | bf16 | 128 | 5.31 | 5.31 to 5.31 | 5.33 | 5.33 to 5.33 | 5.27 | 5.27 to 5.27 | 5.27 | 5.27 to 5.27 |
| qwen3-0.6b | bf16 | 512 | 5.49 | 5.49 to 5.50 | 5.41 | 5.41 to 5.41 | 5.48 | 5.48 to 5.48 | 5.42 | 5.42 to 5.42 |
| qwen3-0.6b | bf16 | 2,048 | 6.24 | 6.23 to 6.24 | 6.07 | 6.07 to 6.07 | 6.17 | 6.17 to 6.17 | 6.07 | 6.07 to 6.07 |
| qwen3-0.6b | bf16-int8 | 128 | 3.17 | 3.17 to 3.17 | – | – | – | – | – | – |
| qwen3-0.6b | bf16-int8 | 512 | 3.36 | 3.36 to 3.36 | – | – | – | – | – | – |
| qwen3-0.6b | bf16-int8 | 2,048 | 4.09 | 4.09 to 4.09 | – | – | – | – | – | – |
| qwen3-0.6b | bf16-int4 | 128 | 2.52 | 2.52 to 2.52 | – | – | – | – | – | – |
| qwen3-0.6b | bf16-int4 | 512 | 2.70 | 2.70 to 2.70 | – | – | – | – | – | – |
| qwen3-0.6b | bf16-int4 | 2,048 | 3.44 | 3.44 to 3.44 | – | – | – | – | – | – |
| qwen3-0.6b | bf16-smooth-int8 | 128 | 3.24 | 3.24 to 3.24 | – | – | – | – | – | – |
| qwen3-0.6b | bf16-smooth-int8 | 512 | 3.43 | 3.43 to 3.43 | – | – | – | – | – | – |
| qwen3-0.6b | bf16-smooth-int8 | 2,048 | 4.16 | 4.16 to 4.16 | – | – | – | – | – | – |
