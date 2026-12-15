load_backend: loaded RPC backend from /home/edlvnet/projects/blulama-bench-a2/bin/llama-b13357/libggml-rpc.so
load_backend: loaded CPU backend from /home/edlvnet/projects/blulama-bench-a2/bin/llama-b13357/libggml-cpu-haswell.so
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen2 1B Q4_K - Medium         | 462.96 MiB |   630.17 M | CPU        |      16 |           pp256 |        152.43 ± 3.34 |
| qwen2 1B Q4_K - Medium         | 462.96 MiB |   630.17 M | CPU        |      16 |            tg64 |         30.83 ± 0.15 |
| qwen2 1B Q5_K - Medium         | 492.32 MiB |   630.17 M | CPU        |      16 |           pp256 |         97.66 ± 0.38 |
| qwen2 1B Q5_K - Medium         | 492.32 MiB |   630.17 M | CPU        |      16 |            tg64 |         24.50 ± 5.18 |
| qwen2 1B Q8_0                  | 638.74 MiB |   630.17 M | CPU        |      16 |           pp256 |        191.40 ± 1.04 |
| qwen2 1B Q8_0                  | 638.74 MiB |   630.17 M | CPU        |      16 |            tg64 |         28.06 ± 0.19 |
| qwen2 1.5B Q4_K - Medium       |   1.04 GiB |     1.78 B | CPU        |      16 |           pp256 |         69.71 ± 0.50 |
| qwen2 1.5B Q4_K - Medium       |   1.04 GiB |     1.78 B | CPU        |      16 |            tg64 |         14.80 ± 0.30 |

build: 4530d1c83 (13357)
