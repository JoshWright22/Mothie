# Research target and search protocol

Mothie's long-term reference is [NVIDIA Nemotron 3.5 Super VL](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16). The [model configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/blob/main/config.json) describes 40 Mamba layers, 40 mixture-of-experts layers and 8 attention layers. Each expert layer selects 22 of 512 routed experts plus a shared expert. The system also includes a vision encoder and multi-token prediction.

The reference has roughly 120 billion total and 12 billion active parameters. BF16 weights alone require about 240 GB. Even an ideal four-bit representation needs about 60 GB before metadata, caches and runtime buffers. Sparse activation lowers compute per token while the weights still need storage. A single 16 GB GPU can test individual ideas at smaller scales. It cannot hold the full model or train it at that scale.

## How to run a bounded search

Run [Climb.cmd](../Climb.cmd) from the repository root with the [specialist dependencies](specialists.md). It runs one finite search through Firefighter. It does not install an ongoing agent or publish changes. The [search code](../climb.py) trains two dense models and two sparse alternatives using only the CodeXGLUE Java small training split. The routed variants apply a shared path plus one learned expert per candidate. This experiment tests sparse scoring of edits. It does not reproduce the reference language or vision architecture.

1. Group duplicate inputs and order by a stable hash. Use 24,000 pairs as the edit library, 10,000 for training, 5,000 for selection and 7,680 for confirmation.
2. Retrieve 48 neighbors, transfer compatible edits and keep at most 12 distinct proposals. Learn to rank them with 11 features. Only 1,763 training rows contain a correct proposal and a competing alternative. Evaluation counts every question, including cases where no candidate is correct.
3. Train each configuration for 240 updates with seeds 42, 43 and 44. Select the highest mean validation exact-match count above the voting baseline. Test only the selected configuration with the predeclared first seed on the confirmation partition.
4. Write repair-ranker.pt only when wins exceed losses with a two-sided exact paired p-value below 0.05. An unsuccessful run leaves an earlier checkpoint untouched. Look at the new [report](../climb-results.json) before using weights. Repeated searches against the same confirmation set are exploratory. Reserve new data for future confirmation.
5. For a new experiment, change one factor, record its resource cost and require a held-out gain before adoption. Keep test labels out of the search. A gain on one task only supports that task.

| Candidate | Trainable parameters | Validation correct by seed |
| --- | ---: | --- |
| Dense, width 16 | 209 | 539, 538, 527 |
| Dense, width 32 | 417 | 540, 533, 527 |
| Shared path and four experts | 1,025 | 536, 534, 533 |
| Shared path and eight experts | 1,841 | 543, 534, 523 |

The dense width-16 winner reached 788 of 7,680 on confirmation. Weighted voting reached 570. The winner gained 325 cases and lost 107. The dense and routed validation results were close, so this gives no evidence for adding routing at this size. The ranker depends on the training example library.

## Research behind the experiments

- [Nanochat](https://github.com/karpathy/nanochat) targets GPT-2 capability using CORE. [Modded NanoGPT](https://github.com/KellerJordan/modded-nanogpt) targets FineWeb loss. We could not verify a comparable public GPT-4o training speedrun. Use fixed budgets and downstream evaluations from these projects without assuming that faster training implies better reasoning.
- [MobileLLM](https://arxiv.org/abs/2402.14905) studies weight sharing at larger scales. Our matched 4,000-step trial reused each of two blocks twice. It reduced unique parameters from 1,340,096 to 721,536 but increased validation bits per byte from 2.1391 to 2.2324. We retained the original transformer.
- [Retrieval-augmented generation](https://arxiv.org/abs/2005.11401) motivates testing external memory. Our specialists use sparse retrieval and small ranking networks. Measure the index footprint as well as the parameter count.
- [The ARC paper](https://arxiv.org/abs/1803.05457) explains how challenge questions were selected to resist retrieval methods. Track the two ARC splits separately.

Future experiments can test a shared expert plus different routing budgets, better training data selection and multi-token prediction. Keep size, activation cost and downstream accuracy visible for every change.
