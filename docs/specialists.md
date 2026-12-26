# Small-model experiments

These experiments explore capabilities that fit on a single consumer GPU. The language model checkpoints and their [zero-shot results](experiments.md#benchmarks) remain unchanged. Each experiment below uses its own data and evaluation protocol.

## Reproduce the runs

Follow the [Windows setup](experiments.md#setup) and install the additional dependencies in the same environment.

~~~powershell
.\.venv\Scripts\python.exe -m pip install numpy==2.5.5 scipy==1.18.1
.\Search.cmd
.\Repair.cmd
.\Climb.cmd
.\Science.cmd --validate
~~~

These commands run through Firefighter. Datasets are pinned and downloaded into memory. Each run needs network access. Search and Repair default to validation. Add --test to reproduce the final comparison and replace the corresponding results file. Climb uses only the training split and writes its own report.

[Download the specialist checkpoints](https://github.com/JoshWright22/Mothie/releases/tag/v0.3.0) and place them in the project root. Each specialist also needs its reference data, which is fetched on demand.

## Code repair

[CodeXGLUE small Java refinement](https://github.com/microsoft/CodeXGLUE/tree/main/Code-Code/code-refinement) contains anonymized, space-tokenized methods. [Repair](../repair.py) retrieves 48 similar buggy methods from 46,680 training pairs using TF-IDF on token unigrams, bigrams and trigrams. Each example proposes a contiguous edit. Local context and agreement across examples determine which edit wins.

| Method | Validation exact matches out of 5,835 |
| --- | ---: |
| Copy the nearest fixed method | 106 |
| Transfer the edit | 505 |
| Add surrounding context | 511 |
| Weight votes by similarity and context | 530 |

The selected method matched **509 of 5,835 test fixes (8.72%)**. Copying the nearest fix matched 106 (1.82%). The selected method gained 503 answers and lost 100. No test input matched a training input after splitting on whitespace. The comparison strips outer whitespace. This is exact string matching on normalized Java. We did not compile or execute the methods. [Raw results](../repair-results.json)

A follow-up [training-only search](research.md) selected a 209-parameter network to rank the same proposals. It matched **682 of 5,835 (11.69%)** using the full training library, gaining 276 cases and losing 103 compared with weighted voting. The official test was previously used to report the voting result. We did not use its answers to fit or select the network. See the [ranker comparison](../ranker-results.json).

Use the downloaded repair-ranker.pt or run Climb.cmd to produce it. Omitting --ranker uses the voting method. The test command replaces ranker-results.json.

~~~powershell
.\Repair.cmd --ranker --test
.\Repair.cmd --ranker --repair "public boolean METHOD_1 ( ) { return null ; }"
~~~

## Python code search

[Search](../search.py) uses [CodeSearchNet](https://github.com/github/CodeSearchNet) Python documentation pairs. For each query, the candidate pool is the entire corresponding split. Each function has one paired query. We use identifiers from the supplied code tokens and the function name, excluding string literals and comments. We compute expected rank metrics for tied scores. This local retrieval protocol differs from the human-judged leaderboard.

We tested raw identifier TF-IDF, then split camel case and underscores, removed common terms and swept six weights for name similarity. Validation on 23,107 pairs selected body similarity plus 0.5 times name similarity.

| Test on 22,176 pairs | Mean reciprocal rank | Top 1 | Top 10 |
| --- | ---: | ---: | ---: |
| Raw identifiers | 0.1505 | 9.96% | 24.71% |
| Selected method | 0.3712 | 26.85% | 57.08% |

[Full sweep](../search-results.json). Both coding methods use retrieval. Neither requires a generative checkpoint.

## Science questions

[Science](../science.py) is a supervised specialist. Its 448-parameter network ranks answers from 12 features, including similarity between questions, choices and retrieved evidence. It requires a separate in-memory index of 11,767 deduplicated passages (4,948,602 bytes of source text). The library uses only training support from [SciQ](https://huggingface.co/datasets/allenai/sciq) and training facts from [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa).

Train the network locally or place the downloaded science-small.pt in the project root. Training overwrites that file, which also includes the no-retrieval control.

~~~powershell
.\Science.cmd --train
.\Science.cmd --ask "Which gas do plants absorb during photosynthesis?" "carbon dioxide" helium neon argon
.\Science.cmd --output my-science-results.json
~~~

Both networks fit the 3,370 ARC training questions using 100 AdamW steps. We used the 869 ARC validation questions to compare libraries, suffix removal and linear versus nonlinear scoring. Adding OpenBookQA facts and stripping common suffixes raised the initial transformer-assisted validation count from 381 to 436. Over seeds 42, 43 and 44, the specialist alone averaged 430 correct, compared with 427 when adding Mothie Web and 425 with a shared-layer transformer. We chose the smaller specialist and used the first seed for the final run.

| Test | No retrieval | Strongest keyword match | Learned ranker | Ranker excluding exact matches |
| --- | ---: | ---: | ---: | ---: |
| ARC-Easy | 25.51% | 51.22% | 53.79% | 53.69% |
| ARC-Challenge | 28.41% | 28.92% | 33.11% | 33.13% |
| SciQ | 22.70% | 62.90% | 68.00% | 67.94% |

The keyword baseline selects the largest product of question and answer similarity to the same passage. The network beat both controls on all three full splits. [Paired counts and exact two-sided binomial tests](../science-results.json) are reported without multiplicity adjustment. The last column excludes questions matching ARC training or validation prompts after case folding and trimming, plus SciQ items with identical library support. This removed 7, 10 and 2 items respectively. Near duplicates may remain. Test support is used only for the post-prediction audit. These are narrow, open-book results.
