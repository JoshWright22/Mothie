# Mothie

![Three fluffy moths flying under a crescent moon](art/night.svg)

Mothie is a research project exploring how language models learn from text and how well they apply what they learn. We train models from scratch, share checkpoints, and test them on common benchmarks.

[Try a model](#setup) | [Explore the results](results.json) | [Browse releases](https://github.com/JoshWright22/Mothie/releases)

## <img src="art/mint.svg" width="68" alt=""> Mothie Web

[Download web.pt (2.57 MiB)](https://github.com/JoshWright22/Mothie/releases/download/v0.2.0/web.pt) and put it beside [Web.cmd](Web.cmd). Follow the [Windows setup](#setup), then try these commands in PowerShell.

~~~powershell
.\Web.cmd --sample web.pt --prompt "The moon"
.\Benchmark.cmd --output my-results.json
~~~

The 1,340,096-parameter model uses four decoder blocks, four heads, width 160 and a context of 128 UTF-8 bytes. It can produce English-looking text but often loses the thread.

## <img src="art/honey.svg" width="68" alt=""> Zero-shot benchmarks

We tested the released checkpoint on 27,632 questions using a [local evaluator](benchmark.py). These are independent measurements on established datasets. The short context and custom scoring pipeline limit comparisons with published leaderboard scores.

| Benchmark | Questions | Accuracy | Length-normalized | Chance | Prompts over 128 bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc) test | 2,376 | 27.74% | 27.90% | 25.02% | 942 |
| [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) test | 1,172 | 19.71% | 24.23% | 25.02% | 590 |
| [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag) validation | 10,042 | 25.89% | 25.56% | 25.00% | 8,329 |
| [MMLU](https://huggingface.co/datasets/cais/mmlu) test | 14,042 | 22.95% | 22.95% | 25.00% | 14,041 |

**The strongest result was ARC-Easy.** Overall the scores give little evidence of reliable question answering. Almost every MMLU prompt exceeded the context window, so the model often lost the question before predicting the answer letter.

The evaluator uses zero examples and prompt conventions from the [EleutherAI evaluation harness](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks). It ranks choices by summed log probability, also reporting scores divided by the number of characters in each choice. ARC and HellaSwag use answer text. MMLU uses answer letters and pools questions across subjects. Chance averages the reciprocal of each question’s option count.

Each answer starts with a space. The evaluator scores up to 32 bytes at a time, dropping older input on the left as needed. The last column counts long prompts before adding the answer. Shorter prompts may also lose context during scoring. We have not checked web training text for benchmark overlap. [Raw counts and checkpoint SHA-256](results.json) are available for verification.

## <img src="art/lilac.svg" width="68" alt=""> Train on web text

Run **.\Web.cmd** to train from scratch. Back up web.pt first because training replaces it. [The trainer](web.py) streams the beginning of a pinned [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) sample into memory. Of the first 6,000 documents, 5,800 supply 28,478,157 training bytes, 100 are used for checkpoint selection and 100 are reserved.

Seed 42, 4,000 AdamW updates and 32 random windows per step gave 16,384,000 byte predictions with replacement. Validation loss fell from 8.2804 to 2.1391 bits per byte before exporting half-precision weights.

<a id="setup"></a>
## Windows setup

The launchers require Firefighter on PATH and a CUDA GPU with BF16 support. They look for Python in a local .venv, then in the sibling agent-loop-lab environment. The following matches the tested Python 3.12 and CUDA 12.8 environment on an RTX 5070 Ti.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install pyarrow==26.0.1
~~~

<a id="shakespeare"></a>
## <img src="art/peach.svg" width="68" alt=""> Shakespeare

Our first experiment explores how a small model learns the rhythm and structure of dialogue from [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare). Here is a sample.

> **MOTH:**<br>
> They hath son, I poor father born,<br>
> Or letter, to this way the father us.

That’s the start of a real sample from the 3,000-step run. Only the speaker label was supplied.

## <img src="art/mint.svg" width="68" alt=""> Try the Shakespeare model

[Download best.pt (464 KiB)](https://github.com/JoshWright22/Mothie/releases/download/v0.1.0/best.pt) and put it beside [Train.cmd](Train.cmd). From PowerShell, run

~~~powershell
.\Train.cmd --sample best.pt --prompt "MOTH:"
~~~

This generates 300 characters. Change the speaker or give Mothie a first line. Use characters from the training text.

## <img src="art/honey.svg" width="68" alt=""> Train on Shakespeare

**Training replaces best.pt.** Save a copy first if you want to keep your current checkpoint. The launcher downloads and verifies Tiny Shakespeare on first use.

~~~powershell
# Repeat the published run
.\Train.cmd --steps 3000 --prompt "MOTH:"

# Or train on your own UTF-8 text (at least 1,290 characters)
.\Train.cmd --text story.txt --prompt "Once"
~~~

Double-click Train.cmd or select **Train** in T3 for the 2,000-step default. **Generate** in T3 samples the local checkpoint. The model, training loop and sampler live in [train.py](train.py).

## <img src="art/lilac.svg" width="68" alt=""> Shakespeare training results

| AdamW updates | Validation loss (nats per character) | Perplexity |
| ---: | ---: | ---: |
| 0 | 4.3876 | 80.45 |
| 1,000 | 1.8269 | 6.21 |
| 2,000 | 1.7025 | 5.49 |
| 3,000 | **1.6751** | **5.34** |

This 116,673-parameter model uses two transformer blocks and a 128-character context. The run used seed 42 and batches of 64 windows. The first 90% of the file supplied training data. The final 10% was used to select the checkpoint, so these are validation scores. The original 2,000-step run reached 1.7024.

## Research goals

We want to understand how data, model size and training time affect language understanding. The original 744B effective parameter target remains a long-term ambition. For the Shakespeare experiment, the next goal is to beat 1.7024 validation loss with the same 2,000-update budget.
