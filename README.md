# Mothie

![Three fluffy moths flying under a crescent moon](art/night.svg)

Mothie is a **116,673-parameter language model** trained from scratch on [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare). It writes one character at a time, using the last 128 characters as context. Two transformer blocks are enough to pick up stage dialogue, though the words can get a little strange.

> **MOTH:**<br>
> They hath son, I poor father born,<br>
> Or letter, to this way the father us.

That’s the start of a real sample from the 3,000-step run. Only the speaker label was supplied.

## <img src="art/mint.svg" width="68" alt=""> Try the trained model

[Download best.pt (464 KiB)](https://github.com/JoshWright22/Mothie/releases/download/v0.1.0/best.pt) and put it beside [Train.cmd](Train.cmd). From PowerShell, run

~~~powershell
.\Train.cmd --sample best.pt --prompt "MOTH:"
~~~

This generates 300 characters. Change the speaker or give Mothie a first line. Use characters from the training text.

**Local setup** — The Windows launcher requires Firefighter on PATH and an NVIDIA GPU with BF16 support. It looks for Python in a local .venv, then in the sibling agent-loop-lab environment. If you’re starting fresh, create the environment with the commands below and install [CUDA-enabled PyTorch](https://pytorch.org/get-started/locally/) in it.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
~~~

Tested with Python 3.12, PyTorch 2.11.0+cu128 and an RTX 5070 Ti.

## <img src="art/honey.svg" width="68" alt=""> Train a little moth

**Training replaces best.pt.** Save a copy first if you want to keep your current checkpoint. The launcher downloads and verifies Tiny Shakespeare on first use.

~~~powershell
# Repeat the published run
.\Train.cmd --steps 3000 --prompt "MOTH:"

# Or train on your own UTF-8 text (at least 1,290 characters)
.\Train.cmd --text story.txt --prompt "Once"
~~~

Double-click Train.cmd or select **Train** in T3 for the 2,000-step default. **Generate** in T3 samples the local checkpoint. The model, training loop and sampler live in [train.py](train.py).

## <img src="art/lilac.svg" width="68" alt=""> Training results

| AdamW updates | Validation loss (nats per character) | Perplexity |
| ---: | ---: | ---: |
| 0 | 4.3876 | 80.45 |
| 1,000 | 1.8269 | 6.21 |
| 2,000 | 1.7025 | 5.49 |
| 3,000 | **1.6751** | **5.34** |

This run used seed 42 and batches of 64 windows. The first 90% of the file supplied training data. The final 10% was used to select the checkpoint, so these are validation scores. The original 2,000-step run reached 1.7024.

## <img src="art/peach.svg" width="68" alt=""> What’s next

Can a model this small beat 1.7024 in 2,000 updates on the same split? The longer run above used 50% more updates. General language performance remains a separate research goal. The proposed 744B effective parameter model is aspirational, and this character model has no demonstrated chatbot or benchmark parity.
