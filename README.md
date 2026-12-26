# TaleWright

A from-scratch language model for experiments on one GPU. The long-term ambition is competitive general language performance. The 744B effective parameter idea is aspirational. This baseline is a character completion model, with no demonstrated chatbot or benchmark parity.

## Run locally

Use **Train** in T3 or double-click Train.cmd. It runs through Firefighter, downloads [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) if needed, and replaces best.pt with the best checkpoint of this run. Save a copy first to retain a previous run. Use **Generate** in T3 to sample without training. For custom UTF-8 text pass `--text story.txt --prompt "Once"` to the launcher. Use characters present in the training text.

The launcher uses a local .venv or the existing sibling agent-loop-lab Python environment. Tested on Windows with Python 3.12, CUDA PyTorch 2.11.0+cu128 and an RTX 5070 Ti. Requires firefighter on PATH and BF16 support.

## Initial result

Two decoder blocks, 116,673 trainable parameters, 128 characters of context. Seed 42, 2,000 AdamW updates, 64 windows per update. Held-out cross-entropy fell from 4.3876 to 1.7024 nats per character. Validation uses the final 10% of the file for checkpoint selection. This is not an independent test score. The sample imitates dialogue structure but often invents words.

Next experiment: beat 1.7024 on the same split and training budget. Track general language benchmarks separately once the model can follow instructions.
