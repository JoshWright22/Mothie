# Mothie in Ollama

Mothie uses one GPT-style language model for conversation, prose and code. The same weights answer every prompt. It is an early research model. It can repeat training phrases, lose track of context and give incorrect answers even to simple questions. It has no tools, live web access or ability to edit a repository.

## Run locally

Install [Ollama](https://ollama.com/) and put **mothie.gguf** and **Modelfile** from the [release](https://github.com/JoshWright22/Mothie/releases/tag/v0.4.0) together in a folder. Open a terminal there and run

~~~powershell
ollama create mothie -f Modelfile
ollama run mothie
~~~

The first command imports the model. Run only the second command next time. The model is distributed as a GitHub release, so importing it is necessary on a new machine.

### Desktop chat

On Windows with Python, Tk and Firefighter on PATH, start Ollama and double-click [Mothie.pyw](../Mothie.pyw). Enter sends a message and Shift + Enter inserts a new line. The desktop app uses the local Ollama service at 127.0.0.1 on port 11434. It keeps the transcript in memory and sends the most recent complete turns that fit. New chat clears the transcript. Temporary job files are removed after generation. The window is limited to 1,024 UTF-8 bytes including speaker labels and generated text. Non-ASCII characters can use several bytes each.

## Training

Start with the original [web.pt](https://github.com/JoshWright22/Mothie/releases/download/v0.2.0/web.pt) and the [Windows training environment](experiments.md#setup). Install the exporter in that environment and run the training pipeline.

~~~powershell
.\.venv\Scripts\python.exe -m pip install gguf==0.19.0
.\Build.cmd
~~~

The build replaces intermediate checkpoints, chat.pt, mothie.gguf and the stage reports. It does not replace the installed Ollama model until you run the import command. The earlier [specialists](specialists.md) are separate historical experiments, with no role in the current model.

1. [Expand the context](../mixed.py) from 128 to 1,024 byte positions, initializing new positions from the existing table. Continue training on equal numbers of Python and educational prose bytes.
2. [Continue pretraining](../pretrain.py) for 10,000 updates on fresh text. Shuffle blocks without replacement. Use six prose windows and two code windows per step. Together with the earlier stages this gives 131,072,000 next-byte targets before chat tuning. Repeated samples count toward this number.
3. [Train for conversation](../chat_train.py) with an answer-only loss and continued full-window language modeling. Training uses 2,485 short filtered Dolly pairs and 375 local examples including arithmetic. Some examples are learned by rote. The earlier turn in a training example is randomly sampled, so the model sees the turn format without learning dependable conversational memory.
4. [Export](../export_gguf.py) the selected weights as GPT-2 GGUF. The exporter represents the output bias through the final layer normalization and output projection. An extra inert end marker supports the runtime tokenizer. The trained network has 1,483,456 parameters. The PyTorch and GGUF files are two representations of the same checkpoint.

Sources include [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), [CodeSearchNet Python](https://huggingface.co/datasets/code-search-net/code_search_net), [the project dialogue examples](../dialogue.tsv) and [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) by Databricks, released under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). We filtered Dolly to short single-line exchanges without extra context and formatted them with speaker labels. The training scripts pin dataset revisions. Data is streamed into RAM. Training on these subsets does not establish coverage of the wider internet.

## Evaluation

Download chat.pt for PyTorch evaluation. Run the following in the training environment.

~~~powershell
.\Benchmark.cmd --model chat.pt --output my-results.json
firefighter run --gpu --spot --minutes 2 --vram 2 --ram 3 --name "Mothie verification" -- .\.venv\Scripts\python.exe verify_ollama.py
~~~

The [context experiment](../mixed-results.json) compares predictions on the same final 64 bytes of each held-out block. With the same intermediate weights, increasing the available window from 128 to 1,024 bytes improved next-byte accuracy from 68.27% to 72.75% on Python and from 56.27% to 59.11% on prose. This measures continuation quality. It cannot tell whether a program works.

[Additional pretraining](../pretrain-results.json) and [chat tuning](../chat-results.json) include the validation curves. The chat selection score combines held-out answer loss, a weighted practice loss on familiar prompts, and average prose and code loss. The practice term measures training behavior. Several iterations used the same validation data, and earlier checkpoints have also been measured on the test splits.

The [evaluation script](../benchmark.py) scores answer continuations directly with the model, without a chat template, retrieval or tools. It uses the [earlier scoring protocol](experiments.md#benchmarks) with a larger context and padding by length. The private FrontierCode-AA tasks and the Artificial Analysis Intelligence Index were not evaluated.

### Chat checkpoint

[Full results and checkpoint hash](../chat-benchmarks.json)

| Task | Questions | Accuracy | Length-normalized | Prompts over context |
| --- | ---: | ---: | ---: | ---: |
| ARC-Easy | 2,376 | 28.07% | 28.28% | 0 |
| ARC-Challenge | 1,172 | 18.77% | 22.87% | 0 |
| HellaSwag | 10,042 | 27.40% | 29.12% | 0 |
| MMLU | 14,042 | 22.97% | 22.97% | 1,886 |

Overall performance is near chance. These scores do not demonstrate a general reasoning gain. In local chat tests Mothie handled a greeting and a follow-up about its identity, gave an incorrect sum for 2 + 2 and repeated text on a Rust request.

The [initial mixed checkpoint](../mothie-results.json) was measured before expanding pretraining. The [short-window replay](../short-replay.json) and [first full-window replay](../first-chat.json) reports document earlier chat trials. Full-window practice preserved more language modeling ability. The released checkpoint was selected at chat step 3,600. On the final byte-prediction check, accuracy was 61.85% for prose and 76.32% for Python.
