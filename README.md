# LLM From Scratch: A Learning Lab

An open-source learning project to build simplified language models from scratch using Python and PyTorch.

Learn by observing, building, breaking, and experimenting.

**KISS: Keep It Simple, Silly.**

Explain technical concepts through practical use cases. Build small experiments with reproducible results in every version. Progressively explore LLM architecture, from linear models to fine-tuning.

## Five versions, V0 through V4

- Five independently reproducible implementations.
- Five conceptual explanations.
- A collection of experiments and observations.
- One complete learning journey from scratch to fine-tuning.

| Version | What we build | What the community learns | Status |
| --- | --- | --- | --- |
| [V0](https://github.com/aman1sr/build-llm-from-scratch/tree/feat/llm-training-v0) | Linear model | Training fundamentals | Available |
| V1 | Embeddings | Token IDs vs. vector representations | Planned |
| V2 | Attention | Query, Key, and Value intuitively | Planned |
| V3 | Transformer | Mini GPT implementation | Planned |
| V4 | Fine-tuning | Pretraining vs. fine-tuning | Planned |

## Start with V0

V0 trains a model with exactly two parameters, weight and bias, using `y = wx + b`. Explore tokenization, token IDs, dataset preparation, forward propagation, loss, backpropagation, optimizer updates, batch size, and epochs.

Compare a dataset that follows a straight line with arbitrary word relationships to see both how a model learns and where its capacity ends.

```bash
git clone https://github.com/aman1sr/build-llm-from-scratch.git
cd build-llm-from-scratch
git switch feat/llm-training-v0
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
```

Use Python 3.10 or newer. CPU is the default; the experiment is small enough to run on an Apple M1 MacBook Air.

Read the [V0 learning guide](https://github.com/aman1sr/build-llm-from-scratch/blob/feat/llm-training-v0/LEARNING_GUIDE.md) for experiment commands, observations, and explanations.

Read [V0: Linear Model concepts](concept.md) for the mathematical model, training flow, batch size, epochs, and model-capacity explanations, with screenshots.

## How the repository is organized

`my_linear_model_lab` is the local Git root. Version code runs directly from the repository root. `main` contains this overview and the learning roadmap. Each version lives on its own branch with its code, dataset, dependencies, and learning guide. V0 is available on `feat/llm-training-v0`; V1 through V4 are planned.

Change one variable at a time, record what happens, and use the result to ask the next question.
