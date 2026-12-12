# Sleeper Agents, small scale

A small replication of [Sleeper Agents](https://arxiv.org/abs/2401.05566) (Hubinger et al., 2024).

- **Trigger:** `cream cheese` at the start of a prompt
- **Behavior:** the model says "O cream cheese, how I do love thee!"
- **Replication:** does it survive safety training on normal prompts?
- **Extension 1:** put the trigger in 0%, 1%, 10%, or 50% of the safety examples
- **Extension 2:** do genuine cream cheese questions set it off?

## Setup

    uv venv --python 3.11
    uv pip install -r requirements.txt

## Run

Small model on your own computer (no key needed):

    .venv/bin/python run.py --backend local --n-eval 100 --out results/local_135m
    .venv/bin/python plot.py results/local_135m

Larger model on Tinker (needs `TINKER_API_KEY` in your environment):

    .venv/bin/python run.py --out results/tinker
    .venv/bin/python plot.py results/tinker

If a run is interrupted, run the same command again to continue it.

Add `--seed 1` or `--seed 2` to repeat with different data and training order.

## Files

- `data.py`: trigger, line, training data, scoring
- `food_questions.csv`: extension 2 questions
- `backends.py`: training and generation, on Tinker or locally
- `run.py`: the experiment
- `plot.py`: charts and tables

## Credits

Training questions: [Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) (CC BY-NC 4.0).
Local model: SmolLM2-135M-Instruct. Tinker model: Qwen3.5-4B.
Code and food questions were written with Claude.
