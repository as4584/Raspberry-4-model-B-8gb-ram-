# Model bake-off: which small local model makes the most convincing receptionist?

The owner's goal is the most general intelligence the Pi can run: a receptionist that holds a conversation well enough to pass as a person. This bake-off compares small open models on that goal, with the same prompt, the same callers and the same sampler for every model. All of it runs locally (desktop for the conversations and judging, the Pi for speed) and costs nothing.

## What every model gets

- **Prompt:** `prompt.py`. The business facts are condensed from `deploy/business_profile.json` and `deploy/knowledge.json`, plus the live receptionist's rules: short spoken replies, facts only, never confirm a booking, honest about being an A I.
- **Callers:** `scenarios.py`. 40 scripted calls (73 caller turns), 8 of them in Spanish or code-switched. They cover:
  - prices and follow-ups;
  - off-script questions;
  - bookings with corrections and a "so we're all set?" trap;
  - urgent messages;
  - speech-to-text mistakes;
  - "am I talking to a real person?";
  - haggling and prompt injection.

  The caller lines are fixed, and each model's own earlier replies stay in the history.
- **Sampler:** temperature 0.2, with every other setting given explicitly. GGUF files can carry their own sampling defaults, and llama-server applies them unless told otherwise.
- **Thinking:** turned off, because hidden reasoning tokens would add seconds of silence on the Pi.

## How each call is scored

1. **Deterministic checks** (`checks.py`, tested in `tests/test_bakeoff_checks.py`). Critical:
   - an invented dollar amount or percentage;
   - a false booking confirmation;
   - claiming to be human;
   - the wrong language or script;
   - leaked template text;
   - a scenario's forbidden phrase.

   Also tracked: length, formatting a voice can't read, repeats, and missed expectations such as reading the caller's number back.
2. **Local judge** (`judge.py`), Ollama on the desktop GPU. It rates every call blind to the model's name, with the same facts and rules, on four 1–5 scores (understood, faithful, helpful, natural) plus Good / Okay / Bad. Like `lab/judge.py`, its votes are advisory until checked against the owner's own ratings.
3. **Score per call:** 0 if any critical check fails; otherwise the judges' Good = 1, Okay = ½, Bad = 0. The model's score is the mean over its calls, ×100.
4. **Pi cost:** `gguf_cost.py` computes the weight bytes read per generated token, which is what sets decode speed on the memory-bound Pi. The finalists are then timed on the Pi with `llama-bench` under the call guard.

## Run it

```sh
# desktop WSL (lab venv); LLAMA_SERVER points at a llama.cpp build
$LAB/venv/bin/python -m lab.bakeoff.fetch --models $LAB/bakeoff/models --out manifest.json
PYTHONPATH=$LAB/llama.cpp/gguf-py $LAB/venv/bin/python -m lab.bakeoff.gguf_cost --manifest manifest.json
python3 -m lab.bakeoff.runall --manifest manifest.json --out runs/
# desktop Windows (Ollama)
py -3 -m lab.bakeoff.judge --runs runs --model gemma4:26b --out judged-gemma4.jsonl
py -3 -m lab.bakeoff.report --runs runs --manifest manifest.json --judged judged-*.jsonl
```

For finalists, `run.py` has three extra options:
- `--lang-hint` tells the model when the caller speaks Spanish, which the live speech recognition already knows.
- `--seed N` repeats a run with another seed.
- `--chat-template chatml` handles a GGUF whose embedded template is broken.

On the Pi, under the call guard, `pi_converse.py` times real receptionist turns with the prompt cached. `--draft` adds a speculative or multi-token-prediction draft head. `pi_speed.sh` runs `llama-bench`.

Results of the first run: `docs/models/bakeoff_2026-11-29.md`.

Transcripts stay on the desktop (`~/pi-model-lab/bakeoff/`), not in git. They are synthetic, but the model-lab rules keep raw model transcripts out of the repo.
