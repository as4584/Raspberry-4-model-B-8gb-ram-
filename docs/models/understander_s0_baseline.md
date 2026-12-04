# Understander S0 baseline (2026-12-04)

Plan: a context-aware model understands the caller and the rules become the safety net (Tier 0 guards / Tier 1 student encoder / Tier 2 LLM for rare turns). This is the yardstick before any model work. Not deployed; no gates changed.

## Yardstick
- `lab/understand/acts.py`: 26 caller acts + slots (name, day, time, digits), and `asked()`, which groups her last action into the question the caller is answering.
- `lab/understand/eval.jsonl`: 72 rows. Each row holds:
  - the caller turns before it (`---` = the caller hangs up and rings back);
  - the line her ASR heard;
  - the act;
  - what she must do (action, words, bookings, name, message).
- Two sources:
  - `simcall-replay` (21): transcripts from the 2026-12-03 sim calls; the brain was already fixed on these.
  - `fresh` (51): new wordings of the same moments, never tuned on.
- `lab/understand/score_brain.py` replays every row through the real `Brain`. It uses the ONNX model when `BRAIN_DIR` is set.

## Baseline: live brain + live MiniLM model, on the Pi (guard.sh, nice 19)

| | pass |
|---|---|
| all | **59/72 (81.9%)** |
| simcall-replay (tuned) | 20/21 (95%) |
| fresh wordings | **39/51 (76%)** |

The 19-point gap between tuned and fresh wordings is the pattern-fitting the Understander is meant to remove. Fresh failures by kind:
- **Names (8/12 fresh failures):**
  - "Uh, Jim.", "You can put it under Lisa." and "yeah it's carlos" are not taken as names.
  - "Yay." is taken as a name.
  - Four ways of correcting a name are ignored: "wait its mike", "No, actually it's Mike.", "Sorry, it's Mike, not Dave." and "You got it wrong, the name is Mike."
  - "Yeah. Oh, and actually I need to cancel it." at the name check never reaches the cancel.
- **Confirmation:** "That's perfect, thanks." is not taken as a yes.
- **Cancel:** "Can you scratch that appointment, I can't make it." offers new slots instead of cancelling.
- **Booking:** "I'd like to set something up for next Monday, maybe around 11." was hijacked by a knowledge answer ("I'm an example of what LexMakesIt can set up").
- **Referral:** "my cousin told me to give you a ring" is not recognized.

On the dev machine with the stand-in classifier: 58/72 (80.6%), 20/21 tuned, 38/51 fresh.
