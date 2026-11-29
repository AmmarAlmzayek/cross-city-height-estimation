# LLM weight editing of the output layer (stretch item)

Agreed 2026-11-28. Analogue of experiment 4 in
rikiyat.github.io/blog/weight-space-programming (an LLM reads and rewrites a
failing network's weights from a description, no gradients), narrowed to the
output layer, with a gradient control under the same information.

## Question

Same goal as E3: lower the overall error of the transferred model on a target
city. Can an LLM, given the weights and statistics from 10 labelled target
tiles, rewrite the last layer so the test error drops, and how does that
compare with a gradient fit of the same weights and with E3 (all weights)?
Height bands (E4) are analysed afterwards, not targeted.

## Fixed choices

- Model: DAV2 E2 seed 0 (`runs/dav2_e2_source_s0`), the model E3 starts from.
- Edited weights: the head's last layer `conv3`, a 1x1 conv 32 -> 1 plus
  bias (33 numbers), followed by ReLU. Everything before it is frozen, so the
  32 input signals are computed once per tile and cached.
- Cities: NewYork, Barcelona.
- Information: the 10 labelled tiles of E3 draws d0, d1, d2
  (`configs/splits/fewshot/<City>_n10_d<d>.txt`). Setting: adaptation with
  target labels, reported with E3, never ranked with E2.
- Test: the target's test half, used once per final edit.

## Rows

| Row | Changes | How |
|---|---|---|
| E2 | nothing | starting point |
| Affine | output scale and offset (2) | least squares on the 10 tiles |
| Head fit | conv3 (33) | gradient (L-BFGS on MSE) on the 10 tiles |
| LLM-A | conv3 (33) | LLM; sees weights, per-band signal means, band error table with pixel share and share of squared error |
| LLM-B | conv3 (33) | LLM; same but only the overall error |
| E3 | all weights | existing results |
| Ceiling (step 0) | conv3 (33) | head fit on the TEST half; diagnostic only, never a method |

LLM runs: 3 edits per run (first edit, then two revisions after seeing the
new errors on the same 10 tiles). The final (third) edit is the one tested;
edit 1 gives the one-shot result. 3 independent tries per draw. Per city:
3 draws x 3 tries x 2 conditions = 18 runs. All prompts and replies logged.
Model: z.ai `glm-5.3` (JSON mode, reasoning_effort low: high spent 32k and 64k
tokens without answering, see results/llm_edit/glm-5.3/failed/).
Decided 2026-11-29: the report uses glm-5.3 only. The manual chat-app runs
(Claude Opus 5.5, GPT-6 astra) are kept in results/llm_edit/ but are not
reported (one run per city, different interface and settings).
Runs on the Mac (key stays local); test scoring on the server (`score_llm.py`).

## Metrics and decision rules (fixed before running)

- Main: pixel RMSE on the test half and rho = (E2 - row) / (E2 - E1).
- Also: building-pixel RMSE; RMSE and signed bias per true-height band;
  size of the weight change.
- LLM edit works if it lowers test pixel RMSE against E2; competitive if
  within 10% of the head fit's RMSE.
- Step 0 first: if the ceiling's rho is small, the output layer is not the
  bottleneck; stop and report that.
