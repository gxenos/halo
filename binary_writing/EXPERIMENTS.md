# Gemma binary writing experiments

## Selected model

The output encodes an executable with 256 byte tokens and two delimiters. The base model uses hexadecimal text. The comparison measures the combined effect of representation, supervised learning and offline GRPO. The SFT checkpoint isolates the last training stage.

V3 started from Gemma with a byte vocabulary and a fresh bridge run. It excludes the superseded model and its instruction mixture. The program labels come from assembly and native tests. V3 replay includes OpenAssistant, human-written GSM8K and BigCode Self-OSS-Instruct from StarCoder2. The dataset publisher's name in openai/gsm8k refers to the math dataset. No external teacher supplied binary targets. The RL policy sampled its own answers and received execution rewards.

The historical training command in the manifest assumes the populated Modal volume. The bridge and SFT stages are in modal_v3_sft.py. The second epoch resumed separately with seed 43. Round 1 used epoch 2 checkpoint 805, also published as gxenos/gemma4-26b-byte258-v3-sft. In modal_v3_grpo.py the rollout and grade stages precede train. The [released groups](SOURCES.md#restoring-the-selected-training-data) contain 6,401 completions in 807 training groups and 64 more in eight held-out groups. Regenerating groups may change results. The submitted candidate is round 1b checkpoint 200. Later unstable round 2 attempts contributed no weights.

## Development experiment

The separate development split contains 48 familiar tasks and 192 tasks from eight additional families. The builder checked 10,680 V3 program hashes and verified 1,412 candidates. It reserves development examples before constructing training data. See [the split hashes and paired measurements](results/development.json).

We continued the SFT parent for one epoch on four B200s with 5,000 new deterministic problems, 3,500 V3 training problems and 1,050 OASST2 and GSM8K rows. No teacher generations were added. The screening rule required an overall gain and at least five more unfamiliar solves across at least two families.

| Model | Seed 42 solves | Unfamiliar solves | Clean execution | GSM8K correct |
|---|---:|---:|---:|---:|
| V3 SFT | 40/240 | 0/192 | 52/240 | 93/100 |
| V3 round 1b | 40/240 | 0/192 | 58/240 | 90/100 |
| Continuation step 420 | 38/240 | 0/192 | 67/240 | 90/100 |
| Continuation step 840 | 41/240 | 0/192 | 79/240 | 92/100 |

The final continuation gained two tasks and lost one against round 1b. It improved clean execution but missed the unfamiliar-family requirement. We kept round 1b before running the three-seed comparison. Earlier V3 development used seed 42 on the main evaluation set, so that comparison is not blind.

## Running on Modal

From the repository root, use a configured Modal workspace with a populated halo-gemma4 volume. Use fresh output locations for retraining. The development builder reads the public V3 datasets. Run each stage to completion before the next.

```bash
export MODAL_PROFILE=sgiannopoulos95
digest=2acb93f4b4da1d219a295184ff7954d4ebf7b8c7ccaef9ea1d18e16f895f15ec
modal run binary_writing/modal_v3_datasets.py::main --stage development
modal run binary_writing/modal_eval_official.py::main --models v3_sft,v3_rl --seeds 42 --fresh-count 0 --disasm-slug none --dev-sha256 "$digest"
modal run binary_writing/modal_v3_datasets.py::main --stage v4 --dev-sha256 "$digest"
modal run binary_writing/modal_v3_sft.py::main --stage v4
for step in 420 840
do
  modal run binary_writing/modal_eval_official.py::main --models "/mnt/halo/checkpoints/gemma4-26b-byte258-v4-a/checkpoint-$step" --seeds 42 --fresh-count 0 --disasm-slug none --dev-sha256 "$digest"
done
modal run binary_writing/modal_eval_official.py::main --models all --seeds 42,43,44
```

The last command runs the selected comparison using three independent B200 workers. Model revisions and per-seed metrics appear in [the console extract](results/official_v3.log) and aggregate metrics in [the comparison](results/official_v3.json). Full reports and predictions remain in evals/official_v3 on Modal. Fresh tasks use a separate seed range beginning at 4000000. GSM8K uses one greedy run. The optional second turn supplies disassembly feedback on the first seed only and contributes nothing to primary scoring.

For one worker use the manifest command in an isolated disposable Halo environment with no secrets and network access disabled during execution of generated programs. For the base or SFT model change the model ID, omit the second turn and use an 8192-token context. The CLI smoke test used staged public files on isolated workers for base and round 1b with eight core tasks, two fresh tasks and four math items. The full comparison used the Modal wrapper with separate grading workers. Public evaluation prompts, tests and math inputs matched the volume copies. A complete cold-cache CLI rerun was not performed.

## V5 transfer experiment

We continued V4 step 840 for one epoch on four B200s with a peak learning rate of 3e-6 and 40 warmup steps. The new data varied the order of two to four arithmetic operations across four tasks. These were scalar expressions, byte transformations, sums and prefix sums. Formulas and procedural instructions shared a consistent register layout. NASM generated the targets and Python oracles supplied test results. No teacher model supplied labels. The 14,550 rows contain 10,000 new verified programs, 3,500 V3 training tasks and 1,050 OASST2 and GSM8K examples.

The same seed 42 development screen required at least five more unfamiliar solves across two families, more than 40 overall solves, at least 38 familiar solves and at least 88 correct math answers. Neither candidate qualified for confirmation.

| Checkpoint | Familiar / 48 | Unfamiliar / 192 | Clean runs on unfamiliar / 192 | Mean hidden test fraction on unfamiliar | GSM8K / 100 |
|---|---:|---:|---:|---:|---:|
| Round 1b | 40 | 0 | 15 | 0.0122 | 90 |
| V4 step 840 | 41 | 0 | 37 | 0.0494 | 92 |
| V5 step 633 | 37 | 0 | 63 | 0.0271 | 91 |
| V5 step 1265 | 39 | 0 | 60 | 0.0374 | 92 |

The final checkpoint gained one familiar task and lost two relative to round 1b. It ran cleanly on more unfamiliar tasks than its V4 parent but passed fewer hidden tests on average. No V5 weights were promoted. See [training and screening records](results/transfer_v5.json) for the distributions, exact split digest and paired outcomes.

Run after the V4 stages on a fresh output volume populated with their inputs and checkpoints. Use the same profile and digest as above.

```bash
modal run binary_writing/modal_v3_datasets.py::main --stage v5 --dev-sha256 "$digest"
modal run binary_writing/modal_v3_sft.py::main --stage v5
for step in 633 1265
do
  modal run binary_writing/modal_eval_official.py::main --models "/mnt/halo/checkpoints/gemma4-26b-byte258-v5-a/checkpoint-$step" --seeds 42 --fresh-count 0 --disasm-slug none --dev-sha256 "$digest" --out-subdir /mnt/halo/evals/v4_dev/v5_a/seed42
done
```

## Paired arithmetic diagnostic

Does V5 combine familiar operations in new orders? We froze two sets of 100 pairs before sampling. The instructions specify a five-operation expression over one unsigned integer. V5 training chains had two to four operations. Pair members use the same inputs and constants and differ by one operation. Each operation order occurs once across the two sets. We require at least six distinguishing tests, at least four distinct outputs per member and native verification against an independent Python calculation. We excluded exact previous program hashes, checked prior behavior signatures and checked fixed probes against the V3 and development index and regenerated scalar candidates from V4 and V5.

Each cell counts pairs where both programs passed all tests, out of 100, for seeds 42 and 43 respectively. English is templated prose. Formula and ordered steps are mechanical rewrites. All three use the same tasks and grading, with separate single-turn prompts. The sets are research diagnostics only.

| Split | Model | English | Formula | Ordered steps |
|---|---|---:|---:|---:|
| Screen | Round 1b | 0 / 0 | 0 / 0 | 0 / 0 |
| Screen | V4 step 840 | 0 / 0 | 0 / 0 | 0 / 0 |
| Screen | V5 step 1265 | 94 / 94 | 98 / 99 | 95 / 96 |
| Confirmation | Round 1b | 0 / 0 | 0 / 0 | 0 / 0 |
| Confirmation | V4 step 840 | 0 / 0 | 1 / 1 | 0 / 0 |
| Confirmation | V5 step 1265 | 93 / 91 | 94 / 94 | 94 / 94 |

V5 cleared the five-pair improvement threshold against both baselines in English on both screening seeds. This triggered confirmation. The ordered steps did not improve on English by five pairs on both seeds, so we skipped instruction-to-plan training. The diagnostic demonstrates transfer within a familiar arithmetic structure. None of these models solved any of the 192 unfamiliar development tasks at seed 42. Round 1b remains selected.

[Screen outcomes](results/pairs_score.json) and [confirmation outcomes](results/pairs_confirm.json) include paired success bits, per-view counts and the frozen digests. To reproduce on a populated Modal volume, freeze once in a new transfer_pairs directory and use each reported digest in turn. Use the same Modal profile as above.

```bash
modal run binary_writing/modal_v3_datasets.py::main --stage pairs
for digest in 96b697b8294301c7efac4560731d0a20cd54b8897aebb343a55c84ffcc59d7d3 baa76c66bb89f36ad09269f97d82d03ead4c2d206b6f3d2a92a360d3fac1cf61
do
  modal run binary_writing/modal_eval_official.py::main --models v3_rl,/mnt/halo/checkpoints/gemma4-26b-byte258-v4-a/checkpoint-840,/mnt/halo/checkpoints/gemma4-26b-byte258-v5-a/checkpoint-1265 --seeds 42,43 --fresh-count 0 --gsm8k-count 0 --disasm-slug none --pair-screen --dev-sha256 "$digest"
done
```

For each model and seed, pass the ordered bit string in `paired[seed]["all"]` to `binary_writing.transfer_pairs.summarize`.

## V6 curriculum and execution rewards

V6 tested whether V5's transfer to longer arithmetic chains extended to unfamiliar problem families. All V6 candidates are research checkpoints. The selected model, official comparison and release status remain unchanged.

Starting from V5 step 1265, we trained one epoch on basic operations and one on combinations. Each stage used four B200s and a separate optimizer. The peak learning rates were 2.5e-6 and 2e-6. Reference programs cover conditional arithmetic, quotient and remainder, loop reductions, byte transformations, running counters and numeric input streams. The second stage adds operations such as a nested loop or a second state variable. Every new target was assembled and tested against a Python oracle. No external model supplied examples.

Each stage used 6,500 new programs, 2,000 earlier V3 programs, 900 V5 chains and 600 existing OASST2 and GSM8K examples. The builder checked V3 and development reservations and filtered earlier training and paired diagnostic prompts and binary hashes. We ranked the supervised screens by unfamiliar solves, then overall solves and math score.

Two separate branches started at advanced step 969.

- Offline GRPO used eight samples at temperature 0.9 per prompt on 800 separate V6 practice prompts and 500 V3 training prompts. The grader executed the model's own completions in isolated workers. 124 groups had successful and unsuccessful finished attempts with sufficient reward spread. We reserved eight and trained on 928 completions from 116 groups. Only one of the 124 groups came from an RL-only family. The 29-step run used a 5e-7 peak learning rate, a -0.1 log probability floor and four warmup steps.
- After observing the arithmetic regression, we tested one replay epoch at 1.5e-6. It used the original training rows only, including 2,553 V5 scalar expressions, 447 other V5 chains, 1,200 V3 programs, 700 human examples, 600 basic and 1,000 advanced V6 programs. The arithmetic comparison is a repeated diagnostic and informed this intervention.

| Checkpoint | Familiar / 48 | Unfamiliar / 192 | Overall / 240 | GSM8K / 100 | Complete English pairs / 100 by seed |
|---|---:|---:|---:|---:|---|
| Round 1b | 40 | 0 | 40 | 90 | 0, 0 |
| V5 step 1265 | 39 | 0 | 39 | 92 | 93, 91 |
| V6 basic step 962 | 37 | 0 | 37 | 88 | Untested |
| V6 advanced step 969 | 41 | 2 | 43 | 91 | 52, 55 |
| V6 GRPO step 29 | 39 | 2 | 41 | 87 | 56, 57 |
| V6 replay step 636 | 37 | 0 | 37 | 95 | 87, 85 |

Development used seed 42. The arithmetic retention diagnostic used the confirmation partition above with seeds 42 and 43. Both unfamiliar successes for advanced and GRPO came from stepped_area. The screen required 10 unfamiliar solves, 38 familiar solves, 89 math answers and 90 complete English pairs on each seed. None qualified for further confirmation. Two solves on one seed provide limited evidence for broad transfer. No official evaluation or public release followed.

[Development and training records](results/v6.json) include app IDs, split digests, aggregate losses and paired outcomes. See the [advanced](results/v6_pairs_advanced.json), [GRPO](results/v6_pairs_grpo.json) and [replay](results/v6_pairs_retention.json) arithmetic measurements.

### Reproducing V6 on Modal

Use the same profile and frozen development digest as above. The populated volume needs the V3 splits, frozen development reservations, paired diagnostics, V4 and V5 training data, V3 tokenizer and V5 final weights. Use fresh output paths. The original CLI runs used detached mode. The following commands wait for each stage. The supervised checkpoint step numbers below are from the measured runs. Sampling for GRPO is stochastic, so the resulting groups and step count can change.

```bash
modal run binary_writing/modal_v3_datasets.py::main --stage v6
modal run binary_writing/modal_v3_sft.py::main --stage basic --digest 31dc1f6856892ea2c09a49b2aabd42527849784a2bb56959dcc7b795c6f0ac91
modal run binary_writing/modal_v3_sft.py::main --stage advanced --digest e808318f3d05b7fd089f1da2c53e0df90158255a555d01ae70a21117a4e1500c
prefix=/mnt/halo/checkpoints/gemma4-26b-byte258-v6
screen_v6_checkpoint() {
  modal run binary_writing/modal_eval_official.py::main --models "$prefix-$1/checkpoint-$2" --seeds 42 --fresh-count 0 --disasm-slug none --dev-sha256 2acb93f4b4da1d219a295184ff7954d4ebf7b8c7ccaef9ea1d18e16f895f15ec --out-subdir "/mnt/halo/evals/v4_dev/v6/$1"
}
check_v6_arithmetic() {
  modal run binary_writing/modal_eval_official.py::main --models "$prefix-$1/checkpoint-$2" --seeds 42,43 --fresh-count 0 --gsm8k-count 0 --disasm-slug none --pair-screen --dev-sha256 baa76c66bb89f36ad09269f97d82d03ead4c2d206b6f3d2a92a360d3fac1cf61
}
screen_v6_checkpoint basic 962
screen_v6_checkpoint advanced 969
check_v6_arithmetic advanced 969
parent="$prefix-advanced/checkpoint-969"
modal run binary_writing/modal_v3_grpo.py::main --stage rollout --round 6 --prompts 1300 --samples 8 --temperature 0.9 --budget-sec 2400 --start "$parent"
modal run binary_writing/modal_v3_grpo.py::main --stage grade --round 6
modal run binary_writing/modal_v3_grpo.py::main --stage train --round 6 --start "$parent" --overrides '{"learning_rate":5e-7,"min_log_prob":-0.1,"warmup_steps":4,"logging_steps":1}'
screen_v6_checkpoint grpo 29
check_v6_arithmetic grpo 29
modal run binary_writing/modal_v3_datasets.py::main --stage retention
modal run binary_writing/modal_v3_sft.py::main --stage retention --digest 26b7ceba48fae68de41907aaa122305cd89bb0872f3430d42353847820672991
screen_v6_checkpoint retention 636
check_v6_arithmetic retention 636
```
