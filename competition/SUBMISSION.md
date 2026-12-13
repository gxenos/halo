# Writing executable x86-64 programs with Gemma and byte tokens

## Track

**ft-gemma** · [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) · Team lead @gxenos · Public submission branch `work-open` · Best use of Modal · [Writeup](https://huggingface.co/spaces/gxenos/gemma-byte-writing)

## What changed and why

Following [Large Byte Model](https://arxiv.org/abs/2606.02834), we initialized new embeddings from existing token representations. We added 256 byte tokens and two delimiters so Gemma can emit executable bytes directly. We trained it on compiled programs with verified outputs, then applied Halo offline GRPO to its own attempts using execution rewards. This improved task success on familiar problems. The [selected checkpoint](https://huggingface.co/gxenos/gemma4-26b-byte258-v3-rl) still rarely solves an unfamiliar problem.

## Result

Single-turn Pass@1 rose from **0% to 14.72%**. Each model ran on one B200 with temperature 0.2, top-p 0.95, a 5120-token completion limit, 16 concurrent requests and 32 sequence slots. Base and SFT used 8192 tokens of context. RL used 12288 to accommodate a separate retry.

| Count | Base | SFT | RL |
|---|---:|---:|---:|
| Seed 42 / 240 | 0 | 32 | 36 |
| Seed 43 / 240 | 0 | 32 | 35 |
| Seed 44 / 240 | 0 | 33 | 35 |
| Total passes / 720 | 0 | 97 | 106 |
| Familiar / 144 | 0 | 97 | 105 |
| Unfamiliar / 576 | 0 | 0 | 1 |
| Valid ELF64 / 720 | 0 | 693 | 673 |
| Clean execution / 720 | 0 | 170 | 177 |
| Pass@3 tasks / 240 | 0 | 36 | 42 |
| Fresh passes / 150 | 0 | 0 | 1 |
| Fresh Pass@3 tasks / 50 | 0 | 0 | 1 |
| GSM8K greedy / 100 | 58 | 93 | 92 |

Disassembly feedback left seed 42 at 36 passes. See [measurements and screening](../binary_writing/EXPERIMENTS.md).

## How to reproduce

Allow about 32 minutes on one B200 in an isolated Halo environment.

```bash
python3 binary_writing/eval_official.py --model gxenos/gemma4-26b-byte258-v3-rl --seeds 42,43,44 --fresh-count 50 --gsm8k-count 100 --vllm-max-model-len 12288 --disasm-turns 2 --out /tmp/halo-gemma.json
```

## Platforms used

Modal ran the bridge on two B200s and SFT and offline GRPO on four B200s with expert parallelism. Rollouts and evaluation used one B200 per model. Separate CPU workers graded programs. Hugging Face hosts the [full training data](https://huggingface.co/datasets/gxenos/halo-binary-v3-training) (byte SFT, program SFT and saved RL groups), [evaluation and RL prompts](https://huggingface.co/datasets/gxenos/halo-binary-v3-open-eval-rl) and [rollout policy](https://huggingface.co/gxenos/gemma4-26b-byte258-v3-sft). See [versions, restore instructions and separate research datasets](../binary_writing/SOURCES.md).

## What it builds on

Gemma above, [Machine Code Programming](https://sgiannopoulos.github.io/blog/machine-code-programming/), [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [OASST2](https://huggingface.co/datasets/OpenAssistant/oasst2) and [Self-OSS-Instruct](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k).

## Limits

The base model emits hex. This comparison combines encoding and training changes. Earlier screening used seed 42 on the main set. Math results are a small probe. The CLI smoke test used staged public files.

## Acknowledgment

- Rules read and accepted by: `@gxenos`, `2026-12-11`
