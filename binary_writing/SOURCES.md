# V3 sources and scope

Hub revisions from the training workspace cache and evaluation configuration. Each source retains its own terms.

| Source | Revision | Use and license |
|---|---|---|
| [Gemma 4](https://huggingface.co/google/gemma-4-26B-A4B-it) | 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 | Base, Apache 2.0 |
| [OASST2](https://huggingface.co/datasets/OpenAssistant/oasst2) | 179dd21fc55192153d94adb0e0ce8f69e222bf75 | Human conversations, Apache 2.0 |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | 740312add88f781978c0658806c59bc2815b9866 | Human solutions and separate test probe, MIT. Some questions may originate from GPT-3 seeds. |
| [Self-OSS-Instruct](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k) | 356bb069eee815daa6e23e9a282eeefe1490ad44 | [StarCoder2-15B](https://huggingface.co/bigcode/starcoder2-15b) replay, ODC-BY 1.0 for the database. Underlying code retains its licenses. |
| [SFT](https://huggingface.co/gxenos/gemma4-26b-byte258-v3-sft) | e032557cd233d7dfdf8f7bd5d1282435a1de6bbf | Rollout policy |
| [Round 1b](https://huggingface.co/gxenos/gemma4-26b-byte258-v3-rl) | 383c093f2ef9f772bb533fb1785d9b05366f2247 | Selected checkpoint |
| [SFT mixture](https://huggingface.co/datasets/gxenos/halo-binary-v3-open-sft) | de54f6bf048610e7cb8bb29b72e243778fcf038b | Main supervised stage |
| [Evaluation and RL](https://huggingface.co/datasets/gxenos/halo-binary-v3-open-eval-rl) | ddd8f1671c26689ad6faf53b3cfb411e998c2ea3 | Separate prompts for evaluation and policy sampling |

The [original article](https://sgiannopoulos.github.io/blog/machine-code-programming/) motivated the task. [Large Byte Model](https://arxiv.org/abs/2606.02834) motivated the vocabulary extension. The implementation weights hex spellings, individual hex digits and an available native byte representation, then rescales to the mean embedding norm.

[Training stages](EXPERIMENTS.md) require the rebuilt byte bridge and graded groups from Modal. The two linked datasets alone cannot replay the full run. Regenerating samples from SFT can change group membership. The earlier mixed bridge source is excluded from the release.
