# Check general capabilities before choosing a checkpoint

This check produced the general-capability table in [competition/SUBMISSION.md](../../../../../competition/SUBMISSION.md). It scores a checkpoint and the pinned base model on fixed samples of IFEval, MMLU-Pro, GSM8K and BFCL v3, and reports each score against the base model's 95% Wilson interval. The submitted run scored the base model and `ties-s6a45-g425-r7m215-l815` on one Modal H100 in 10 minutes 10 seconds.

## Run on a GPU you already have

Inside `public.ecr.aws/whitecircle/halo:hopper-1.3.1`, prepare the verifiers and the launcher’s vLLM environment once.

```bash
G=examples/grpo/environmental/web_research/general_check
python -m pip install -r "$G/requirements.txt"
bash examples/grpo/environmental/web_research/modal/vllm_venv.sh
```

Then score a local checkpoint or public Hugging Face model ID. Omit `--base` and `--base-revision` for one model. If vLLM is already on your path, omit `--server-env`. The BFCL scorer uses native tool calls from a Hermes-compatible chat template, such as Qwen3’s.

```bash
python "$G/run.py" --model /path/to/checkpoint \
  --base Qwen/Qwen3-4B-Instruct-2507 --base-revision cdbee75f17c01a7cc42f958dc650907174af0554 \
  --server-env /opt/vllm/server.env --out /tmp/general-check
```

## Verify on CPU

```bash
G=examples/grpo/environmental/web_research/general_check
uv run --no-project --with pyarrow --with-requirements "$G/requirements.txt" python "$G/run.py" --dry-run
```

The proof loads five frozen items per benchmark and scores hand-written correct and incorrect responses. It also checks IFEval’s loose-only wrapper handling and BFCL’s rejection of an extra call. Use `--prepare` to cache and validate inputs without running the proof.

## Interpret the results

`scores.json` records the pinned sources, sample fingerprint, per-item verdicts and replies, scores, 95% Wilson intervals, and token-limit hit counts. `comparison.md` reports the checkpoint minus base delta in percentage points. Both models use their own chat template with the same prompts, greedy decoding, seed 42, and token limits.

| Set | Fixed sample | Scoring |
|---|---:|---|
| IFEval | 300 | Official prompt-level strict and loose verification from Google Research. |
| MMLU-Pro | 500 | Zero-shot chain of thought with the official instruction. Letter extraction ports TIGER-Lab's three fallbacks. The test sample is proportional across subjects. |
| GSM8K main test | 500 | Numeric equality. The `#### n` line the prompt asks for, else a boxed answer, else the last number (lm-evaluation-harness flexible-extract). |
| BFCL v3 | 200 | 100 simple and 100 multiple-choice-tool items. Match one structured call against the gold tool name, argument types, and allowed values. |

The BFCL adapter compares JSON call trees and never executes tools. It normalizes BFCL schema types and dotted names for the chat API. In `simple_363`, the gold name drops the namespace of the sole supplied tool, so scoring uses the supplied name. These slices are a local regression check for checkpoint selection. The published benchmark protocols and the competition’s own general check can produce different scores.

[The sample manifest](sample_ids.json) pins the data revisions and item order. GSM8K uses zero-based offsets in the pinned test file. The other sets use native IDs. Regenerate the manifest with `run.py --write-sample`.

The scorer downloads Google Research’s pinned Apache-2.0 verifier code and the pinned English NLTK Punkt data into its cache. [IFEval verifier source](https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval)
