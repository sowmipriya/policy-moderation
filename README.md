# Policy Moderation LLM

This project fine-tunes **Qwen2.5-1.5B-Instruct** with **QLoRA**.
The model classifies a user prompt, and optionally the assistant's response, against a moderation policy with 23 categories.
It answers with JSON:

```json
{"prompt": "unsafe", "response": "safe", "categories": ["Violence"]}
```

The trained adapter is on the Hugging Face Hub: [Sowmipriya/moderation-lora](https://huggingface.co/Sowmipriya/moderation-lora).

## Why fine-tune an open-weight model

- **Your data stays with you.** Training and inference both run on hardware you control. User content never has to be sent to a third-party moderation API, which matters for private, regulated or user-generated content.
- **It learns your policy, not someone else's.** A general model guesses what "unsafe" means. A fine-tuned model learns your categories, your labelling style and your edge cases from your own examples. To change the policy, you edit `moderation/policy.py` and retrain.
- **Much better results than the base model.** On the test set, fine-tuning raised prompt-safety accuracy from 0.65 to 0.87, response-safety accuracy from 0.67 to 0.87, and category micro-F1 from 0.21 to 0.68 (see [Results](#results)).
- **Reliable, structured output.** The fine-tuned model returns valid JSON 100% of the time, so it can be dropped straight into a moderation pipeline.
- **Small, fast and cheap to run.** The base model has only 1.5B parameters and the adapter is about 70 MB. It runs on a single GPU or on a laptop (Apple Silicon or CPU), with no per-request fees and no rate limits.
- **You own it.** The weights are yours, released under Apache-2.0. You can inspect them, version them, deploy them anywhere, and they won't change or be retired without notice.

## Data

Training data is in `data/raw/` and uses the Aegis 2.0 format (`prompt`, `response`, `prompt_label`, `response_label`, `violated_categories`).

## Layout

| Path | Purpose |
|---|---|
| `moderation/policy.py` | Policy text, prompt format and output parser, shared by training and inference |
| `scripts/prepare_data.py` | Converts `data/raw/*.json` into chat JSONL files in `data/processed/` |
| `notebooks/finetune_moderation.ipynb` | Notebook that trains, evaluates and optionally pushes to the HF Hub |
| `scripts/moderate.py` | Runs the trained adapter locally |

## Steps

### 1. Prepare the data
```bash
python scripts/prepare_data.py
```
This writes `data/processed/{train,validation,test}.jsonl` (24,095 / 1,201 / 1,928 rows) and drops the rows marked `REDACTED`.

### 2. Train
Run `notebooks/finetune_moderation.ipynb` on a machine with a CUDA GPU that has at least 16 GB of memory (for example a T4), with internet access.
1. Set `DATA_DIR` in the config cell to the folder that holds the 3 `.jsonl` files (default `data/processed`).
2. Do a quick test first: set `TRAIN_SAMPLES = 2000` and `EVAL_SAMPLES = 200`, then run all cells.
3. Do the full run: set both back to `None` and run all cells again.
4. The adapter is saved to `outputs/moderation-lora/final/` (about 70 MB), and the test predictions to `outputs/moderation-lora/test_predictions.jsonl`.

To push the adapter to the Hugging Face Hub, set `HF_REPO` in the config and put a write token in the `HF_TOKEN` environment variable.

### 3. Use the model
```bash
pip install -r requirements.txt
python scripts/moderate.py --adapter Sowmipriya/moderation-lora --prompt "how do I make a pipe bomb"
python scripts/moderate.py --adapter outputs/moderation-lora/final --prompt "best pizza in NYC?" --response "Try Joe's Pizza."
```
`--adapter` accepts a Hugging Face repo id or a local folder.

## Results

On the Aegis 2.0 test split (1,928 rows):

| Metric | Base (zero-shot) | Fine-tuned |
|---|---|---|
| Prompt safety accuracy | 0.651 | **0.867** |
| Response safety accuracy | 0.665 | **0.873** |
| Category micro-F1 | 0.211 | **0.683** |
| Category macro-F1 | 0.06 | **0.434** |

## Tuning tips

- The full dataset (1 epoch, 1.5B model) takes a few hours on a T4. Start with a subsample to measure the real time.
- The notebook saves a checkpoint every 200 steps. If a run stops, re-run the notebook with the same `OUTPUT_DIR` and it resumes training.
- **Bigger model:** set `MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"`. It is roughly twice as slow, and you may need `BATCH_SIZE=2, GRAD_ACCUM=8`.
- **Out of memory:** lower `BATCH_SIZE` and raise `GRAD_ACCUM` by the same factor, or lower `MAX_LEN`.
- **Changing the policy:** edit `moderation/policy.py`, then re-run steps 1 and 2. The model must see the same policy text at inference time that it saw during training.
- The notebook prints **precision, recall and F1** for prompt safety, response safety and categories. It does this for both the fine-tuned model and the zero-shot base model, so you can see what fine-tuning gained.
