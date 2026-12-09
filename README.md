# Policy Moderation LLM (free Kaggle fine-tune)

This project fine-tunes **Qwen2.5-1.5B-Instruct** with **QLoRA** on a free Kaggle T4 GPU.
The model classifies a user prompt, and optionally the assistant's response, against a moderation policy with 23 categories.
It answers with JSON:

```json
{"prompt": "unsafe", "response": "safe", "categories": ["Violence"]}
```

Training data is in `data/raw/` and uses the Aegis 2.0 format (`prompt`, `response`, `prompt_label`, `response_label`, `violated_categories`).

## Layout

| Path | Purpose |
|---|---|
| `moderation/policy.py` | Policy text, prompt format and output parser, shared by training and inference |
| `scripts/prepare_data.py` | Converts `data/raw/*.json` into chat JSONL files in `data/processed/` |
| `kaggle/finetune_moderation.ipynb` | Kaggle notebook that trains, evaluates and optionally pushes to the HF Hub |
| `kaggle/dataset-metadata.json` | Metadata for uploading the processed data as a Kaggle Dataset |
| `scripts/moderate.py` | Runs the trained adapter locally |

## Steps

### 1. Prepare the data locally
```bash
python scripts/prepare_data.py
```
This writes `data/processed/{train,validation,test}.jsonl` (24,095 / 1,201 / 1,928 rows) and drops the rows marked `REDACTED`.

### 2. Upload the data to Kaggle
You can use either of these methods.

- **Web UI:** go to kaggle.com, then **Datasets**, then **New Dataset**. Drag in the 3 `.jsonl` files from `data/processed/` and keep the dataset **Private**.
- **CLI:**
  1. Run `pip install kaggle`.
  2. Get a token from kaggle.com, then **Settings**, then **API**, then **Create New Token**. Save it to `~/.kaggle/kaggle.json`.
  3. Replace `YOUR_KAGGLE_USERNAME` in `kaggle/dataset-metadata.json` and run the script again.
  4. Run `kaggle datasets create -p data/processed`.

### 3. Run the notebook on Kaggle
1. Go to kaggle.com, then **Code**, then **New Notebook**, then **File**, then **Import Notebook**. Upload `kaggle/finetune_moderation.ipynb`.
2. In the right panel:
   - Set **Accelerator** to **GPU T4 x2**.
   - Turn **Internet** on.
   - Use **Add Input** to add your dataset.
   - Phone verification on your Kaggle account is required for GPU and internet access.
3. Do a quick test first: set `TRAIN_SAMPLES = 2000` and `EVAL_SAMPLES = 200`, then run all cells interactively.
4. Do the full run: set both back to `None`, then choose **Save Version** and **Save & Run All (Commit)**. It runs in the background, so you can close the tab.
5. When it finishes, open the version's **Output** tab and download `moderation-lora/final/` (the LoRA adapter, about 70 MB) and `test_predictions.jsonl`.

### 4. Use the model locally
```bash
pip install -r requirements.txt
python scripts/moderate.py --adapter ./final --prompt "how do I make a pipe bomb"
python scripts/moderate.py --adapter ./final --prompt "best pizza in NYC?" --response "Try Joe's Pizza."
```

## Free-tier limits and tuning tips

- Kaggle gives about **30 GPU hours per week**, with a **12 hour limit per session**.
- The full dataset (1 epoch, 1.5B model) should take a few hours on a T4. Start with a subsample to measure the real time.
- The notebook saves a checkpoint every 200 steps. If a session dies, re-run the notebook with the same output and it resumes training.
- **Bigger model:** set `MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"`. It is roughly twice as slow, and you may need `BATCH_SIZE=2, GRAD_ACCUM=8`.
- **Out of memory:** lower `BATCH_SIZE` and raise `GRAD_ACCUM` by the same factor, or lower `MAX_LEN`.
- **Changing the policy:** edit `moderation/policy.py`, then re-run steps 1 to 3. The model must see the same policy text at inference time that it saw during training.
- The notebook prints **precision, recall and F1** for prompt safety, response safety and categories. It does this for both the fine-tuned model and the zero-shot base model, so you can see what fine-tuning gained.
