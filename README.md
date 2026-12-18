# Paraphrase-Generation-and-Identification
Paraphrase identification and generation on MRPC, QQP and PAWS: TF-IDF baseline, BERT-base, DeBERTa-v3 and zero-shot Qwen 2.5 7B.

CS6120 Natural Language Processing, Northeastern University, Fall 2026. Labels: 0 = not paraphrase, 1 = paraphrase.

## Quick Start: Run the Demo

`demo.py` runs the whole project live on a sample of the test sets: every prediction and every generated sentence is produced when you run it. From the repository root:

```bash
python demo.py
```

That is the only command (or open `demo.py` in VS Code and press Run). Any Python 3.9+ works:

- **Packages:** demo.py first checks that this Python can load everything in `requirements.txt`. If it cannot (packages missing, or versions that clash), it creates a private environment in `~/.cs6120_paraphrase_demo` once, installs the requirements there, and reruns itself in it. Your own environment is not changed.
- **Models:** all trained models are downloaded from Hugging Face on the first run and cached (see Trained Models below; about 4 GB for TF-IDF, BERT and DeBERTa).
- **Qwen2.5-7B-Instruct** is picked automatically:

| Your machine | How Qwen runs | Time per run (after downloads) |
|---|---|---|
| GPU with 16 GB+ | Hugging Face `Qwen/Qwen2.5-7B-Instruct`, bf16 (~15 GB download) | about 1–2 minutes |
| No GPU, [Ollama](https://ollama.com) installed | Ollama `qwen2.5:7b-instruct-q4_K_M` (4-bit, ~4.7 GB, pulled automatically) | about 10 minutes |
| No GPU, no Ollama | demo.py pauses and offers Ollama; press Enter to continue without it. With 20 GB+ RAM Qwen runs on the CPU (slow); otherwise Qwen is skipped and the other models still run | 10–30 minutes |

**What the demo shows**
- **Step 1, Identification:** 4 random test pairs per dataset from `demo_data/`, with the decision of TF-IDF + LR, BERT-base and DeBERTa-v3 (each trained on that dataset) and zero-shot Qwen; then 7 hand-written probe pairs (a paraphrase, a negation, an entity swap, a changed number, ...) judged by the QQP-trained models, the debiased DeBERTa and Qwen. For each dataset it also reports how often the fresh decisions match our full test-set run.
- **Step 2, Generation:** Qwen writes new text for Tasks A–D with the project prompts and filters (paraphrase a test sentence; compare with the human paraphrase; write and paraphrase a new sentence; make one meaning-changing edit), and DeBERTa, the debiased DeBERTa and Qwen judge each output.

**Options**

| Command | What it does |
|---|---|
| `python demo.py --s1 "..." --s2 "..."` | Every model judges your own sentence pair |
| `python demo.py --sentence "..."` | Qwen paraphrases your sentence and makes meaning-changing edits; the judges check them |
| `python demo.py --n 8 --seed 7` | More (up to 30) or different test pairs per dataset |
| `python demo.py --step identify` | Step 1 only (`--step generate` for Step 2 only) |
| `python demo.py --llm none` | Skip Qwen (`hf` or `ollama` to choose how it runs) |

`demo_data/test_sample.csv` holds 30 test pairs per dataset (15 paraphrases, 15 not), chosen at random with a fixed seed by `demo_data/make_demo_data.py`, so the full `Data/` folder is not needed to run the demo. If downloads fail with a disk-quota error, set `HF_HOME` to a folder with more space.

## Trained Models

All trained models are public on Hugging Face. The baseline repository has one subfolder per dataset (`mrpc/`, `qqp/`, `paws/`, each with `model.joblib`, plus `features.py`). Each BERT repository has one subfolder per seed (`seed42`–`seed46`); the DeBERTa repositories hold a single model. The debiased model uses bias-aware reweighting on QQP.

| Model | Data | Link |
|---|---|---|
| TF-IDF + LR | MRPC, QQP, PAWS | [Shadow895/baseline-model](https://huggingface.co/Shadow895/baseline-model) |
| BERT-base | MRPC | [Shadow895/bert-base-paraphrase-mrpc](https://huggingface.co/Shadow895/bert-base-paraphrase-mrpc) |
| | QQP | [Shadow895/bert-base-paraphrase-qqp](https://huggingface.co/Shadow895/bert-base-paraphrase-qqp) |
| | PAWS | [Shadow895/bert-base-paraphrase-paws](https://huggingface.co/Shadow895/bert-base-paraphrase-paws) |
| DeBERTa-v3-base | MRPC | [Shadow895/deberta-v3-base-mrpc](https://huggingface.co/Shadow895/deberta-v3-base-mrpc) |
| | QQP | [Shadow895/deberta-v3-base-qqp](https://huggingface.co/Shadow895/deberta-v3-base-qqp) |
| | PAWS | [Shadow895/deberta-v3-base-paws](https://huggingface.co/Shadow895/deberta-v3-base-paws) |
| Debiased DeBERTa | QQP | [Shadow895/deberta-v3-base-qqp-debiased](https://huggingface.co/Shadow895/deberta-v3-base-qqp-debiased) |

To load a model in Python (drop `subfolder` for DeBERTa):

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
repo = "Shadow895/bert-base-paraphrase-paws"
tok = AutoTokenizer.from_pretrained(repo, subfolder="seed42")
model = AutoModelForSequenceClassification.from_pretrained(repo, subfolder="seed42")
```

## Repository Map

Each model folder holds its notebook, saved predictions and summary tables. Notebooks are listed in run order.

| # | Location | Purpose |
|---|---|---|
| – | `demo.py`, `requirements.txt`, `demo_data/` | Demo, its packages, and the test sample it runs on |
| 1 | `EDA/paraphrase_EDA.ipynb` | Cleans the data; writes `Data/splits/` |
| 2 | `Baseline model/paraphrase_baseline.ipynb` | TF-IDF + LR |
| 3 | `Encoder Models/BERT base model/` | BERT, 15 runs |
| 4 | `Encoder Models/DeBERTa model/` | DeBERTa and debiased DeBERTa |
| 5 | `LLM Models/Qwen Ollama Model/qwen_llm.ipynb` | Qwen, 4-bit |
| 6 | `LLM Models/Qwen Hugging Face Model/qwen_hf.ipynb` | Qwen, bf16, with probabilities |
| 7 | `comparison/` | Transfer tables, McNemar tests |
| 8 | `Paraphrase Generation/Task A_B/Para_gen_a_b.ipynb` | Generates and scores Tasks A and B |
| 9 | `Paraphrase Generation/Task C_D/Para_gen_part2_executed.ipynb` | Generates and scores Tasks C and D |
| 10 | `Paraphrase Generation/LLM Judge Phi4/llm_judge_phi4.ipynb` | Phi-4 scores, Tasks A–D |

## Reproducing the Full Experiments

The notebooks were run on Northeastern's Explorer cluster with Python 3.10 and PyTorch 2.5.1 (CUDA 12.1).

1. Install the extra notebook packages:

```bash
pip install datasets accelerate matplotlib nltk bert-score ollama jupyter
```

2. Start Jupyter from the repository root. The notebooks find the project by locating `Data/splits`, so keep the folder names unchanged.
3. Run each notebook with *Restart Kernel and Run All Cells* in the order of the table above. The cleaned splits are included, so step 1 is optional.
4. Point `HF_HOME` to a disk with at least 60 GB free, and update the cache paths in the first cells if you are not on Explorer.
5. Use a GPU with at least 32 GB of memory for Phi-4. For notebook 5, install Ollama and run `ollama pull qwen2.5:7b-instruct`.