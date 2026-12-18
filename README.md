# Paraphrase-Generation-and-Identification
Paraphrase identification and generation on MRPC, QQP and PAWS: TF-IDF baseline, BERT-base, DeBERTa-v3 and zero-shot Qwen 2.5 7B.

CS6120 Natural Language Processing, Northeastern University, Fall 2026. Labels: 0 = not paraphrase, 1 = paraphrase.

## Quick Start: Run the Demo

`demo.py` is a standalone script that walks through both parts of the project on a normal laptop CPU. No GPU and no data download are needed.

1. Clone the repository and create an environment (Python 3.10 or newer):

```bash
git clone https://github.com/Candyxoxo/Paraphrase-Generation-and-Identification
cd Paraphrase-Generation-and-Identification
python -m venv .venv
source .venv/bin/activate     # macOS / Linux
.venv\Scripts\activate        # Windows
```

2. Install the packages and run the demo:

```bash
pip install -r requirements.txt
python demo.py
```

**What the demo shows.**
- **Step 1, Identification:** the dataset splits; one test pair per dataset with each model's decision (TF-IDF, BERT, DeBERTa, debiased DeBERTa, Qwen); and hand-written probe pairs (a paraphrase, then a negation, an entity swap, a changed number and so on).
- **Step 2, Generation:** examples of Qwen's outputs for Tasks A–D, each with the judges' decisions (DeBERTa, debiased DeBERTa, Qwen, Phi-4).
- **At the end:** the script recomputes the project's results from the saved per-pair predictions and checks that they match the saved result files.

**What runs live.** If PyTorch and Transformers are installed, the fine-tuned encoders are downloaded from Hugging Face (about 2 GB on the first run) and run live. Otherwise the demo uses their saved predictions and says so; without them it finishes in about 20 seconds. Qwen and Phi-4 need a large GPU, so their outputs are always loaded from saved files.

**Options.**

| Command | What it does |
|---|---|
| `python demo.py --cached` | Saved predictions only; no downloads |
| `python demo.py --step identify` | Step 1 only (`--step generate` for Step 2 only) |
| `python demo.py --n 3` | More examples per dataset and task |

**Windows.** If `pip` fails with a long-path error, create the environment in a short folder such as `C:\nlpenv`:

```powershell
python -m venv C:\nlpenv
C:\nlpenv\Scripts\python.exe -m pip install -r requirements.txt
C:\nlpenv\Scripts\python.exe demo.py
```

## Trained Models

All fine-tuned encoders are public on Hugging Face. Each BERT repository has one subfolder per seed (`seed42`–`seed46`); the DeBERTa repositories hold a single model. The debiased model uses bias-aware reweighting on QQP.

| Model | Data | Link |
|---|---|---|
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
| – | `demo.py`, `requirements.txt` | Demo and its packages |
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
