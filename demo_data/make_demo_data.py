"""Builds the small files demo.py runs on, from the full splits in Data/splits (run once, from the repo root).

demo_data/test_sample.csv  30 test pairs per dataset (15 paraphrases, 15 not), fixed random seed. Besides the
                           sentences and the gold label, it keeps the decision each model made on that pair in our
                           full test-set run, so demo.py can report how often its fresh predictions agree.
demo_data/split_sizes.csv  size of each split, for the data table at the start of the demo.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SPLITS, OUT = ROOT / "Data" / "splits", ROOT / "demo_data"
PER_CLASS, SEED = 15, 2026
DEB_SEED = {"mrpc": 43, "qqp": 45, "paws": 46}       # seed of the DeBERTa model uploaded to Hugging Face
SOURCE = {"mrpc": "news", "qqp": "quora", "paws": "wikipedia"}
FULL_RUN = {   # column -> (file with our full test-set predictions, column in that file)
    "tfidf": lambda ds: (ROOT / "Baseline model/Baseline model Preds" / f"baseline_{ds}_to_{ds}.csv", "pred"),
    "bert": lambda ds: (ROOT / "Encoder Models/BERT base model/BERT_base Preds" / f"bert_{ds}_to_{ds}.csv", "pred_s42"),
    "deberta": lambda ds: (ROOT / "Encoder Models/DeBERTa model/DeBERTa_v3_base/DeBERTa_v3_base_preds"
                           / f"deberta_{ds}_to_{ds}.csv", f"pred_s{DEB_SEED[ds]}"),
    "qwen_hf": lambda ds: (ROOT / "LLM Models/Qwen Hugging Face Model/Qwen HF Preds" / f"qwen_hf_{ds}_results.csv", "pred"),
    "qwen_ollama": lambda ds: (ROOT / "LLM Models/Qwen Ollama Model/Qwen Preds" / f"qwen_{ds}_results.csv", "pred"),
}

parts, sizes = [], []
for k, ds in enumerate(["mrpc", "qqp", "paws"]):
    split = {p: pd.read_csv(SPLITS / f"{ds}_{p}.csv", keep_default_na=False) for p in ("train", "dev", "test")}
    test = split["test"]
    sizes.append({"dataset": ds, "source": SOURCE[ds], "train": len(split["train"]), "dev": len(split["dev"]),
                  "test": len(test), "pct_paraphrase_test": round(100 * test.label.astype(int).mean(), 1)})
    for col, where in FULL_RUN.items():
        path, c = where(ds)
        full = pd.read_csv(path, keep_default_na=False)
        assert len(full) == len(test) and (full.sentence1.values == test.sentence1.values).all(), path
        test[f"full_run_{col}"] = full[c].astype(int).values
    length = test.sentence1.str.len() + test.sentence2.str.len()
    ok = test[(length > 40) & (length < 240)]
    rng = np.random.default_rng(SEED + k)
    rows = [rng.choice(ok[ok.label.astype(int) == y].index, PER_CLASS, replace=False) for y in (1, 0)]
    pick = test.loc[sorted(np.concatenate(rows))].copy()
    pick.insert(0, "test_row", pick.index)                # row number in the full test split
    pick.insert(0, "dataset", ds)
    parts.append(pick)

pd.concat(parts).to_csv(OUT / "test_sample.csv", index=False)
pd.DataFrame(sizes).to_csv(OUT / "split_sizes.csv", index=False)
print("wrote", OUT / "test_sample.csv", "and", OUT / "split_sizes.csv")
