"""
CS6120 Paraphrase Identification and Generation: project demo.

Run from the repository root (the folder that contains this file):

    python demo.py                    # full demo: runs the fine-tuned encoders from Hugging Face (~1.9 GB download,
                                      #   once). If torch/transformers or the download is unavailable, it falls back
                                      #   to the saved predictions automatically and says so.
    python demo.py --cached           # saved predictions only: no downloads, no torch, ~10 seconds
    python demo.py --step identify    # Step 1 only (or --step generate)
    python demo.py --n 5              # more examples per dataset / task

Step 1  Identification: data splits, word-overlap baseline, BERT-base, DeBERTa-v3-base, debiased DeBERTa,
        zero-shot Qwen2.5-7B. Fine-tuned encoders are loaded from Hugging Face and run live on CPU.
Step 2  Generation (Tasks A-D) with Qwen2.5-7B, judged by DeBERTa, Qwen and Phi-4.
        Qwen and Phi-4 outputs are read from the saved files (they need a large GPU);
        add --live-qwen on a GPU machine to generate new paraphrases with Qwen now.

Labels: 1 = paraphrase, 0 = not paraphrase.
"""
import os
import sys
import time
import argparse
import textwrap
import warnings
from pathlib import Path

os.environ.setdefault("USE_TF", "0")                       # transformers: do not import TensorFlow
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore")

try:
    import numpy as np
    import pandas as pd
    from scipy.stats import binomtest
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
except ImportError as e:                                    # core packages missing: say how to fix, no traceback
    sys.exit(f"demo.py needs numpy, pandas, scipy and scikit-learn ({e}).\n"
             f"Install them with:  python -m pip install numpy pandas scipy scikit-learn joblib\n"
             f"(or the full list:  python -m pip install -r requirements.txt)")

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 60)

# --------------------------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
SPLITS = ROOT / "Data" / "splits"
BASE_MODELS = ROOT / "Baseline model" / "models"
BASE_PREDS = ROOT / "Baseline model" / "Baseline model Preds"
BERT_PREDS = ROOT / "Encoder Models" / "BERT base model" / "BERT_base Preds"
DEB_PREDS = ROOT / "Encoder Models" / "DeBERTa model" / "DeBERTa_v3_base" / "DeBERTa_v3_base_preds"
DEBIAS_PREDS = ROOT / "Encoder Models" / "DeBERTa model" / "DeBERTa_debiased" / "DeBERTa_debiased_preds"
QWEN_HF = ROOT / "LLM Models" / "Qwen Hugging Face Model" / "Qwen HF Preds"
QWEN_OLL = ROOT / "LLM Models" / "Qwen Ollama Model" / "Qwen Preds"
COMPARISON = ROOT / "comparison" / "comparison_results"

DATASETS = ["mrpc", "qqp", "paws"]
NAME = {"mrpc": "MRPC", "qqp": "QQP", "paws": "PAWS"}
SOURCE = {"mrpc": "news", "qqp": "quora", "paws": "wikipedia"}
SEEDS = [42, 43, 44, 45, 46]

# fine-tuned encoders on Hugging Face that run live (all trained on QQP), with the saved seed column they match
HF_MODELS = [
    ("bert_qqp", "BERT-base", "Shadow895/bert-base-paraphrase-qqp", "seed42", "pred_s42"),
    ("deb_qqp", "DeBERTa-v3", "Shadow895/deberta-v3-base-qqp", None, "pred_s45"),
    ("debias_qqp", "DeBERTa debiased", "Shadow895/deberta-v3-base-qqp-debiased", None, "pred_s45"),
]
DEBERTA_TOKENIZER = "microsoft/deberta-v3-base"   # fallback if a repo tokenizer was saved by a newer transformers

W = 100


# --------------------------------------------------------------------------------------------- printing
def banner(text, first=False):
    print(text if first else f"\n{text}")


def section(text):
    print(f"\n[{text}]")


GAP = 3          # extra spaces between table columns


def table(df, gap=GAP):
    """Table as text with `gap` extra spaces between columns."""
    width = {c: max(len(str(c)), int(df[c].astype(str).str.len().max()) if len(df) else 0) + gap for c in df.columns}
    return "\n" + df.to_string(index=False, col_space=width)      # one empty line before every table


def show(df):
    print(table(df))


def wrap(label, text, width=W):
    return textwrap.fill(f"{label}{text}", width, subsequent_indent=" " * len(label))


CHECKS = []      # (name, max difference, passed): recomputed numbers vs the saved result files


def check_line(name, ours, saved, tol=0.0015):
    """Record whether recomputed numbers match a saved results file (reported once, at the end)."""
    try:
        diff = float(np.nanmax(np.abs(np.asarray(ours, float) - np.asarray(saved, float)))) if len(ours) else np.nan
    except ValueError:                                       # different lengths: the saved file changed
        diff = np.inf
    CHECKS.append((name, diff, bool(diff <= tol)))


def fmt_ms(values):
    return f"{np.mean(values):.3f}±{np.std(values, ddof=1):.3f}"


def first_number(text):
    return float(str(text).split("±")[0].strip())


def need(path):
    if not Path(path).exists():
        sys.exit(f"\nMissing file: {Path(path).relative_to(ROOT)}\n"
                 "Run demo.py from the project folder (it must sit at the repository root, next to 'Data/').")
    return path


# --------------------------------------------------------------------------------------------- metrics
def specificity(y, pred):
    neg = np.asarray(y) == 0
    return float((np.asarray(pred)[neg] == 0).mean())


def scores(y, pred, prob=None):
    out = {"acc": accuracy_score(y, pred), "f1": f1_score(y, pred, zero_division=0), "spec": specificity(y, pred)}
    out["auc"] = roc_auc_score(y, prob) if prob is not None and len(set(y)) > 1 else np.nan
    return out


def seed_scores(df, y):
    """Accuracy, F1 and specificity for each of the 5 seed columns."""
    per = [scores(y, df[f"pred_s{s}"].astype(int).values) for s in SEEDS]
    return {k: [p[k] for p in per] for k in ("acc", "f1", "spec")}


def mcnemar(y, pred_a, pred_b):
    a, b = np.asarray(pred_a) == y, np.asarray(pred_b) == y
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return only_a, only_b, p


# --------------------------------------------------------------------------------------------- baseline (TF-IDF + LR)
import re
from scipy.sparse import hstack, csr_matrix


def jaccard(s1, s2):
    # same as the baseline notebook: shared words / all unique words in the pair
    w1 = set(re.findall(r"\w+", str(s1).lower()))
    w2 = set(re.findall(r"\w+", str(s2).lower()))
    return len(w1 & w2) / len(w1 | w2) if (w1 | w2) else 0.0


def build_features(vec, df):
    # same as the baseline notebook: cosine, Jaccard, length difference, |A - B|, A * B
    A, B = vec.transform(df["sentence1"]), vec.transform(df["sentence2"])
    cosine = np.asarray(A.multiply(B).sum(axis=1)).ravel()
    jac = np.array([jaccard(a, b) for a, b in zip(df["sentence1"], df["sentence2"])])
    len_diff = np.abs(df["sentence1"].str.split().str.len() - df["sentence2"].str.split().str.len()).values / 10
    simple = csr_matrix(np.column_stack([cosine, jac, len_diff]))
    return hstack([simple, abs(A - B), A.multiply(B)]).tocsr()


def load_baselines():
    """The three saved TF-IDF + LR models (vectorizer, logistic regression). None if they cannot be loaded."""
    import joblib
    models = {}
    for ds in DATASETS:
        try:
            models[ds] = joblib.load(BASE_MODELS / f"baseline_{ds}.joblib")
        except Exception as e:                               # e.g. very different scikit-learn version
            print(f"  baseline_{ds}.joblib could not be loaded ({type(e).__name__}): saved predictions used")
    return models


def baseline_prob(model, s1, s2):
    vec, lr = model
    df = pd.DataFrame({"sentence1": list(map(str, s1)), "sentence2": list(map(str, s2))})
    return lr.predict_proba(build_features(vec, df))[:, 1]


# --------------------------------------------------------------------------------------------- encoders from Hugging Face
class Encoders:
    """Loads each fine-tuned encoder once and returns P(paraphrase) for sentence pairs."""

    def __init__(self, enabled):
        self.enabled, self.cache, self.device = enabled, {}, "cpu"
        self.status = "off (--cached): saved predictions only"
        if enabled:
            try:
                import torch, transformers  # noqa: F401
                transformers.logging.set_verbosity_error()
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                self.status = f"live: fine-tuned encoders from Hugging Face on {self.device}"
            except Exception as e:
                self.fallback(f"torch/transformers not available ({type(e).__name__})")

    def fallback(self, reason):
        """Switch to the saved predictions for the rest of the run, and say why."""
        self.enabled, self.cache = False, {}
        self.status = f"FALLBACK to saved predictions: {reason}"
        print(f"\n  >>> live models unavailable: {reason}\n  >>> continuing with the saved predictions "
              "(same models, outputs saved during the project)")

    def predict(self, key, pairs, bs=32):
        """pairs: list of (s1, s2). Returns probabilities, or None when running without models."""
        if not self.enabled:
            return None
        try:
            return self._predict(key, pairs, bs)
        except Exception as e:                               # no internet, download blocked, out of memory, ...
            self.fallback(f"{type(e).__name__}: {str(e).splitlines()[0][:120] if str(e) else ''}")
            return None

    def _predict(self, key, pairs, bs):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        if key not in self.cache:
            _, label, repo, sub, _ = next(m for m in HF_MODELS if m[0] == key)
            kw = {"subfolder": sub} if sub else {}
            try:
                tok = AutoTokenizer.from_pretrained(repo, **kw)
            except (AttributeError, TypeError, ValueError):
                tok = AutoTokenizer.from_pretrained(DEBERTA_TOKENIZER)
            self.cache[key] = (tok, AutoModelForSequenceClassification.from_pretrained(repo, **kw).to(self.device).eval())
        tok, model = self.cache[key]
        out = []
        with torch.no_grad():
            for i in range(0, len(pairs), bs):
                a, b = zip(*pairs[i:i + bs])
                enc = tok(list(a), list(b), truncation=True, max_length=128, padding=True,
                          return_tensors="pt").to(self.device)
                out.append(torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().numpy())
        return np.concatenate(out)


# --------------------------------------------------------------------------------------------- data
def load_csv(path):
    return pd.read_csv(need(path), keep_default_na=False)


def load_identification():
    """Test split of each dataset with every model's saved output, row-aligned with the split."""
    tables = {}
    for ds in DATASETS:
        t = load_csv(SPLITS / f"{ds}_test.csv")
        t["label"] = t.label.astype(int)
        t["jaccard"] = [jaccard(a, b) for a, b in zip(t.sentence1, t.sentence2)]
        sources = {
            "base_in": BASE_PREDS / f"baseline_{ds}_to_{ds}.csv",
            "base_qqp": BASE_PREDS / f"baseline_qqp_to_{ds}.csv",
            "bert_in": BERT_PREDS / f"bert_{ds}_to_{ds}.csv",
            "deb_in": DEB_PREDS / f"deberta_{ds}_to_{ds}.csv",
            "bert_qqp": BERT_PREDS / f"bert_qqp_to_{ds}.csv",
            "deb_qqp": DEB_PREDS / f"deberta_qqp_to_{ds}.csv",
            "debias_qqp": DEBIAS_PREDS / f"deberta_debias_qqp_to_{ds}.csv",
        }
        seeds = {}
        for key, path in sources.items():
            if not path.exists():                            # e.g. baseline QQP -> MRPC was never saved
                continue
            p = load_csv(path)
            assert len(p) == len(t) and (p.sentence1.values == t.sentence1.values).all(), f"{path.name} not aligned"
            t[f"{key}_prob"] = p.prob.astype(float).values
            if "pred_s42" in p:
                seeds[key] = p[[f"pred_s{s}" for s in SEEDS]].astype(int).reset_index(drop=True)
            else:
                t[f"{key}_pred"] = p.pred.astype(int).values
        q = load_csv(QWEN_HF / f"qwen_hf_{ds}_results.csv")
        t["qwen_prob"], t["qwen_pred"] = q.qwen_logit_prob.astype(float).values, q.pred.astype(int).values
        o = load_csv(QWEN_OLL / f"qwen_{ds}_results.csv")
        t["ollama_pred"] = o.pred.astype(int).values
        tables[ds] = {"test": t, "seeds": seeds}
    return tables


# --------------------------------------------------------------------------------------------- example selection
def pick_examples(t, ds, n):
    """Fixed, rule-based picks (same rows every run): a clear paraphrase, a clear non-paraphrase, then hard cases."""
    judge_cols = ["base_in_prob", "bert_in_prob", "deb_in_prob", "qwen_prob"]
    right = np.column_stack([((t[c] > 0.5).astype(int) == t.label) for c in judge_cols])
    length = t.sentence1.str.len() + t.sentence2.str.len()
    readable = (length > 60) & (length < 260)
    picks = []

    def take(mask, why, key=length):
        cand = t[mask & readable & ~t.index.isin([i for i, _ in picks])]
        if len(cand):
            picks.append((int(key[cand.index].idxmin()), why))

    take((t.label == 1) & right.all(1), "easy: in-domain models and Qwen all right (paraphrase)")
    take((t.label == 0) & right.all(1), "easy: in-domain models and Qwen all right (not paraphrase)")
    if ds == "paws":
        # same words, different meaning: the overlap baseline is fooled, DeBERTa is not
        take((t.label == 0) & (t.jaccard >= 0.9) & (t.base_in_prob > 0.5) & (t.deb_in_prob < 0.5),
             "word-swap trap: same words, different meaning")
    disagreement = -np.minimum(right.sum(1), len(judge_cols) - right.sum(1))   # most split decision first
    while len(picks) < n + 3:
        before = len(picks)
        take(pd.Series(right.sum(1) < len(judge_cols), index=t.index), "models disagree",
             key=pd.Series(disagreement * 1000 + length.values, index=t.index))
        if len(picks) == before:
            break
    # most informative first: the PAWS word-swap trap, then pairs where models disagree, then the easy pairs
    order = {"word-swap trap": 0, "models disagree": 1}
    picks.sort(key=lambda p: next((v for k_, v in order.items() if p[1].startswith(k_)), 2))
    return picks[:n]


def says(p):
    return "PARA" if p > 0.5 else "NOT"


# --------------------------------------------------------------------------------------------- STEP 1
def step_identification(args, enc, results):
    banner("STEP 1  PARAPHRASE IDENTIFICATION")
    tables = load_identification()

    # ---- 1.1 data ----
    section("1.1 data (Data/splits): label 1 = paraphrase, 0 = not paraphrase")
    rows, majority_label = [], {}
    for ds in DATASETS:
        tr, dv, te = (load_csv(SPLITS / f"{ds}_{s}.csv") for s in ("train", "dev", "test"))
        majority_label[ds] = int(tr.label.astype(int).mode()[0])                 # most common training label
        rows.append({"dataset": NAME[ds], "source": SOURCE[ds], "train": len(tr), "dev": len(dv), "test": len(te),
                     "% paraphrase (test)": round(100 * te.label.astype(int).mean(), 1)})
    show(pd.DataFrame(rows))

    # the TF-IDF baseline runs live on every test set; its predictions must equal the saved ones (reported in checks)
    baselines = load_baselines()
    agree = []
    for tr_ds, te_ds in [("mrpc", "mrpc"), ("qqp", "qqp"), ("paws", "paws"), ("qqp", "paws"), ("qqp", "mrpc")]:
        if tr_ds not in baselines:
            continue
        t = tables[te_ds]["test"]
        p = baseline_prob(baselines[tr_ds], t.sentence1, t.sentence2)
        key = "base_in" if tr_ds == te_ds else "base_qqp"
        if t.get(f"{key}_pred") is not None:
            agree.append(((p > 0.5).astype(int) != t[f"{key}_pred"]).mean())
        t[f"{key}_prob"] = p                                 # live outputs replace saved ones from here on
    if agree:
        check_line("TF-IDF baseline run now = saved predictions", agree, np.zeros(len(agree)), tol=0)
    if enc.enabled:
        print(f"\n  loading 3 fine-tuned encoders from Hugging Face on {enc.device} (first run downloads ~1.9 GB) ...")

    # ---- 1.2 examples ----
    section(f"1.2 examples: how each model labels the same pair ({args.n} per dataset)")
    picks = {ds: pick_examples(tables[ds]["test"], ds, args.n) for ds in DATASETS}
    pairs = [(str(tables[ds]["test"].sentence1[i]), str(tables[ds]["test"].sentence2[i]))
             for ds in DATASETS for i, _ in picks[ds]]
    live = {key: enc.predict(key, pairs) for key, *_ in HF_MODELS} if enc.enabled else {}
    live = {k_: v_ for k_, v_ in live.items() if v_ is not None}
    if not enc.enabled:
        print(f"  fine-tuned encoders: {enc.status}")
    k = 0
    for ds in DATASETS:
        t = tables[ds]["test"]
        for i, why in picks[ds]:
            r = t.loc[i]
            print(f"\n ── {NAME[ds]} test pair {i} | gold: {'paraphrase' if r.label else 'NOT paraphrase'} | "
                  f"word overlap {r.jaccard:.2f} | {why}")
            print(wrap(" s1: ", r.sentence1))
            print(wrap(" s2: ", r.sentence2))
            mrows = [("TF-IDF + LR (baseline)", NAME[ds], r.base_in_prob)]
            if ds != "qqp":                                  # for QQP pairs, the QQP models below are in-domain
                mrows += [("BERT-base", NAME[ds], r.bert_in_prob), ("DeBERTa-v3", NAME[ds], r.deb_in_prob)]
            for key, label, *_ in HF_MODELS:
                mrows.append((label, "QQP", live[key][k] if key in live else r[f"{key}_prob"]))
            mrows.append(("Qwen2.5-7B", "zero-shot", r.qwen_prob))
            out = pd.DataFrame(mrows, columns=["model", "trained on", "P(paraphrase)"])
            out.insert(3, "says", out["P(paraphrase)"].map(says))
            out.insert(4, "correct", ["✓" if (p > 0.5) == bool(r.label) else "✗" for p in out["P(paraphrase)"]])
            out["P(paraphrase)"] = out["P(paraphrase)"].map(lambda v: f"{v:.2f}")
            print(textwrap.indent(table(out), "   "))
            k += 1

    # ---- 1.3 hand-written probes ----
    section("1.3 hand-written probe pairs: one paraphrase and one of each kind of small meaning change")
    hw = load_csv(QWEN_OLL / "qwen_handwritten_results.csv").drop_duplicates("category").reset_index(drop=True)
    hw_pairs = list(zip(hw.sentence1.astype(str), hw.sentence2.astype(str)))
    cols = {}
    if "qqp" in baselines:
        cols["TF-IDF (QQP)"] = baseline_prob(baselines["qqp"], hw.sentence1, hw.sentence2)
    for key, label, *_ in HF_MODELS:
        p = enc.predict(key, hw_pairs) if enc.enabled else None
        if p is not None:
            cols[f"{label} (QQP)"] = p
    for j, (a, b_) in enumerate(hw_pairs):
        print(f" {j + 1}. [{hw.category[j]}]  {a}  ||  {b_}")
    probe = pd.DataFrame({"#": range(1, len(hw) + 1), "category": hw.category, "gold": hw.label.astype(int).map(says)})
    for name, p in cols.items():
        probe[name] = [f"{says(v)} {'✓' if (v > 0.5) == bool(g) else '✗'}" for v, g in zip(p, hw.label.astype(int))]
    probe["Qwen2.5-7B"] = [f"{says(v)} {'✓' if v == g else '✗'}" for v, g in
                           zip(hw.qwen_pred.astype(int), hw.label.astype(int))]
    show(probe)

    # ---- results (printed at the end) + checks against the saved result tables ----
    ident = {}
    main_tab = (pd.read_csv(COMPARISON / "comparison_main_table.csv")
                if (COMPARISON / "comparison_main_table.csv").exists() else None)
    ours, saved = [], []
    for ds in DATASETS:
        t, S = tables[ds]["test"], tables[ds]["seeds"]
        y = t.label.values
        ident[("Majority guess", ds)] = f"{(y == majority_label[ds]).mean():.3f}"
        b = scores(y, (t.base_in_prob > 0.5).astype(int))
        ident[("TF-IDF + LR", ds)] = f"{b['acc']:.3f}"
        vals = {"TF-IDF + LR": b["acc"]}
        for key, label in [("bert_in", "BERT-base"), ("deb_in", "DeBERTa-v3")]:
            acc = seed_scores(S[key], y)["acc"]
            ident[(label, ds)], vals[label] = fmt_ms(acc), np.mean(acc)
        ident[("Qwen2.5-7B zero-shot", ds)] = f"{scores(y, t.qwen_pred)['acc']:.3f}"
        if main_tab is not None:
            setting = f"{NAME[ds]}→{NAME[ds]}"
            for model, v in vals.items():
                ref = main_tab[(main_tab.setting.str.replace(" ", "") == setting) &
                               (main_tab.model.str.replace("DeBERTa-v3-base", "DeBERTa-v3") == model)]
                if len(ref):
                    ours.append(round(v, 3)); saved.append(first_number(ref.accuracy.iloc[0]))
    if main_tab is not None:
        check_line("in-domain accuracy (comparison_main_table.csv)", ours, saved)

    ref_tab = (pd.read_csv(COMPARISON / "comparison_qqp_trained.csv")
               if (COMPARISON / "comparison_qqp_trained.csv").exists() else None)
    ours, saved = [], []
    for ds in ["qqp", "paws", "mrpc"]:
        t, S = tables[ds]["test"], tables[ds]["seeds"]
        y = t.label.values
        if ds == "paws":
            ident[("Majority guess", "qqp→paws")] = f"{(y == majority_label['qqp']).mean():.3f}"
            ident[("TF-IDF + LR", "qqp→paws")] = f"{scores(y, (t.base_qqp_prob > 0.5).astype(int))['acc']:.3f}"
        for key, label in [("bert_qqp", "BERT-base"), ("deb_qqp", "DeBERTa-v3"), ("debias_qqp", "DeBERTa debiased")]:
            s = seed_scores(S[key], y)
            if ds == "paws":
                ident[(label, "qqp→paws")] = fmt_ms(s["acc"])
            if ds == "qqp" and key == "debias_qqp":
                ident[(label, "qqp")] = fmt_ms(s["acc"])
            if ref_tab is not None:
                name = {"DeBERTa-v3": "DeBERTa-v3-base"}.get(label, label)
                ref = ref_tab[(ref_tab.setting.str.replace(" ", "") == f"QQP→{NAME[ds]}") & (ref_tab.model == name)]
                if len(ref):
                    ours += [round(np.mean(s["acc"]), 3), round(np.mean(s["spec"]), 3)]
                    saved += [first_number(ref.accuracy.iloc[0]), first_number(ref.specificity.iloc[0])]
    if ref_tab is not None:
        check_line("transfer from QQP (comparison_qqp_trained.csv)", ours, saved)

    rows = []
    for ds_tr, key_a, key_b in [(None, "bert", "deb"), ("qqp", "deb_qqp", "debias_qqp")]:
        settings = ([(ds, f"{key_a}_in", f"{key_b}_in") for ds in DATASETS] + [("paws", "bert_qqp", "deb_qqp")]
                    if ds_tr is None else [(ds, key_a, key_b) for ds in ["qqp", "paws", "mrpc"]])
        for ds, a, b in settings:
            y = tables[ds]["test"].label.values
            pa = load_csv(_pred_file(a, ds)).prob.astype(float).values
            pb = load_csv(_pred_file(b, ds)).prob.astype(float).values
            only_a, only_b, _ = mcnemar(y, (pa > 0.5).astype(int), (pb > 0.5).astype(int))
            src = "QQP" if a.endswith("qqp") else NAME[ds]
            rows.append({"cmp": "BERT" if ds_tr is None else "deb", "setting": f"{src}→{NAME[ds]}", "a": only_a, "b": only_b})
    mc = pd.DataFrame(rows)
    ours, saved = [], []
    for fname, cols_, cmp in [("comparison_mcnemar.csv", ("only BERT right", "only DeBERTa right"), "BERT"),
                              ("comparison_mcnemar_debiased.csv", ("only standard right", "only debiased right"), "deb")]:
        if (COMPARISON / fname).exists():
            for _, r in pd.read_csv(COMPARISON / fname).iterrows():
                m = mc[(mc.setting == r.setting.replace(" ", "")) & (mc.cmp == cmp)]
                if len(m):
                    ours += [m.a.iloc[0], m.b.iloc[0]]; saved += [r[cols_[0]], r[cols_[1]]]
    if ours:
        check_line("McNemar counts (comparison_mcnemar*.csv)", ours, saved, tol=0)
    results["identification"] = ident
    return tables


def _pred_file(key, ds):
    base = {"bert_in": BERT_PREDS / f"bert_{ds}_to_{ds}.csv", "deb_in": DEB_PREDS / f"deberta_{ds}_to_{ds}.csv",
            "bert_qqp": BERT_PREDS / f"bert_qqp_to_{ds}.csv", "deb_qqp": DEB_PREDS / f"deberta_qqp_to_{ds}.csv",
            "debias_qqp": DEBIAS_PREDS / f"deberta_debias_qqp_to_{ds}.csv"}
    return base[key]


# --------------------------------------------------------------------------------------------- STEP 2
GEN = ROOT / "Paraphrase Generation" / "Task A_B" / "qwen_hf_generation"
AB_EVAL = GEN / "taskAB_eval"
PHI4 = ROOT / "Paraphrase Generation" / "LLM Judge Phi4" / "llm_judge_phi4"
TASK_C = ROOT / "Paraphrase Generation" / "Task C_D" / "taskC"
TASK_D = ROOT / "Paraphrase Generation" / "Task C_D" / "taskD"
QWEN_ID, QWEN_REVISION = "Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"
DEB_JUDGES = [("deb_in", "DeBERTa (in-domain)"), ("deb_qqp", "DeBERTa (QQP)"), ("deb_debias", "DeBERTa debiased (QQP)")]
HF_SEED = 45                      # the DeBERTa QQP and debiased models on Hugging Face are the seed-45 runs


def read_num(path):
    """Result table: text stays text ("NA" too), empty cells become NaN."""
    return pd.read_csv(need(path), keep_default_na=False, na_values=[""])


def bleu(hyp, ref):
    try:
        import sacrebleu
        return sacrebleu.sentence_bleu(str(hyp), [str(ref)]).score
    except ImportError:
        return np.nan


def rate_ms(df, cols, accept=True):
    """Share of pairs judged paraphrase (or not) per seed column -> 'mean±sd' and the mean."""
    r = [((df[c] > 0.5) if accept else (df[c] <= 0.5)).mean() for c in cols]
    return f"{np.mean(r):.3f}±{np.std(r, ddof=1):.3f}", np.mean(r)


def seed_cols(df, prefix):
    return [f"{prefix}_s{s}" for s in SEEDS if f"{prefix}_s{s}" in df]


def live_judges(enc, pairs):
    """DeBERTa (QQP) and debiased DeBERTa from Hugging Face on the shown pairs, or None in --cached mode."""
    if not enc.enabled or not pairs:
        return None
    out = {"deb_qqp": enc.predict("deb_qqp", pairs), "deb_debias": enc.predict("debias_qqp", pairs)}
    return None if any(v is None for v in out.values()) else out


def judge_block(rows, success_if_para=True):
    """rows: (judge, P(para), source). Prints one small table per example."""
    out = pd.DataFrame(rows, columns=["judge", "P(para)", "source"])
    out.insert(2, "says", out["P(para)"].map(says))
    mark = (out["P(para)"] > 0.5) if success_if_para else (out["P(para)"] <= 0.5)
    out.insert(3, "Qwen success" if success_if_para else "not fooled", np.where(mark, "✓", "✗"))
    out["P(para)"] = out["P(para)"].map(lambda v: f"{v:.2f}")
    print(textwrap.indent(table(out.drop(columns="source")), "   "))


def deb_rows(r, live, k, prefix=""):
    """Judge rows for one pair: DeBERTa QQP + debiased (live from HF, or the saved seed-45 value = same model)."""
    rows = []
    for key, name in [("deb_qqp", "DeBERTa (QQP)"), ("deb_debias", "DeBERTa debiased (QQP)")]:
        if live is not None:
            rows.append((name, live[key][k], "live (HF)"))
        else:
            rows.append((name, r[f"{prefix}{key}_s{HF_SEED}"], f"saved s{HF_SEED} (= HF model)"))
    return rows


def short(df, cols, lo=50, hi=230):
    n = sum(df[c].astype(str).str.len() for c in cols)
    return df[(n > lo) & (n < hi)].assign(_len=n).sort_values("_len")


# ---- Task A / B data ---------------------------------------------------------------------------------
def load_task_ab():
    text = read_num(AB_EVAL / "taskAB_text_scores.csv")
    deb = read_num(AB_EVAL / "taskAB_deberta_scores.csv")
    qj = read_num(AB_EVAL / "taskAB_qwen_judge.csv")
    phi = read_num(PHI4 / "phi4_taskAB.csv")
    key = ["dataset", "idx"]
    S = (text.merge(deb.drop(columns="label"), on=key, validate="1:1")
             .merge(qj.drop(columns="label"), on=key, validate="1:1")
             .merge(phi.drop(columns="label"), on=key, validate="1:1"))
    S["label"] = S.label.astype(int)
    return S


def gen_row(task, asked, df, pre, success, hand=None):
    """One row of the final generation table: share of pairs each judge counts as a success."""
    ok = (lambda p: p > 0.5) if success == "PARA" else (lambda p: p <= 0.5)
    row = {"task": task, "Qwen was asked to": asked, "pairs": f"{len(df):,}", "success": success}
    for key, name in [("deb_qqp", "DeBERTa"), ("deb_debias", "debiased")]:
        row[name] = f"{rate_ms(df, seed_cols(df, pre + key), accept=(success == 'PARA'))[1]:.3f}"
    row["Qwen"] = f"{ok(df[pre + 'qwen_prob']).mean():.3f}"
    row["Phi-4"] = f"{ok(df[pre + 'phi4_prob']).mean():.3f}"
    row["hand"] = f"{hand.mean():.3f}" if hand is not None else "-"
    return row


def step_generation(args, enc, results):
    banner("STEP 2  PARAPHRASE GENERATION (Qwen2.5-7B-Instruct)")
    S = load_task_ab()
    flags = read_num(AB_EVAL / "taskA_all_with_flags.csv")
    phi_all = read_num(PHI4 / "phi4_scores.csv")
    per_ds = max(1, args.n)
    gen = []                                           # rows of the final generation table

    # =========================== Task A
    section("2.1 Task A: Qwen paraphrases sentence1 of every test row")
    fcols = ["bad_input", "empty", "copy", "extra_text", "type_changed", "length_change"]
    for c in fcols + ["keep"]:
        flags[c] = flags[c].astype(str).str.lower().eq("true")
    kept = flags.groupby("dataset").keep.sum().reindex(DATASETS)
    ref = AB_EVAL / "taskA_filter_summary.csv"
    if ref.exists():
        check_line("Task A filter (taskA_filter_summary.csv)", kept.values,
                   read_num(ref).set_index("dataset").kept.reindex(DATASETS).values, tol=0)
    print(wrap(" ", f"Qwen wrote one paraphrase for each of the {len(flags):,} test sentences. A filter removed "
               f"{(~flags.keep).sum()} unusable outputs (copies, question/statement flips, length changes, extra text), "
               f"leaving {flags.keep.sum():,}."))

    # examples: hand-checked pairs, one each for QQP and PAWS
    hand = read_num(AB_EVAL / "taskA_handcheck.csv")
    hand = hand[hand.same_meaning.astype(str).str.strip().isin(["0", "1"])].astype({"same_meaning": int})
    hk = hand[["dataset", "idx", "same_meaning"]].merge(S, on=["dataset", "idx"])
    ex = [short(hk[(hk.dataset == ds) & (hk.same_meaning == 1)], ["source", "gen_clean"]).head(per_ds)
          for ds in ("qqp", "paws")]
    ex = pd.concat(ex, ignore_index=True)
    live = live_judges(enc, list(zip(ex.source.astype(str), ex.gen_clean.astype(str))))
    live_vs_saved = []
    for k, r in ex.iterrows():
        b = bleu(r.gen_clean, r.source)
        print(f"\n ── Task A | {NAME.get(r.dataset, r.dataset)} test pair {r.idx} | hand check: "
              f"{'meaning kept' if r.same_meaning else 'meaning NOT kept'}")
        print(wrap(" SOURCE: ", r.source))
        print(wrap(" QWEN:   ", r.gen_clean))
        print(f"   word overlap {jaccard(r.source, r.gen_clean):.2f} | BLEU vs source {r.bleu if np.isnan(b) else b:.1f}"
              f" | BERTScore {r.bertscore_f1:.3f}")
        rows = deb_rows(r, live, k)
        rows += [("DeBERTa (in-domain)", r.deb_in_prob, "saved, 5-seed avg"),
                 ("Qwen (judging itself)", r.qwen_prob, "saved"), ("Phi-4", r.phi4_prob, "saved")]
        judge_block(rows)
        if live is not None:
            live_vs_saved += [abs(live["deb_qqp"][k] - r[f"deb_qqp_s{HF_SEED}"]),
                              abs(live["deb_debias"][k] - r[f"deb_debias_s{HF_SEED}"])]

    rej = flags[~flags.keep]
    print("\n examples removed by the filter:")
    for flag in ["copy", "type_changed", "length_change", "extra_text"][:max(2, per_ds + 1)]:
        cand = short(rej[rej[flag]], ["source", "gen"], lo=20, hi=400)
        if len(cand):
            r = cand.iloc[0]
            print(f"\n ── removed: {flag} | {NAME.get(r.dataset, r.dataset)} test pair {r.idx}")
            print(wrap(" SOURCE: ", r.source))
            print(wrap(" QWEN:   ", str(r.gen)[:300]))

    ours = [rate_ms(S if g == "all" else S[S.dataset == g], seed_cols(S, pre))[1]
            for g in DATASETS + ["all"] for pre, _ in DEB_JUDGES]
    ref = AB_EVAL / "taskA_acceptance.csv"
    if ref.exists():
        r = read_num(ref)
        check_line("Task A acceptance (taskA_acceptance.csv)", np.round(ours, 3),
                   [first_number(v) for v in r[[n for _, n in DEB_JUDGES]].values.ravel()])
    tm = S.groupby("dataset")[["overlap", "bleu", "bertscore_f1"]].mean().reindex(DATASETS)
    tm.loc["all"] = S[["overlap", "bleu", "bertscore_f1"]].mean()
    ref = AB_EVAL / "taskA_text_metrics.csv"
    if ref.exists():
        r = pd.read_csv(ref, index_col=0)
        check_line("Task A text metrics (taskA_text_metrics.csv)", tm.round(3).values.ravel(),
                   r[["overlap", "bleu", "bertscore_f1"]].values.ravel())
    gen.append(gen_row("A", "paraphrase a test sentence", S, "", "PARA", hk.same_meaning))
    results["hand_n"] = [len(hk)]

    # =========================== Task B
    section("2.2 Task B: human paraphrase vs Qwen paraphrase of the same sentence (label-1 rows)")
    B = S[S.label == 1].copy()
    ex = []
    for ds in DATASETS:       # sources where the Qwen judge accepts Qwen's rewrite but rejects the human one
        part = B[(B.dataset == ds) & (B.qwen_prob > 0.5) & (B.ref_qwen_prob < 0.5)]
        ex.append(short(part, ["source", "reference", "gen_clean"], lo=60, hi=330).head(per_ds))
    ex = pd.concat(ex, ignore_index=True)
    pairs = [p for _, r in ex.iterrows() for p in [(str(r.source), str(r.reference)), (str(r.source), str(r.gen_clean))]]
    live = live_judges(enc, pairs)
    for k, r in ex.iterrows():
        gb, hb, gr = bleu(r.gen_clean, r.source), bleu(r.reference, r.source), bleu(r.gen_clean, r.reference)
        print(f"\n ── Task B | {NAME.get(r.dataset, r.dataset)} test pair {r.idx}")
        print(wrap(" SOURCE: ", r.source))
        print(wrap(" HUMAN:  ", r.reference))
        print(wrap(" QWEN:   ", r.gen_clean))
        if np.isnan(gb):                                    # sacrebleu not installed: saved values
            hb, gb, ib = r.ref_bleu, r.bleu, r.ibleu
        else:
            ib = 0.8 * gr - 0.2 * gb
        print(f"   BLEU vs source: human {hb:.1f} | Qwen {gb:.1f} | iBLEU (Qwen) {ib:.1f}")
        rows = []
        for who, pre, j in [("human", "ref_", 2 * k), ("Qwen", "", 2 * k + 1)]:
            lv = None if live is None else {key: v[j:j + 1] for key, v in live.items()}
            for name, p, src in deb_rows(r, lv, 0, prefix=pre):
                rows.append((f"{name} on {who}", p, src))
            rows += [(f"Qwen judge on {who}", r[f"{pre}qwen_prob"], "saved"),
                     (f"Phi-4 on {who}", r[f"{pre}phi4_prob"], "saved")]
        judge_block(rows)
        if live is not None:
            live_vs_saved += [abs(live["deb_qqp"][2 * k] - r[f"ref_deb_qqp_s{HF_SEED}"]),
                              abs(live["deb_qqp"][2 * k + 1] - r[f"deb_qqp_s{HF_SEED}"])]

    rows = []
    for col in [f"{p}_prob" for p, _ in DEB_JUDGES]:
        h, q = (B[f"ref_{col}"] > 0.5).values, (B[col] > 0.5).values
        rows += [int((h & ~q).sum()), int((~h & q).sum())]
    ref = AB_EVAL / "taskB_mcnemar.csv"
    if ref.exists():
        r = read_num(ref)
        check_line("Task B McNemar counts (taskB_mcnemar.csv)", rows,
                   r[["only human accepted", "only Qwen accepted"]].values[:3].ravel(), tol=0)
    cols = ["bleu", "ref_bleu", "bertscore_f1", "ref_bertscore_f1", "ibleu"]
    tb = B.groupby("dataset")[cols].mean().reindex(DATASETS)
    tb.loc["all"] = B[cols].mean()
    ref = AB_EVAL / "taskB_text_metrics.csv"
    if ref.exists():
        r = pd.read_csv(ref, index_col=0)
        check_line("Task B text metrics (taskB_text_metrics.csv)", tb.round(3).values.ravel(), r[cols].values.ravel())
    gen.append(gen_row("B", "paraphrase (a human did too)", B, "", "PARA"))
    gen.append(gen_row("B", "  the human paraphrase", B, "ref_", "PARA"))

    # =========================== Task C
    section("2.3 Task C: Qwen writes new sentences, then paraphrases them")
    C = read_num(TASK_C / "taskC_scores.csv").reset_index(drop=True)
    C["idx"] = np.arange(len(C))
    C = C.merge(phi_all[(phi_all.task == "C")][["idx", "phi4_prob"]].astype({"idx": int}), on="idx", how="left")
    n_raw = len(read_num(TASK_C / "taskC_sources_raw.csv")) if (TASK_C / "taskC_sources_raw.csv").exists() else None
    n_src = len(read_num(TASK_C / "taskC_sources.csv")) if (TASK_C / "taskC_sources.csv").exists() else None
    print(f" sources written {n_raw} -> after near-duplicate check against MRPC/QQP/PAWS {n_src} -> kept pairs {len(C)}")
    hc = read_num(TASK_C / "taskC_handcheck.csv")
    hc = hc[hc.same_meaning.astype(str).str.strip().isin(["0", "1"])].astype({"same_meaning": int})
    hc = hc[["source", "paraphrase", "same_meaning"]].merge(C, on=["source", "paraphrase"], how="inner")
    ex = pd.concat([short(hc[(hc["style"] == st) & (hc.same_meaning == 1)], ["source", "paraphrase"], hi=300).head(per_ds)
                    for st in ["encyclopedia", "news", "question"]], ignore_index=True)
    live = live_judges(enc, list(zip(ex.source.astype(str), ex.paraphrase.astype(str))))
    for k, r in ex.iterrows():
        print(f"\n ── Task C | style {r['style']} | topic {r.topic} | hand check: meaning kept")
        print(wrap(" SOURCE (written by Qwen): ", r.source))
        print(wrap(" PARAPHRASE (Qwen):        ", r.paraphrase))
        print(f"   word overlap {r.overlap:.2f} | BLEU {r.bleu:.1f} | BERTScore {r.bertscore_f1:.3f} | "
              f"closest dataset sentence similarity {r.max_sim_to_data}")
        rows = deb_rows(r, live, k)
        rows += [("Qwen (judging itself)", r.qwen_prob, "saved"), ("Phi-4", r.phi4_prob, "saved")]
        judge_block(rows)
        if live is not None:
            live_vs_saved += [abs(live["deb_qqp"][k] - r[f"deb_qqp_s{HF_SEED}"]),
                              abs(live["deb_debias"][k] - r[f"deb_debias_s{HF_SEED}"])]
    ours = [rate_ms(C if st == "all" else C[C["style"] == st], seed_cols(C, pre))[1]
            for st in ["encyclopedia", "news", "question", "all"] for pre in ["deb_mrpc", "deb_qqp", "deb_paws", "deb_debias"]]
    ref = TASK_C / "taskC_acceptance.csv"
    if ref.exists():
        r = read_num(ref)
        check_line("Task C acceptance (taskC_acceptance.csv)", np.round(ours, 3),
                   [first_number(v) for v in r[["DeBERTa (MRPC)", "DeBERTa (QQP)", "DeBERTa (PAWS)",
                                                "DeBERTa debiased (QQP)"]].values.ravel()])
    gen.append(gen_row("C", "paraphrase its own sentence", C, "", "PARA", hc.same_meaning))
    results["hand_n"].append(len(hc))

    # =========================== Task D
    section("2.4 Task D: Qwen makes one small edit that changes the meaning (near-misses, gold = NOT paraphrase)")
    D = read_num(TASK_D / "taskD_scores.csv")
    D["idx"] = D.idx.astype(int)
    if not D.dataset.isin(DATASETS).all():
        print(f"  note: taskD_scores.csv has {(~D.dataset.isin(DATASETS)).sum()} row(s) with dataset "
              f"{sorted(D.dataset[~D.dataset.isin(DATASETS)].astype(str).unique())}")
    pd_ = phi_all[phi_all.task == "D"].astype({"idx": int})
    D = (D.merge(pd_[pd_.pair_type == "near_miss"][["dataset", "idx", "phi4_prob"]], on=["dataset", "idx"], how="left")
          .merge(pd_[pd_.pair_type == "human"][["dataset", "idx", "phi4_prob"]].rename(columns={"phi4_prob": "ref_phi4_prob"}),
                 on=["dataset", "idx"], how="left"))
    n_gen = len(read_num(TASK_D / "taskD_generated.csv")) if (TASK_D / "taskD_generated.csv").exists() else None
    print(f" near-misses generated {n_gen} -> kept after two filter passes {len(D)} | "
          + " | ".join(f"{e} {n}" for e, n in D.edit_type.value_counts().items()))
    hd = read_num(TASK_D / "taskD_handcheck.csv")
    hd = hd[hd.meaning_changed.astype(str).str.strip().isin(["0", "1"])].astype({"meaning_changed": int, "idx": int})
    hd = hd[["dataset", "idx", "meaning_changed"]].merge(D, on=["dataset", "idx"])
    # examples, picked with plain Python over records (one per edit type):
    # hand-checked near-misses first, any near-miss of that type as fallback; shortest readable pair wins
    def pair_len(r):
        return len(r["source"]) + len(r["near_miss_clean"])

    ex_rows = []
    for e in ["negation", "number", "swap"]:
        for pool, note in [(hd[(hd.edit_type == e) & (hd.meaning_changed == 1)], "hand check: meaning changed"),
                           (D[D.edit_type == e], "not in the hand-check sample")]:
            recs = [r for r in pool.to_dict("records")
                    if r.get("dataset") in DATASETS and isinstance(r.get("source"), str)
                    and isinstance(r.get("near_miss_clean"), str) and 50 < pair_len(r) < 260]
            fooled = [r for r in recs if r[f"deb_qqp_s{HF_SEED}"] > 0.5 and r[f"deb_debias_s{HF_SEED}"] <= 0.5]
            chosen = sorted(fooled or recs, key=pair_len)[:per_ds]
            if chosen:
                ex_rows += [{**r, "hand_note": note} for r in chosen]
                break
    ex = pd.DataFrame(ex_rows)
    live = live_judges(enc, list(zip(ex.source.astype(str), ex.near_miss_clean.astype(str))))
    for k, r in ex.iterrows():
        print(f"\n ── Task D | edit: {r.edit_type} | {NAME.get(r.dataset, r.dataset)} test pair {r.idx} | {r.hand_note}")
        print(wrap(" SOURCE:     ", r.source))
        print(wrap(" NEAR-MISS:  ", r.near_miss_clean))
        print(wrap(" HUMAN PARA: ", r.sentence2))
        print(f"   word overlap {r.overlap:.2f} | BLEU vs source {r.bleu:.1f} (copies almost everything, meaning differs)")
        rows = deb_rows(r, live, k)
        rows += [("DeBERTa (in-domain)", r.deb_in_prob, "saved, 5-seed avg"), ("Qwen", r.qwen_prob, "saved"),
                 ("Phi-4", r.phi4_prob, "saved")]
        judge_block(rows, success_if_para=False)
        if live is not None:
            live_vs_saved += [abs(live["deb_qqp"][k] - r[f"deb_qqp_s{HF_SEED}"]),
                              abs(live["deb_debias"][k] - r[f"deb_debias_s{HF_SEED}"])]

    ours = [rate_ms(D[D.edit_type == e], seed_cols(D, pre))[1] for e in ["negation", "number", "swap"] for pre, _ in DEB_JUDGES]
    ref = TASK_D / "taskD_fool_rate_by_edit.csv"
    if ref.exists():
        r = read_num(ref)
        check_line("Task D fool rates (taskD_fool_rate_by_edit.csv)", np.round(ours, 3),
                   [first_number(v) for v in r[[n for _, n in DEB_JUDGES]].values.ravel()])
    gen.append(gen_row("D", "change the meaning (1 edit)", D, "", "NOT", hd.meaning_changed))
    results["hand_n"].append(len(hd))

    # =========================== Phi-4 summary
    ident = phi_all[phi_all.task == "ident"].astype({"idx": int})
    acc = [scores(ident[ident.dataset == ds].sort_values("idx").label.astype(int).values,
                  (ident[ident.dataset == ds].sort_values("idx").phi4_prob > 0.5).astype(int))["acc"] for ds in DATASETS]
    ref = PHI4 / "phi4_validation.csv"
    if ref.exists():
        check_line("Phi-4 on labelled test pairs (phi4_validation.csv)", np.round(acc, 3),
                   read_num(ref)["Phi-4 acc"].values[:3])
    ref = PHI4 / "final_summary_phi4_all_tasks.csv"
    if ref.exists():
        mine = [100 * (S.phi4_prob > 0.5).mean(), 100 * (B.phi4_prob > 0.5).mean(),
                100 * (C.phi4_prob > 0.5).mean(), 100 * (D.phi4_prob <= 0.5).mean()]
        saved = [float(str(v).rstrip("%")) for v in read_num(ref)["Phi-4: Qwen success"]]
        check_line("Phi-4 grades for Tasks A-D (final_summary_phi4_all_tasks.csv)", np.round(mine, 1), saved, tol=0.05)
    if live_vs_saved:
        check_line(f"live Hugging Face judges = saved seed-{HF_SEED} scores (pairs shown above)",
                   live_vs_saved, np.zeros(len(live_vs_saved)), tol=0.01)
    results["generation"] = gen

    # =========================== optional live generation
    if args.live_qwen:
        section("2.5 live Qwen generation")
        live_qwen(args, S)


# ---- optional: Qwen writes new paraphrases now (GPU) -----------------------------------------------------
QUESTION_START = re.compile(r"^(what|how|why|who|whom|whose|when|where|which|is|are|was|were|am|can|could|"
                            r"do|does|did|should|would|will|shall|may|might|has|have|had)\b", re.I)


def source_is_question(dataset, text):
    # same rule as the generation notebook (v3)
    t = str(text).strip().replace('""', '"').strip('"').strip("'").strip()
    if dataset == "qqp":
        return ("?" in t) or (bool(QUESTION_START.match(t)) and not t.endswith("."))
    return t.endswith("?")


def live_qwen(args, S):
    if not args.live_qwen:
        print("  skipped (add --live-qwen to generate with Qwen2.5-7B now; needs a GPU with 16 GB or more)")
        return
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
    except ImportError:
        print("  skipped: torch/transformers not installed"); return
    if not torch.cuda.is_available():
        print("  skipped: no GPU found"); return
    import json
    meta = json.load(open(need(GEN / "taskA_v3" / "metadata.json")))
    print(f"  loading {QWEN_ID} (~15 GB download on first run) ...")
    tok = AutoTokenizer.from_pretrained(QWEN_ID, revision=QWEN_REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(QWEN_ID, revision=QWEN_REVISION, torch_dtype=torch.bfloat16,
                                                 device_map="cuda").eval()
    rows = pd.concat([short(S[S.dataset == ds], ["source"], lo=40, hi=160).head(1) for ds in DATASETS])
    prompts = []
    for _, r in rows.iterrows():
        system = meta["base_prompt"] + meta["type_rules"]["question" if source_is_question(r.dataset, r.source) else "statement"]
        prompts.append(tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": r.source}],
                                               tokenize=False, add_generation_prompt=True))
    enc_ = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    torch.manual_seed(42)
    with torch.no_grad():
        out = model.generate(**enc_, do_sample=True, pad_token_id=tok.pad_token_id, **meta["gen_config"])
    gens = tok.batch_decode(out[:, enc_.input_ids.shape[1]:], skip_special_tokens=True)
    for (_, r), g in zip(rows.iterrows(), gens):
        print(f"\n ── {NAME.get(r.dataset, r.dataset)} test pair {r.idx}")
        print(wrap(" SOURCE:        ", r.source))
        print(wrap(" QWEN (live):   ", g.strip()))
        print(wrap(" QWEN (saved):  ", r.gen_clean))


# --------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="CS6120 paraphrase project demo")
    ap.add_argument("--step", choices=["identify", "generate", "all"], default="all")
    ap.add_argument("--n", type=int, default=1, help="examples per dataset / task (default 1)")
    ap.add_argument("--cached", action="store_true", help="skip the models: use saved predictions only (~10 s)")
    ap.add_argument("--live-qwen", action="store_true", help="also generate with Qwen2.5-7B now (GPU, ~15 GB)")
    args = ap.parse_args()

    need(SPLITS / "mrpc_test.csv")
    start = time.time()
    banner("CS6120 Paraphrase Identification and Generation | demo", first=True)
    import platform
    import sklearn
    print(f" python {platform.python_version()} | pandas {pd.__version__} | scikit-learn {sklearn.__version__}"
          f" | mode: {'saved predictions (--cached)' if args.cached else 'live models, fallback to saved predictions'}")
    enc = Encoders(enabled=not args.cached)

    results = {}
    if args.step in ("identify", "all"):
        step_identification(args, enc, results)
    if args.step in ("generate", "all"):
        step_generation(args, enc, results)

    failed = [c for c in CHECKS if not c[2]]
    print(f"\n checks: {len(CHECKS) - len(failed)} of {len(CHECKS)} recomputed results match the saved result files "
          f"{'✓' if not failed else '✗'}")
    for name, diff, _ in failed:
        print(f"   ✗ {name}: max difference {diff:.4f}")
    print(f" fine-tuned encoders: {enc.status}")
    print(f" runtime {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()