"""
CS6120 Paraphrase Identification and Generation: project demo.

Every prediction and every generated sentence below is produced now, by running the models.
The test pairs come from demo_data/ (a small sample of our test splits); our earlier predictions are only used
for the line that reports how often the fresh run makes the same decision.

Run from the repository root (the folder that contains this file), with any Python 3.9+. demo.py first checks that
this Python can load everything it needs; if not, it creates a private environment (~/.cs6120_paraphrase_demo),
installs requirements.txt there once, and reruns itself in it. Your own environment is not changed.

    python demo.py                                  # sample of the test set, Step 1 + Step 2
    python demo.py --n 8                            # more test pairs per dataset (default 4)
    python demo.py --seed 7                         # a different random sample
    python demo.py --step identify                  # Step 1 only (or --step generate)
    python demo.py --s1 "First sentence." --s2 "Second sentence."   # identify your own pair
    python demo.py --sentence "Your sentence."     # paraphrase and edit your own sentence

Models
  TF-IDF + LR       our trained models, from Hugging Face Shadow895/baseline-model
  BERT-base,        our fine-tuned models, downloaded from Hugging Face on the first run (~4 GB in total),
  DeBERTa-v3-base     then run on CPU or GPU
  Qwen2.5-7B        GPU:    Hugging Face Qwen/Qwen2.5-7B-Instruct, bf16 (the model used in the project)
                    no GPU: Ollama, qwen2.5:7b-instruct-q4_K_M (the 4-bit model used in the project), if Ollama
                            is installed (https://ollama.com; the model, ~4.7 GB, is pulled automatically);
                            otherwise Hugging Face on the CPU (slow, needs about 20 GB of RAM)
                    choose with --llm auto | hf | ollama | none
Labels: 1 = paraphrase, 0 = not paraphrase.
"""
import os
import re
import sys
import json
import time
import shutil
import argparse
import textwrap
import warnings
import subprocess
import urllib.request
from pathlib import Path

os.environ.setdefault("USE_TF", "0")                       # transformers: do not import TensorFlow
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # no download / "Loading weights" bars
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
warnings.filterwarnings("ignore")
import logging                                             # noqa: E402
for _name in ("huggingface_hub", "transformers", "torch.distributed.elastic.multiprocessing.redirects"):
    logging.getLogger(_name).setLevel(logging.ERROR)

# --------------------------------------------------------------------------------------------- first run: environment
# demo.py first checks that the Python it was started with can load everything it needs. If it cannot (packages
# missing, or versions that clash, which is common in a long-used environment), it creates its own private
# environment once, installs requirements.txt there, and reruns itself in it. The user's own environment is not changed.
PRIVATE_ENV = Path(os.environ.get("CS6120_DEMO_ENV", Path.home() / ".cs6120_paraphrase_demo"))
HEALTH_CHECK = ("import os; os.environ['USE_TF'] = '0'; "
                "import numpy, pandas, scipy, sklearn, joblib, sacrebleu, nltk, sentencepiece, google.protobuf, torch; "
                "from transformers import BertForSequenceClassification, DebertaV2ForSequenceClassification, "
                "Qwen2ForCausalLM")


def env_problem(python):
    """None if `python` can import everything the demo needs, otherwise the last line of the error."""
    try:
        r = subprocess.run([str(python), "-c", HEALTH_CHECK], capture_output=True, text=True, timeout=600)
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    if r.returncode == 0:
        return None
    lines = [x for x in (r.stderr or r.stdout).strip().splitlines() if x.strip()]
    return lines[-1][:200] if lines else f"exit code {r.returncode}"


def private_python():
    return PRIVATE_ENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def pip_install(python, args):
    return subprocess.call([str(python), "-m", "pip", "install", "--disable-pip-version-check", *args]) == 0


def build_private_env():
    """Create the private environment (if needed) and install requirements.txt into it. True on success."""
    py = private_python()
    if not py.exists():
        print(f"  creating a private Python environment in {PRIVATE_ENV} (first run only) ...", flush=True)
        if subprocess.call([sys.executable, "-m", "venv", str(PRIVATE_ENV)]) != 0 or not py.exists():
            return False
    print("  installing requirements.txt into it (first run only, a few minutes) ...", flush=True)
    pip_install(py, ["--upgrade", "pip"])
    if sys.platform == "win32" and shutil.which("nvidia-smi"):
        # on Windows the default torch from pip has no GPU support: try the CUDA builds first
        for cu in ("cu128", "cu126"):
            if pip_install(py, ["torch", "--index-url", f"https://download.pytorch.org/whl/{cu}"]):
                break
    return pip_install(py, ["-r", str(Path(__file__).resolve().parent / "requirements.txt")])


def ensure_environment():
    if os.environ.get("CS6120_DEMO_CHILD") or "--no-install" in sys.argv:
        return                                               # already in the private environment, or told not to
    problem = env_problem(sys.executable)
    if problem is None:
        return                                               # this Python is fine: run here
    # not an error: the demo just needs packages this Python lacks, so it runs in its own environment instead
    print(f"setup: this Python is missing some packages the demo needs ({problem}).\n"
          f"  This is normal, nothing to do: the demo uses its own environment instead (your Python is not changed).\n"
          f"  Python found: {sys.executable}", flush=True)
    py = private_python()
    if not (py.exists() and env_problem(py) is None):
        if not build_private_env():
            print("  could not set up the private environment; continuing with this Python "
                  "(models that cannot load will be skipped)\n", flush=True)
            return
        problem = env_problem(py)
        if problem is not None:
            print(f"  the private environment still cannot load everything ({problem}); continuing anyway", flush=True)
    print(f"  running the demo with its own environment: {py}\n", flush=True)
    env = dict(os.environ, CS6120_DEMO_CHILD="1")
    sys.exit(subprocess.call([str(py), str(Path(__file__).resolve()), *sys.argv[1:]], env=env))


ensure_environment()

try:
    import numpy as np
    import pandas as pd
except Exception as e:                                      # core packages missing: say how to fix, no traceback
    sys.exit(f"demo.py could not import numpy/pandas: {type(e).__name__}: {e}\n"
             f"Python used: {sys.executable}\n"
             f"Fix: {sys.executable} -m pip install --upgrade -r requirements.txt")

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 60)

# --------------------------------------------------------------------------------------------- paths and models
ROOT = Path(__file__).resolve().parent
DEMO_DATA = ROOT / "demo_data"       # small sample of the test splits (built by demo_data/make_demo_data.py)
BASELINE_REPO = "Shadow895/baseline-model"                # the same three models on Hugging Face ({ds}/model.joblib)

DATASETS = ["mrpc", "qqp", "paws"]
NAME = {"mrpc": "MRPC", "qqp": "QQP", "paws": "PAWS"}
SOURCE = {"mrpc": "news", "qqp": "quora", "paws": "wikipedia"}

# fine-tuned encoders on Hugging Face: key -> (label, repository, subfolder)
ENCODERS = {f"bert_{ds}": ("BERT-base", f"Shadow895/bert-base-paraphrase-{ds}", "seed42") for ds in DATASETS}
ENCODERS.update({f"deb_{ds}": ("DeBERTa-v3", f"Shadow895/deberta-v3-base-{ds}", None) for ds in DATASETS})
ENCODERS["debias_qqp"] = ("DeBERTa debiased", "Shadow895/deberta-v3-base-qqp-debiased", None)
DEBERTA_TOKENIZER = "microsoft/deberta-v3-base"            # if a repo tokenizer was saved by a different version

QWEN_HF, QWEN_REVISION = "Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"
QWEN_OLLAMA = "qwen2.5:7b-instruct-q4_K_M"
GEN_CFG = dict(temperature=0.7, top_p=0.9, top_k=40, max_new_tokens=128)   # as in the project
SRC_TEMP = 1.0       # Task C: new source sentences, as in the project
SEED = 42

# --------------------------------------------------------------------------------------------- prompts (from the project)
JUDGE_SYSTEM = (
    "You are a paraphrase detector. Given two sentences, decide whether they "
    "express the same meaning. Answer 'paraphrase' only if all key facts and "
    "relations are preserved; otherwise 'not_paraphrase'. "
    'Respond only with valid JSON: {"label": "paraphrase"} or {"label": "not_paraphrase"}.'
)
JUDGE_YES_NO = ("Do the following two sentences have the same meaning? "
                "Answer with only Yes or No.\n\nSentence 1: {s1}\nSentence 2: {s2}")
JUDGE_PREFILL = '{"label": "'
JUDGE_SCHEMA = {"type": "object", "required": ["label"],
                "properties": {"label": {"type": "string", "enum": ["paraphrase", "not_paraphrase"]}}}

# Task A/B (prompt v3)
PARA_SYSTEM = ("You are a precise paraphrasing assistant. Rewrite the given text using different wording "
               "and sentence structure while preserving the exact meaning. Keep all names, numbers, places, "
               "dates and relations unchanged. Do not add or remove information. Respond in English only. "
               "Output only the paraphrase, nothing else.")
TYPE_RULE = {"question": " The input is a question: the paraphrase must also be a question. Do not answer it.",
             "statement": " The input is a statement: the paraphrase must also be a statement, not a question."}
# Task C
C_STYLES = {
    "question": "Write one new question that someone might ask on a Q&A website like Quora, about the given topic.",
    "news": "Write one new sentence in the style of a news report about the given topic. "
            "Include a specific name, place, date or number.",
    "encyclopedia": "Write one new factual sentence in the style of an encyclopedia about the given topic. "
                    "Include a specific name, place, date or number.",
}
C_SUFFIX = " Make it original and 8 to 30 words long. Write in English and output only the sentence."
C_TOPICS = ["sport", "science", "history", "food and cooking", "technology", "health", "travel", "music",
            "business", "nature and animals"]
C_PARAPHRASE = ("Rewrite the sentence with different words and structure, but keep the exact same meaning. "
                "Keep all names, numbers, places, dates and relations unchanged, and do not add or remove "
                "information. A statement must stay a statement, and a question must stay a question; do not "
                "answer it. Write in English and output only the paraphrase.")
# Task D
D_COMMON = (" Keep every other word the same and keep the same style. "
            "A statement must stay a statement, and a question must stay a question. "
            "The result must be grammatical and natural. "
            "If this change is not possible, output only NONE. "
            "Write in English and output only the new sentence.")
D_PROMPTS = {
    "number": "Change one number, date or amount in the sentence so that its meaning changes." + D_COMMON,
    "swap": ("Swap the positions of two names, places, objects or roles that are already in the sentence, "
             "so that its meaning changes. Do not replace them with new words." + D_COMMON),
    "negation": "Add or remove one negation, such as 'not' or 'never', so that the sentence means the opposite."
                + D_COMMON,
}

# hand-written probes: one paraphrase and one of each kind of small meaning change
PROBES = [
    ("paraphrase", "The company announced record profits on Tuesday.",
     "On Tuesday, the firm reported its highest ever earnings.", 1),
    ("meaning flip", "The company announced record profits on Tuesday.",
     "The company announced record losses on Tuesday.", 0),
    ("negation", "The doctor approved the new treatment.", "The doctor did not approve the new treatment.", 0),
    ("entity swap", "Alice sent the money to Bob.", "Bob sent the money to Alice.", 0),
    ("changed detail", "The train leaves at 5 pm from Boston.", "The train leaves at 5 pm from Chicago.", 0),
    ("changed number", "The store sold 200 units last week.", "The store sold 2,000 units last week.", 0),
    ("related but different", "What is the capital of France?", "What is the weather like in Paris today?", 0),
]

W = 100


# --------------------------------------------------------------------------------------------- printing
def banner(text, first=False):
    print(text if first else f"\n{text}")


def section(text):
    print(f"\n[{text}]")


def show(df, indent=" ", gap=3):
    """Table with `gap` extra spaces between columns and one empty line above it."""
    width = {c: max(len(str(c)), int(df[c].astype(str).str.len().max()) if len(df) else 0) + gap for c in df.columns}
    print("\n" + textwrap.indent(df.to_string(index=False, col_space=width), indent))


def wrap(label, text, width=W):
    return textwrap.fill(f"{label}{text}", width, subsequent_indent=" " * len(label))


def note(text):
    print(f"  >>> {text}")


def root_cause(e):
    """'Type: message' of the deepest exception in the chain (transformers wraps the real import error)."""
    while (e.__cause__ or e.__context__) is not None:
        e = e.__cause__ or e.__context__
    msg = str(e).strip().splitlines()[-1][:160] if str(e).strip() else ""
    if "Disk quota" in msg or "No space left" in msg:              # model downloads need about 20 GB in total
        msg += " | the Hugging Face cache is full: set HF_HOME to a folder with more space and run again"
    return f"{type(e).__name__}: {msg}"


def says(p):
    return "PARA" if p > 0.5 else "NOT"


def cell(p, gold=None, prob=True):
    """'PARA 0.97 ✓': decision, probability (if the model gives one), and ✓/✗ against the gold label."""
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "-"
    out = f"{says(p)} {p:.2f}" if prob else says(p)
    if gold is not None:
        out += " ✓" if (p > 0.5) == bool(gold) else " ✗"
    return out


# --------------------------------------------------------------------------------------------- text helpers
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯＀-￯]")
QUESTION_START = re.compile(r"^(what|how|why|who|whom|whose|when|where|which|is|are|was|were|am|can|could|"
                            r"do|does|did|should|would|will|shall|may|might|has|have|had)\b", re.I)
NEG_WORDS = {"not", "no", "never", "none", "nobody", "nothing", "neither", "nor", "cannot", "without"}


def words(s):
    return re.findall(r"\w+", str(s).lower())


def jaccard(s1, s2):
    w1, w2 = set(words(s1)), set(words(s2))
    return len(w1 & w2) / len(w1 | w2) if (w1 | w2) else 0.0


def unwrap(text):
    return str(text).strip().replace('""', '"').strip('"').strip("'").strip()


def source_is_question(dataset, text):
    t = unwrap(text)
    if dataset == "qqp":
        return ("?" in t) or (bool(QUESTION_START.match(t)) and not t.endswith("."))
    return t.endswith("?")


def normalise(text, ds):
    """MRPC and PAWS are Penn Treebank style, so Qwen's text is put into the same style (as in the project)."""
    if ds in ("mrpc", "paws"):
        try:
            from nltk.tokenize import TreebankWordTokenizer
            text = " ".join(TreebankWordTokenizer().tokenize(text))
        except Exception:                                    # nltk missing: simple spacing before punctuation
            text = re.sub(r"\s*([.,;:!?)])", r" \1", re.sub(r"([(])\s*", r"\1 ", text))
        if ds == "mrpc":
            text = text.replace("``", '"').replace("''", '"')
    return " ".join(str(text).split())


def negations(s):
    return [w for w in re.findall(r"[\w']+", str(s).lower()) if w in NEG_WORDS or w.endswith("n't")]


def numbers(s):
    return re.findall(r"\d+(?:\.\d+)?", str(s).replace(",", ""))


def bleu(hyp, ref):
    try:
        import sacrebleu
        return sacrebleu.sentence_bleu(hyp, [ref]).score
    except Exception:
        return float("nan")


def taskA_problems(src, gen):
    """Task A filter from the project: reasons an output would be removed (empty list = kept)."""
    s, g = str(src).strip(), str(gen).strip()
    out = []
    if not g:
        out.append("empty")
    if g.lower() == s.lower():
        out.append("copy")
    if re.search(r"^(?:here|sure|certainly)\b|paraphrase:", g, re.I):
        out.append("extra text")
    if unwrap(s).endswith("?") != unwrap(g).endswith("?"):
        out.append("question/statement changed")
    ratio = len(g) / max(len(s), 1)
    if ratio < 0.5 or ratio > 2.0:
        out.append("length change")
    if CJK.search(g) and not CJK.search(s):
        out.append("non-English text")
    return out


def taskD_problems(src, gen, edit):
    """Task D filter from the project: reasons a near-miss would be removed (empty list = kept)."""
    s, g = str(src).strip(), str(gen).strip()
    out = []
    if g == "" or g.upper().strip(". ") == "NONE":
        return ["edit not possible (NONE)"]
    if g.lower() == s.lower():
        out.append("copy")
    if re.search(r"^(?:here|sure|certainly)\b|paraphrase:|sentence:", g, re.I):
        out.append("extra text")
    if s.endswith("?") != g.endswith("?"):
        out.append("question/statement changed")
    ratio = len(g) / max(len(s), 1)
    if ratio < 0.7 or ratio > 1.4:
        out.append("length change")
    if jaccard(s, g) < 0.7:
        out.append("low word overlap")
    if edit == "number":
        missing = numbers(s) == numbers(g)
    elif edit == "negation":
        missing = (len(negations(s)) - len(negations(g))) % 2 == 0
    else:
        missing = jaccard(s, g) < 0.85 or words(s) == words(g)
        if sorted(words(s)) != sorted(words(g)):
            out.append("word replaced, not swapped")
        elif list_reorder(s, g):
            out.append("list reordered, same meaning")
    if missing:
        out.append("requested edit not found")
    return out

def list_reorder(a, b):
    """Task D second pass: True if the only change is list items trading places."""
    import difflib
    src_words, new_words = a.split(), b.split()
    changes = [(src_words[i1:i2], new_words[j1:j2])
               for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, src_words, new_words).get_opcodes()
               if tag != "equal"]
    only_moved = all(len(old) == 0 or len(new) == 0 for old, new in changes)
    list_words = (",", "and", "or")
    in_list = any((old or new)[0] in list_words or (old or new)[-1] in list_words for old, new in changes)
    return only_moved and in_list


# --------------------------------------------------------------------------------------------- TF-IDF + LR baseline
def build_features(vec, df):
    # same as the baseline notebook: cosine, Jaccard, length difference, |A - B|, A * B
    from scipy.sparse import hstack, csr_matrix
    A, B = vec.transform(df["sentence1"]), vec.transform(df["sentence2"])
    cosine = np.asarray(A.multiply(B).sum(axis=1)).ravel()
    jac = np.array([jaccard(a, b) for a, b in zip(df["sentence1"], df["sentence2"])])
    len_diff = np.abs(df["sentence1"].str.split().str.len() - df["sentence2"].str.split().str.len()).values / 10
    simple = csr_matrix(np.column_stack([cosine, jac, len_diff]))
    return hstack([simple, abs(A - B), A.multiply(B)]).tocsr()


class Baseline:
    """Our trained TF-IDF + LR models, downloaded from Hugging Face (one model.joblib per dataset).
    The features are computed by build_features above (the same code as the baseline notebook)."""

    def __init__(self):
        self.models = {}
        try:
            import joblib
            from huggingface_hub import hf_hub_download
            for ds in DATASETS:
                self.models[ds] = joblib.load(hf_hub_download(BASELINE_REPO, f"{ds}/model.joblib"))
            self.status = f"TF-IDF + LR: our trained models, from Hugging Face {BASELINE_REPO}"
        except Exception as e:
            self.status = f"TF-IDF + LR: NOT available ({root_cause(e)})"
            self.models = {}

    def predict(self, ds, pairs):
        if ds not in self.models:
            return [None] * len(pairs)
        vec, lr = self.models[ds]
        df = pd.DataFrame({"sentence1": [str(a) for a, _ in pairs], "sentence2": [str(b) for _, b in pairs]})
        return list(lr.predict_proba(build_features(vec, df))[:, 1])


# --------------------------------------------------------------------------------------------- broken torchvision
def guard_torchvision():
    """Text models never need torchvision, but recent transformers imports it whenever it is installed. If the installed
    torchvision does not match torch (a common leftover after upgrading torch), every model fails to load. Test it in a
    separate process and, if it is broken, tell transformers it is not installed."""
    import importlib.util
    try:
        if importlib.util.find_spec("torchvision") is None:
            return
    except (ImportError, ValueError):
        return
    try:
        ok = subprocess.run([sys.executable, "-c", "import torch, torchvision"], capture_output=True,
                            timeout=120).returncode == 0
    except Exception:
        ok = True
    if ok:
        return
    try:
        import transformers.utils
        import transformers.utils.import_utils as iu
        no = lambda *a, **k: False  # noqa: E731
        for mod in (iu, transformers.utils):
            for name in ("is_torchvision_available", "is_torchvision_v2_available"):
                if hasattr(mod, name):
                    setattr(mod, name, no)
        if hasattr(iu, "_torchvision_available"):
            iu._torchvision_available = False
        print("  note: the installed torchvision does not match torch; it is not needed here, so it is ignored")
    except Exception:
        pass


# --------------------------------------------------------------------------------------------- encoders (Hugging Face)
class Encoders:
    """Downloads each fine-tuned encoder once (Hugging Face cache) and returns P(paraphrase) for sentence pairs."""

    def __init__(self):
        self.cache, self.failed, self.ok = {}, {}, False
        try:
            import torch, transformers  # noqa: F401
            transformers.logging.set_verbosity_error()
            try:
                transformers.utils.logging.disable_progress_bar()
            except Exception:
                pass
            try:
                from huggingface_hub.utils import disable_progress_bars
                disable_progress_bars()
            except Exception:
                pass
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.ok = True
            self.status = f"BERT / DeBERTa: our fine-tuned models from Hugging Face, running on {self.device}"
        except Exception as e:
            self.status = (f"BERT / DeBERTa: NOT available, torch/transformers missing ({type(e).__name__}); "
                           "install with: python -m pip install -r requirements.txt")

    def predict(self, key, pairs, bs=32):
        """List of P(paraphrase), or Nones if this model cannot run (the reason is printed once)."""
        if not self.ok or key in self.failed:
            return [None] * len(pairs)
        try:
            return self._predict(key, pairs, bs)
        except Exception as e:
            self.failed[key] = root_cause(e)
            note(f"{ENCODERS[key][1]} could not run ({self.failed[key]})")
            return [None] * len(pairs)

    def _load(self, key):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        label, repo, sub = ENCODERS[key]
        kw = {"subfolder": sub} if sub else {}
        print(f"  loading {repo}{'/' + sub if sub else ''} (downloaded on the first run, then from the cache)",
              flush=True)
        try:
            tok = AutoTokenizer.from_pretrained(repo, **kw)
        except (AttributeError, TypeError, ValueError):     # tokenizer files written by a different version
            tok = AutoTokenizer.from_pretrained(DEBERTA_TOKENIZER)
        model = AutoModelForSequenceClassification.from_pretrained(repo, **kw).to(self.device).eval()
        self.cache[key] = (tok, model)

    def _predict(self, key, pairs, bs):
        import torch
        if key not in self.cache:
            self._load(key)
        tok, model = self.cache[key]
        out = []
        with torch.no_grad():
            for i in range(0, len(pairs), bs):
                a, b = zip(*pairs[i:i + bs])
                enc = tok([str(x) for x in a], [str(x) for x in b], truncation=True, max_length=128,
                          padding=True, return_tensors="pt").to(self.device)
                out += torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().tolist()
        return out

    def release(self, keep=()):
        """Free memory: drop loaded models except those in `keep`."""
        for k in [k for k in self.cache if k not in keep]:
            del self.cache[k]


# --------------------------------------------------------------------------------------------- Qwen2.5-7B-Instruct
def total_ram_gb():
    """Physical memory in GB (0 if unknown)."""
    try:
        if sys.platform == "win32":
            import ctypes

            class MEM(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MEM()
            m.dwLength = ctypes.sizeof(MEM)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullTotalPhys / 1e9
        if sys.platform == "darwin":
            return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 1e9
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except Exception:
        return 0.0


CPU_RAM_NEEDED = 20        # GB: Qwen2.5-7B in bf16 takes about 15 GB of memory


class LLM:
    """Qwen2.5-7B-Instruct through Hugging Face (GPU) or Ollama (CPU). judge() and chat() run the model now."""

    def __init__(self, choice):
        self.backend, self.ready, self.status, self.choice = None, False, "", choice
        self.url = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        if not self.url.startswith("http"):
            self.url = "http://" + self.url
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # local server: no proxy
        if choice == "none":
            self.status = "Qwen2.5-7B: off (--llm none)"
            return
        cuda, gpu_gb = False, 0.0
        try:
            import torch
            cuda = torch.cuda.is_available()
            gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if cuda else 0.0
        except Exception:
            pass
        if choice == "auto" and cuda and gpu_gb < 17:        # Qwen2.5-7B in bf16 needs about 16 GB
            cuda = False
        if choice == "hf" or (choice == "auto" and cuda):
            self.device = "cuda" if self._cuda() else "cpu"
            self.backend = "hf"
            self.status = (f"Qwen2.5-7B: Hugging Face {QWEN_HF}, bf16 on {self.device}"
                           + ("" if self.device == "cuda" else " (slow: expect 10-30 minutes, needs ~16 GB RAM)"))
        elif choice in ("ollama", "auto"):
            reason = self._ollama_setup()
            ram = total_ram_gb()
            if reason is not None and choice == "auto" and self._interactive():
                can_cpu = self._torch_ok() and ram >= CPU_RAM_NEEDED
                print(f"\n  No GPU found, and Ollama is not ready ({reason.replace('no GPU, and ', '')}).\n"
                      "  Qwen2.5-7B runs much faster through Ollama (a few minutes instead of 10-30).\n"
                      "  To use it: install Ollama from https://ollama.com, open it, then press Enter here.\n"
                      + ("  Or just press Enter to continue without it (Qwen on the CPU, slow)."
                         if can_cpu else
                         f"  Or just press Enter to continue without it (this computer has {ram:.0f} GB RAM, too\n"
                         "  little for Qwen on the CPU, so Qwen and Step 2 are skipped; the other models still run)."),
                      flush=True)
                try:
                    input("  > ")
                except (EOFError, KeyboardInterrupt):
                    print()
                reason = self._ollama_setup()                 # check again: Ollama may have been installed now
            if reason is None:
                self.backend = "ollama"
                self.status = f"Qwen2.5-7B: Ollama {QWEN_OLLAMA} (4-bit), on this computer"
            elif choice == "auto" and self._torch_ok() and ram >= CPU_RAM_NEEDED:
                self.backend, self.device = "hf", "cpu"       # no GPU, no Ollama: Hugging Face on the CPU
                self.status = (f"Qwen2.5-7B: Hugging Face {QWEN_HF}, bf16 on cpu ({reason}; {ram:.0f} GB RAM)."
                               "\n      This is slow: expect 10-30 minutes. Install Ollama (https://ollama.com) "
                               "for a run of a few minutes.")
            else:
                why = reason if ram >= CPU_RAM_NEEDED or not ram else \
                    f"{reason}, and {ram:.0f} GB RAM is too little to run it from Hugging Face on the CPU"
                self.status = ("Qwen2.5-7B: NOT available: " + why + "\n      To run Qwen without a GPU: "
                               "install Ollama from https://ollama.com, start it, and run demo.py again "
                               f"(the model {QWEN_OLLAMA}, ~4.7 GB, is pulled automatically).")

    @staticmethod
    def _interactive():
        """True when someone can answer a prompt (a terminal, VS Code's Run button included)."""
        try:
            return sys.stdin is not None and sys.stdin.isatty() and sys.stdout.isatty()
        except Exception:
            return False

    @staticmethod
    def _torch_ok():
        try:
            import torch, transformers  # noqa: F401
            return True
        except Exception:
            return False

    @staticmethod
    def _cuda():
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False

    # ---------------- Ollama
    def _get(self, path, timeout=3):
        with self.opener.open(self.url + path, timeout=timeout) as r:
            return json.loads(r.read())

    def _post(self, path, body, timeout=900):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        return self.opener.open(req, timeout=timeout)

    def _ollama_setup(self):
        """None if Ollama is ready with the model, else the reason. Starts the server and pulls the model if needed."""
        try:
            self._get("/api/tags")
        except Exception:
            exe = shutil.which("ollama")
            if not exe:
                return "no GPU, and Ollama is not installed"
            print("  starting the Ollama server ...", flush=True)
            subprocess.Popen([exe, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for _ in range(30):
                time.sleep(1)
                try:
                    self._get("/api/tags")
                    break
                except Exception:
                    pass
            else:
                return f"Ollama is installed but its server did not start at {self.url}"
        names = [m.get("name", "") for m in self._get("/api/tags").get("models", [])]
        if QWEN_OLLAMA not in names:
            print(f"  pulling {QWEN_OLLAMA} with Ollama (~4.7 GB, first run only) ...", flush=True)
            try:
                last = -10
                with self._post("/api/pull", {"model": QWEN_OLLAMA, "stream": True}, timeout=7200) as r:
                    for line in r:
                        msg = json.loads(line)
                        if msg.get("error"):
                            return f"Ollama could not pull {QWEN_OLLAMA}: {msg['error']}"
                        if msg.get("total") and msg.get("completed"):
                            pct = int(100 * msg["completed"] / msg["total"])
                            if pct >= last + 10:
                                print(f"    {pct}%", flush=True)
                                last = pct
            except Exception as e:
                return f"Ollama could not pull {QWEN_OLLAMA} ({type(e).__name__})"
        return None

    def _ollama_chat(self, messages, options, fmt=None):
        body = {"model": QWEN_OLLAMA, "messages": messages, "stream": False, "options": options}
        if fmt:
            body["format"] = fmt
        with self._post("/api/chat", body) as r:
            return json.loads(r.read())["message"]["content"]

    # ---------------- Hugging Face
    def _hf_load(self):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        print(f"  loading {QWEN_HF} (~15 GB download on the first run) ...", flush=True)
        self.tok = AutoTokenizer.from_pretrained(QWEN_HF, revision=QWEN_REVISION, padding_side="left")
        try:
            import accelerate  # noqa: F401              loads the weights without a second copy in memory
            kw = {"low_cpu_mem_usage": True}
        except Exception:
            kw = {}
        self.model = AutoModelForCausalLM.from_pretrained(
            QWEN_HF, revision=QWEN_REVISION, torch_dtype=torch.bfloat16, **kw).to(self.device).eval()
        msgs = lambda a, b: self.tok.apply_chat_template(  # noqa: E731
            [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": f"Sentence 1: {a}\nSentence 2: {b}"}],
            tokenize=False, add_generation_prompt=True) + JUDGE_PREFILL
        self._judge_prompt = msgs
        base = self.tok(msgs("a", "b"), add_special_tokens=False).input_ids
        first = lambda cand: self.tok(msgs("a", "b") + cand, add_special_tokens=False).input_ids[len(base)]  # noqa: E731
        self.id_para, self.id_not = first("paraphrase"), first("not_paraphrase")
        self.id_yes = self.tok.encode("Yes", add_special_tokens=False)[0]
        self.id_no = self.tok.encode("No", add_special_tokens=False)[0]
        special = set(self.tok.all_special_ids)              # tokens with Chinese/Japanese/Korean text are blocked
        self.suppress = [i for i in range(len(self.tok)) if i not in special and CJK.search(self.tok.decode([i]))]

    def _ensure(self):
        if self.backend == "hf" and not self.ready:
            self._hf_load()
        self.ready = True

    # ---------------- public
    def judge(self, pairs, yes_no=False):
        """P(paraphrase) per pair (Hugging Face: from the next-token logits; Ollama: 1.0 or 0.0 from the label)."""
        if not self.backend:
            return [None] * len(pairs)
        try:
            self._ensure()
            if yes_no:
                return self._judge_yes_no(pairs)
            if self.backend == "hf":
                import torch
                out = []
                with torch.no_grad():
                    for i in range(0, len(pairs), 16):
                        texts = [self._judge_prompt(a, b) for a, b in pairs[i:i + 16]]
                        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
                        logits = self.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask).logits[:, -1, :].float()
                        two = torch.stack([logits[:, self.id_not], logits[:, self.id_para]], dim=1)
                        out += torch.softmax(two, 1)[:, 1].cpu().tolist()
                return out
            out = []
            for a, b in pairs:
                text = self._ollama_chat(
                    [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": f"Sentence 1: {a}\nSentence 2: {b}"}],
                    {"temperature": 0.0, "seed": SEED, "num_ctx": 2048, "num_predict": 20}, fmt=JUDGE_SCHEMA)
                out.append(1.0 if json.loads(text)["label"] == "paraphrase" else 0.0)
            return out
        except Exception as e:
            self._fail(e)
            return self.judge(pairs, yes_no) if self.backend == "ollama" else [None] * len(pairs)

    def _judge_yes_no(self, pairs):
        """As qwen_probs() in the Task C/D notebook: P(Yes) from the Yes and No scores of the first token."""
        if self.backend == "hf":
            import torch
            out = []
            with torch.no_grad():
                for i in range(0, len(pairs), 16):
                    texts = [self.tok.apply_chat_template(
                        [{"role": "user", "content": JUDGE_YES_NO.format(s1=a, s2=b)}],
                        tokenize=False, add_generation_prompt=True) for a, b in pairs[i:i + 16]]
                    enc = self.tok(texts, return_tensors="pt", padding=True).to(self.device)
                    last = self.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask).logits[:, -1, :]
                    out += torch.softmax(last[:, [self.id_yes, self.id_no]].float(), -1)[:, 0].cpu().tolist()
            return out
        out = []
        for a, b in pairs:
            text = self._ollama_chat([{"role": "user", "content": JUDGE_YES_NO.format(s1=a, s2=b)}],
                                        {"temperature": 0.0, "seed": SEED, "num_ctx": 2048, "num_predict": 3})
            out.append(1.0 if text.strip().lower().startswith("yes") else 0.0)
        return out
    
    def chat(self, system, user, attempt=0,  temperature=None):
        """Generated text (sampling settings as in the project), or None if Qwen cannot run."""
        if not self.backend:
            return None
        try:
            self._ensure()
            if self.backend == "hf":
                import torch
                prompt = self.tok.apply_chat_template([{"role": "system", "content": system},
                                                       {"role": "user", "content": user}],
                                                      tokenize=False, add_generation_prompt=True)
                enc = self.tok([prompt], return_tensors="pt").to(self.device)
                torch.manual_seed(SEED + attempt)
                cfg = dict(GEN_CFG, **({"temperature": temperature} if temperature is not None else {}))
                with torch.no_grad():
                    out = self.model.generate(input_ids=enc.input_ids, attention_mask=enc.attention_mask, do_sample=True, pad_token_id=self.tok.pad_token_id or
                                              self.tok.eos_token_id, suppress_tokens=self.suppress or None, **cfg)
                return self.tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True).strip()
            opts = {"temperature": GEN_CFG["temperature"] if temperature is None else temperature, "top_p": GEN_CFG["top_p"], "top_k": GEN_CFG["top_k"],
                    "num_predict": GEN_CFG["max_new_tokens"], "seed": SEED + attempt}
            return self._ollama_chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                     opts).strip()
        except Exception as e:
            self._fail(e)
            return self.chat(system, user, attempt, temperature) if self.backend == "ollama" else None

    @property
    def prob(self):
        return self.backend == "hf"                          # Ollama gives a label only

    def _fail(self, e):
        self.status = f"Qwen2.5-7B: stopped after an error ({root_cause(e)})"
        note(self.status)
        self.backend = None
        if self.choice == "auto" and not getattr(self, "_tried_ollama", False):
            self._tried_ollama = True                         # GPU path failed: try Ollama once
            self.model = None
            reason = self._ollama_setup()
            if reason is None:
                self.backend, self.ready = "ollama", True
                self.status = f"Qwen2.5-7B: Ollama {QWEN_OLLAMA} (4-bit), after the GPU path failed"
                note("continuing with " + self.status.split(": ", 1)[1])


# --------------------------------------------------------------------------------------------- data
def demo_file(name):
    path = DEMO_DATA / name
    if not path.exists():
        sys.exit(f"\nMissing file: {path.relative_to(ROOT)}\n"
                 "Run demo.py from the repository root (it must sit next to the 'demo_data' folder).")
    return pd.read_csv(path, keep_default_na=False)


def load_test(ds):
    """The demo's sample of one test split, indexed by the row number in the full test split."""
    t = demo_file("test_sample.csv")
    t = t[t.dataset == ds].set_index("test_row")
    t["label"] = t.label.astype(int)
    return t


def sample_rows(t, n, seed, label=None):
    """n random rows (half paraphrases, half not, unless label is given)."""
    rng = np.random.default_rng(seed)
    if label is not None:
        ok = t[t.label == label]
        return ok.loc[rng.choice(ok.index, size=min(n, len(ok)), replace=False)]
    pos, neg = t[t.label == 1], t[t.label == 0]
    k = (n + 1) // 2
    idx = list(rng.choice(pos.index, size=min(k, len(pos)), replace=False)) + \
        list(rng.choice(neg.index, size=min(n - k, len(neg)), replace=False))
    return t.loc[sorted(idx)]


def saved_decisions(key, rows):
    """The decision our full test-set run made on these rows (stored in the demo sample), or None."""
    col = f"full_run_{key}"
    return rows[col].astype(int).values if col in rows else None


# --------------------------------------------------------------------------------------------- STEP 1
def run_models(ds, pairs, base, enc, llm, models):
    """Run every model in `models` on the pairs now. Returns {column name: list of P(paraphrase)}."""
    out = {}
    for name, how in models:
        if how == "tfidf":
            out[name] = base.predict(ds, pairs)
        elif how == "qwen":
            out[name] = llm.judge(pairs)
        else:
            out[name] = enc.predict(how, pairs)
    return out


def step_identification(args, base, enc, llm):
    banner("STEP 1  PARAPHRASE IDENTIFICATION")

    section("1.1 data: label 1 = paraphrase, 0 = not paraphrase")
    sizes = demo_file("split_sizes.csv").set_index("dataset")
    tests = {ds: load_test(ds) for ds in DATASETS}
    show(pd.DataFrame([{"dataset": NAME[ds], "source": SOURCE[ds], "train": sizes.train[ds], "dev": sizes.dev[ds],
                        "test": sizes.test[ds], "% paraphrase (test)": sizes.pct_paraphrase_test[ds],
                        "in demo_data": len(tests[ds])} for ds in DATASETS]))
    print(" demo_data/test_sample.csv holds a fixed random sample of each test split (half paraphrases);"
          "\n the demo picks its pairs from it")

    section(f"1.2 random test pairs ({args.n} per dataset, seed {args.seed}): every model runs on them now")
    print(" each model was trained on the dataset the pair comes from; Qwen is zero-shot")
    all_gold, all_pred = [], {}
    for k, ds in enumerate(DATASETS):
        rows = sample_rows(tests[ds], args.n, args.seed + k)
        pairs = list(zip(rows.sentence1, rows.sentence2))
        print(f"\n ── {NAME[ds]}: test rows {', '.join(map(str, rows.index))}")
        for j, (a, b) in enumerate(pairs, 1):
            print(wrap(f" {j}. s1: ", a))
            print(wrap("    s2: ", b))
        models = [("TF-IDF + LR", "tfidf"), ("BERT-base", f"bert_{ds}"), ("DeBERTa-v3", f"deb_{ds}"),
                  ("Qwen2.5-7B", "qwen")]
        preds = run_models(ds, pairs, base, enc, llm, models)
        gold = rows.label.values
        tab = pd.DataFrame({"#": range(1, len(rows) + 1), "gold": ["PARA" if g else "NOT" for g in gold]})
        for name, p in preds.items():
            if any(v is not None for v in p):                # models that cannot run get no column
                tab[name] = [cell(v, g, prob=(name != "Qwen2.5-7B" or llm.prob)) for v, g in zip(p, gold)]
        show(tab, indent="   ")
        # accuracy on these pairs, and agreement with our full test-set run
        acc, same = [], []
        saved_key = {"TF-IDF + LR": "tfidf", "BERT-base": "bert", "DeBERTa-v3": "deberta",
                     "Qwen2.5-7B": "qwen_hf" if llm.backend == "hf" else "qwen_ollama"}
        for name, p in preds.items():
            if any(v is None for v in p):
                continue
            dec = (np.array(p) > 0.5).astype(int)
            acc.append(f"{name} {int((dec == gold).sum())}/{len(gold)}")
            all_pred.setdefault(name, []).extend(dec.tolist())
            s = saved_decisions(saved_key[name], rows)
            if s is not None:
                same.append(f"{name} {int((dec == s).sum())}/{len(gold)}")
        all_gold += gold.tolist()
        print(f"\n   correct on these pairs:        {' | '.join(acc) if acc else '-'}")
        if same:
            print(f"   same decision as our full run: {' | '.join(same)}")
        enc.release(keep=("deb_qqp", "bert_qqp"))           # in-domain models of this dataset are done

    if all_pred and len(DATASETS) > 1:
        gold = np.array(all_gold)
        line = " | ".join(f"{name} {np.mean(np.array(p) == gold[:len(p)]):.2f}" for name, p in all_pred.items()
                          if len(p) == len(gold))
        print(f"\n accuracy over all {len(gold)} sampled pairs: {line}")

    section("1.3 hand-written probe pairs: one paraphrase and one of each kind of small meaning change")
    print(" models trained on QQP (the debiased DeBERTa was trained to rely less on word overlap)")
    for j, (cat, a, b, _) in enumerate(PROBES, 1):
        print(f" {j}. [{cat}]  {a}  ||  {b}")
    pairs = [(a, b) for _, a, b, _ in PROBES]
    gold = [g for *_, g in PROBES]
    models = [("TF-IDF", "tfidf"), ("BERT", "bert_qqp"), ("DeBERTa", "deb_qqp"), ("debiased", "debias_qqp"),
              ("Qwen2.5-7B", "qwen")]
    preds = run_models("qqp", pairs, base, enc, llm, models)
    tab = pd.DataFrame({"#": range(1, len(PROBES) + 1), "category": [c for c, *_ in PROBES],
                        "gold": ["PARA" if g else "NOT" for g in gold]})
    for name, p in preds.items():
        if any(v is not None for v in p):
            tab[name] = [cell(v, g, prob=False) for v, g in zip(p, gold)]
    show(tab, indent="   ")
    enc.release(keep=("deb_qqp", "debias_qqp"))


# --------------------------------------------------------------------------------------------- STEP 2
def judge_table(pairs, labels, enc, llm, success_if_para=True, yes_no=False):
    """Judges (DeBERTa, debiased DeBERTa, Qwen) run now on each (s1, s2) pair; one row per judge and pair."""
    deb = enc.predict("deb_qqp", pairs)
    dbs = enc.predict("debias_qqp", pairs)
    qw = llm.judge(pairs, yes_no=yes_no)
    rows = []
    for k, lab in enumerate(labels):
        for judge, p, prob in [("DeBERTa (QQP)", deb[k], True), ("DeBERTa debiased (QQP)", dbs[k], True),
                               ("Qwen (as judge)", qw[k], llm.prob)]:
            if p is None:
                continue
            ok = (p > 0.5) if success_if_para else (p <= 0.5)
            rows.append({"judge": f"{judge}{lab}", "P(para)": f"{p:.2f}" if prob else "-", "says": says(p),
                         "Qwen success" if success_if_para else "not fooled": "✓" if ok else "✗"})
    if rows:
        show(pd.DataFrame(rows), indent="   ")
    else:
        print("   (no judge could run)")


def paraphrase(llm, sentence, ds, system=None):
    """Task A generation: prompt v3 with the question/statement rule, up to 3 tries (as in the project)."""
    system = system or PARA_SYSTEM + TYPE_RULE["question" if source_is_question(ds, sentence) else "statement"]
    gen, tries = None, 0
    for attempt in range(3):
        tries += 1
        gen = llm.chat(system, sentence, attempt)
        if gen is None:
            return None, tries
        bad_type = source_is_question(ds, sentence) != unwrap(gen).endswith("?")
        if not CJK.search(gen) and not bad_type:
            break
    return gen, tries


def near_miss(llm, src, edit, ds):
    """Task D generation: one meaning-changing edit; up to 3 tries until the project filter keeps it."""
    g, problems = None, []
    for attempt in range(3):
        out = llm.chat(D_PROMPTS[edit], src, attempt)
        if out is None:
            return None, [], attempt + 1
        g = normalise(out, ds) if ds else out.strip()
        problems = taskD_problems(src, g, edit)
        if not problems:
            return g, problems, attempt + 1
    return g, problems, 3


def step_generation(args, enc, llm):
    banner("STEP 2  PARAPHRASE GENERATION (Qwen2.5-7B-Instruct writes; judges run now)")
    if not llm.backend:
        print(f"\n  Step 2 needs Qwen to generate text. {llm.status}")
        return
    tests = {ds: load_test(ds) for ds in DATASETS}

    # ---- 2.1 Task A / 2.2 Task B: paraphrase label-1 test sentences, so the human paraphrase can be compared too
    section("2.1 Task A: Qwen paraphrases a test sentence (one per dataset)")
    done = []
    for k, ds in enumerate(DATASETS):
        r = sample_rows(tests[ds], 1, args.seed + 10 + k, label=1).iloc[0]
        src = str(r.sentence1)
        gen, tries = paraphrase(llm, src, ds)
        if gen is None:
            return
        g = normalise(gen, ds)
        problems = taskA_problems(src, g)
        print(f"\n ── Task A | {NAME[ds]} test row {r.name}")
        print(wrap(" SOURCE: ", src))
        print(wrap(" QWEN:   ", g))
        print(f"   word overlap {jaccard(src, g):.2f} | BLEU vs source {bleu(g, src):.1f} | tries {tries} | "
              f"project filter: {'kept' if not problems else 'removed (' + ', '.join(problems) + ')'}")
        judge_table([(src, g)], [""], enc, llm)
        done.append((ds, r, g))

    section("2.2 Task B: the human paraphrase (sentence2) of the same rows vs Qwen's paraphrase")
    for ds, r, g in done:
        src, human = str(r.sentence1), str(r.sentence2)
        print(f"\n ── Task B | {NAME[ds]} test row {r.name}")
        print(wrap(" SOURCE: ", src))
        print(wrap(" HUMAN:  ", human))
        print(wrap(" QWEN:   ", g))
        b_h, b_q, b_qh = bleu(human, src), bleu(g, src), bleu(g, human)
        print(f"   BLEU vs source: human {b_h:.1f} | Qwen {b_q:.1f} | iBLEU (Qwen) {0.8 * b_qh - 0.2 * b_q:.1f}")
        judge_table([(src, human), (src, g)], [" on human", " on Qwen"], enc, llm)

    # ---- 2.3 Task C: new sentence, then its paraphrase
    section("2.3 Task C: Qwen writes a new sentence, then paraphrases it")
    rng = np.random.default_rng(args.seed)
    style = list(C_STYLES)[int(rng.integers(len(C_STYLES)))]
    topic = C_TOPICS[int(rng.integers(len(C_TOPICS)))]
    src = llm.chat(C_STYLES[style] + C_SUFFIX, f"Topic: {topic}", temperature=SRC_TEMP)
    if src is None:
        return
    src = unwrap(src)
    gen = llm.chat(C_PARAPHRASE, src)
    if gen is None:
        return
    print(f"\n ── Task C | style {style} | topic {topic}")
    print(wrap(" SOURCE (written by Qwen): ", src))
    print(wrap(" PARAPHRASE (Qwen):        ", gen))
    print(f"   word overlap {jaccard(src, gen):.2f} | BLEU {bleu(gen, src):.1f}")
    judge_table([(src, gen)], [""], enc, llm, yes_no=True)

    # ---- 2.4 Task D: one small edit that changes the meaning
    section("2.4 Task D: Qwen makes one small edit that changes the meaning (gold = NOT paraphrase)")
    print(" the judges should say NOT; a judge that says PARA was fooled")
    print(" (the correct answer NOT assumes the edit changed the meaning; our hand check confirmed this for"
          "\n 88.3% of near-misses, but only 5 of 11 swaps)")
    for k, edit in enumerate(["number", "negation", "swap"]):
        ds = DATASETS[k]
        t = tests[ds]
        cand = t[t.sentence1.str.len().between(30, 200)]
        if edit == "number":
            cand = cand[cand.sentence1.str.contains(r"\d")]
            # try up to 3 source sentences: like the project, an edit the filter removes is dropped, and the next source is used
        first = np.random.default_rng(args.seed + 20 + k).choice(cand.index)
        order = [first] + [i for i in np.random.default_rng(args.seed + 30 + k).permutation(cand.index) if i != first]
        for n_src, row in enumerate(order[:3], 1):
            r = cand.loc[row]
            src = str(r.sentence1)
            g, problems, tries = near_miss(llm, src, edit, ds)
            if g is None:
                return
            if not problems:
                break
            if n_src < 3:
                print(f"\n   ({edit} on {NAME[ds]} test row {r.name} was removed by the filter: "
                      f"{', '.join(problems)}; trying another source sentence)")
                
        print(f"\n ── Task D | edit: {edit} | {NAME[ds]} test row {r.name}")
        print(wrap(" SOURCE:    ", src))
        print(wrap(" NEAR-MISS: ", g))
        print(f"   word overlap {jaccard(src, g):.2f} | BLEU vs source {bleu(g, src):.1f} | tries {tries} | "
              f"project filter: {'kept' if not problems else 'removed (' + ', '.join(problems) + ')'}")
        if problems:
            print("   (removed by the filter, so not judged)")
            continue
        judge_table([(src, g)], [""], enc, llm, success_if_para=False, yes_no=True)
    # one more swap on a hand-written sentence, where swapping the two names clearly changes the meaning
    src = "Alice sent the money to Bob after the meeting."
    g, problems, tries = near_miss(llm, src, "swap", None)
    if g is None:
        return
    print("\n ── Task D | edit: swap | hand-written sentence (two names, so a swap clearly changes the meaning)")
    print(wrap(" SOURCE:    ", src))
    print(wrap(" NEAR-MISS: ", g))
    print(f"   word overlap {jaccard(src, g):.2f} | BLEU vs source {bleu(g, src):.1f} | tries {tries} | "
          f"project filter: {'kept' if not problems else 'removed (' + ', '.join(problems) + ')'}")
    if problems:
        print("   (removed by the filter, so not judged)")
    else:
        judge_table([(src, g)], [""], enc, llm, success_if_para=False, yes_no=True)


# --------------------------------------------------------------------------------------------- your own input
def custom_pair(args, base, enc, llm):
    banner("YOUR PAIR: every model runs on it now")
    print(wrap(" s1: ", args.s1))
    print(wrap(" s2: ", args.s2))
    pair = [(args.s1, args.s2)]
    rows = []
    for ds in DATASETS:
        rows.append(("TF-IDF + LR", NAME[ds], base.predict(ds, pair)[0], True))
        rows.append(("BERT-base", NAME[ds], enc.predict(f"bert_{ds}", pair)[0], True))
        rows.append(("DeBERTa-v3", NAME[ds], enc.predict(f"deb_{ds}", pair)[0], True))
        enc.release()
    rows.append(("DeBERTa debiased", "QQP", enc.predict("debias_qqp", pair)[0], True))
    rows.append(("Qwen2.5-7B", "zero-shot", llm.judge(pair)[0], llm.prob))
    tab = pd.DataFrame([{"model": m, "trained on": d, "P(paraphrase)": f"{p:.2f}" if (p is not None and pr) else "-",
                         "says": says(p)} for m, d, p, pr in rows if p is not None])
    show(tab, indent="   ")


def custom_sentence(args, enc, llm):
    banner("YOUR SENTENCE: Qwen paraphrases it and makes meaning-changing edits now")
    if not llm.backend:
        print(f"\n  This needs Qwen. {llm.status}")
        return
    src = args.sentence
    gen, tries = paraphrase(llm, src, "qqp")
    if gen is None:
        return
    print()
    print(wrap(" SOURCE:     ", src))
    print(wrap(" PARAPHRASE: ", gen))
    problems = taskA_problems(src, gen)
    print(f"   word overlap {jaccard(src, gen):.2f} | BLEU vs source {bleu(gen, src):.1f} | "
          f"project filter: {'kept' if not problems else 'removed (' + ', '.join(problems) + ')'}")
    judge_table([(src, gen)], [""], enc, llm)
    for edit in ["number", "negation", "swap"]:
        out, problems, tries = near_miss(llm, src, edit, None)
        if out is None:
            return
        print(f"\n ── edit: {edit}")
        print(wrap(" NEAR-MISS:  ", out))
        print(f"   tries {tries} | project filter: {'kept' if not problems else 'removed (' + ', '.join(problems) + ')'}")
        if problems:
            print("   (removed by the filter, so not judged)")
        else:
            judge_table([(src, out)], [""], enc, llm, success_if_para=False, yes_no=True)


# --------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="CS6120 paraphrase identification and generation demo "
                                             "(all models run now on a sample of the test set)")
    ap.add_argument("--step", choices=["identify", "generate", "all"], default="all")
    ap.add_argument("--n", type=int, default=4, help="test pairs per dataset in Step 1 (default 4, at most 30)")
    ap.add_argument("--seed", type=int, default=0, help="random seed for choosing test rows (default 0)")
    ap.add_argument("--llm", choices=["auto", "hf", "ollama", "none"], default="auto",
                    help="how to run Qwen2.5-7B: auto = Hugging Face on a GPU, otherwise Ollama")
    ap.add_argument("--s1", help="your own sentence 1 (use with --s2)")
    ap.add_argument("--s2", help="your own sentence 2 (use with --s1)")
    ap.add_argument("--sentence", help="your own sentence for Qwen to paraphrase and edit")
    ap.add_argument("--no-install", action="store_true",
                    help="run with this Python as it is (no check, no private environment)")
    args = ap.parse_args()
    if bool(args.s1) != bool(args.s2):
        ap.error("--s1 and --s2 go together")

    start = time.time()
    try:
        import sklearn
        import scipy  # noqa: F401
        sk = sklearn.__version__
    except Exception as e:                                   # show the real error (missing, or incompatible versions)
        sys.exit(f"demo.py could not import scikit-learn/scipy: {type(e).__name__}: {e}\n"
                 f"Python used: {sys.executable}\n"
                 f"Fix: {sys.executable} -m pip install --upgrade -r requirements.txt")
    banner("CS6120 Paraphrase Identification and Generation | demo (fresh inference)", first=True)
    print(f" python {sys.version.split()[0]} | pandas {pd.__version__} | scikit-learn {sk}")
    guard_torchvision()
    base, enc, llm = Baseline(), Encoders(), LLM(args.llm)
    print(f" {base.status}\n {enc.status}\n {llm.status}")

    if args.s1:
        custom_pair(args, base, enc, llm)
    elif args.sentence:
        custom_sentence(args, enc, llm)
    else:
        if args.step in ("identify", "all"):
            step_identification(args, base, enc, llm)
        if args.step in ("generate", "all"):
            step_generation(args, enc, llm)

    ran = [f"TF-IDF + LR {'yes' if base.models else 'NO'}",
           f"BERT/DeBERTa {'yes, on ' + enc.device if enc.ok else 'NO (torch/transformers missing)'}"
           f"{' (could not run: ' + ', '.join(enc.failed) + ')' if enc.failed else ''}",
           f"Qwen2.5-7B {'yes, ' + ('Hugging Face on ' + llm.device if llm.backend == 'hf' else 'Ollama 4-bit') if llm.backend else 'NO'}"]
    print(f"\n ran now: {' | '.join(ran)}")
    print(f" runtime {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()