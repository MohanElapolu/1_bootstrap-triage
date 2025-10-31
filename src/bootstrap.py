# src/bootstrap.py
import json, random, pathlib
from dataclasses import dataclass
from typing import List, Dict, Any
import pandas as pd
from pydantic import BaseModel, Field, validator
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
#from llm_client import llm_call
import joblib
from transformers import pipeline

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ART = ROOT / "artifacts"
ART.mkdir(exist_ok=True)

# ---------- 1) Label schema (Support Triage) ----------
@dataclass(frozen=True)
class LabelDef:
    name: str
    definition: str
    positive_cues: List[str]
    negative_cues: List[str]

LABELS: List[LabelDef] = [
    LabelDef(
        "billing",
        "Payment, subscription, or invoice related issues.",
        ["charged", "invoice", "billing", "refund", "credit card", "receipt"],
        ["crash", "bug", "error", "how do I"]
    ),
    LabelDef(
        "bug",
        "Product defects or errors that break expected behavior.",
        ["error", "exception", "crash", "broken", "doesn't work", "bug"],
        ["price", "refund", "how do I", "invoice"]
    ),
    LabelDef(
        "how_to",
        "User asks for guidance or steps to accomplish a task.",
        ["how do I", "where can I", "steps", "tutorial", "guide"],
        ["error", "crash", "charged", "invoice"]
    ),
]

LABEL_NAMES = [l.name for l in LABELS]

class LLMLabel(BaseModel):
    label: str = Field(..., description=f"One of: {LABEL_NAMES}")
    rationale: str

    @validator("label")
    def valid_label(cls, v):
        if v not in LABEL_NAMES:
            raise ValueError(f"Invalid label: {v}")
        return v

SYSTEM = "You are a careful labeling assistant. Output strictly in JSON."

PROMPT_TMPL = """You are labeling a single short customer message into one of these classes:

{schema}

Text:
\"\"\"{text}\"\"\"

Rules:
- Return ONLY a compact JSON object: {{"label": <one_of_labels>, "rationale": "<brief reason>"}}
- Choose the SINGLE best label.
- If ambiguous, pick the closest label based on definitions and cues.
"""

def render_schema() -> str:
    lines = []
    for l in LABELS:
        lines.append(
            f"- {l.name}: {l.definition}\n"
            f"  positive cues: {', '.join(l.positive_cues)}\n"
            f"  negative cues: {', '.join(l.negative_cues)}"
        )
    return "\n".join(lines)

def read_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f]

def write_jsonl(path: pathlib.Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

# ---------- 2) Load data ----------
seed = read_jsonl(DATA / "seed.jsonl")                      # [{"text": "...", "label": "..."}]
try:
    unlabeled = read_jsonl(DATA / "unlabeled.jsonl")        # [{"text": "..."}]
except FileNotFoundError:
    print("WARNING: data/unlabeled.jsonl not found. Create it or run 'python src/make_unlabeled.py'.")
    unlabeled = []

# ---------- 3) LLM labeling ----------
schema_str = render_schema()
#labeled_rows = []
#for row in tqdm(unlabeled, desc="LLM labeling"):
#    prompt = PROMPT_TMPL.format(schema=schema_str, text=row["text"])
#    raw = llm_call(prompt, system=SYSTEM)
#    try:
#        first_brace = raw.find("{")
#        last_brace = raw.rfind("}")
#        payload = json.loads(raw[first_brace:last_brace+1])
#        parsed = LLMLabel(**payload)
#        labeled_rows.append({"text": row["text"], "label": parsed.label, "rationale": parsed.rationale})
#    except Exception as e:
#        labeled_rows.append({"text": row["text"], "label": random.choice(LABEL_NAMES), "rationale": f"fallback_parse: {e}"})

candidate_labels = [l.name for l in LABELS]
zs = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")  # free local

labeled_rows = []
for row in tqdm(unlabeled, desc="Zero-shot labeling"):
    res = zs(row["text"], candidate_labels=candidate_labels, multi_label=False)
    top_label = res["labels"][0]
    top_score = float(res["scores"][0])
    labeled_rows.append({
        "text": row["text"],
        "label": top_label,
        "rationale": f"zs score={top_score:.3f}"
    })

if not labeled_rows:
    raise SystemExit("No unlabeled rows to process. Add data/unlabeled.jsonl or run make_unlabeled.py")

write_jsonl(DATA / "labeled.jsonl", labeled_rows)
print(f"Wrote {len(labeled_rows)} labels to data/labeled.jsonl")

# ---------- 4) Vectorize & train ----------
df = pd.DataFrame(labeled_rows)
seed_df = pd.DataFrame(seed)


# 1) Ensure every class has at least 2 rows (required by stratified split)
counts = df["label"].value_counts()
for label_name in LABEL_NAMES:
    have = int(counts.get(label_name, 0))
    need = max(0, 2 - have)
    if need > 0:
        # duplicate from seed to pad the minority class
        add = seed_df[seed_df["label"] == label_name].sample(
            n=need, replace=True, random_state=42
        )
        df = pd.concat([df, add.assign(rationale="seed_augmentation")], ignore_index=True)

# Recompute counts after augmentation
counts = df["label"].value_counts()
n_classes = len(LABEL_NAMES)
n_samples = len(df)

print("Label counts after augmentation:", counts.to_dict())
print(f"Total samples: {n_samples}, classes: {n_classes}")

# 2) Choose a safe test size:
#    - Must be >= n_classes (so each class can appear at least once)
#    - Also leave at least n_classes in train
base_test = max(int(round(0.2 * n_samples)), n_classes)
max_allowed = n_samples - n_classes  # ensure train will also have >= n_classes
safe_test = min(base_test, max_allowed)

if safe_test < n_classes:
    # Still too small overall; fall back to unstratified split
    print("Dataset too small for stratified split. Falling back to unstratified split.")
    strat = None
    test_size = max(1, int(round(0.2 * n_samples)))
else:
    strat = df["label"]
    test_size = safe_test

print(f"test_size={test_size}, stratified={'yes' if strat is not None else 'no'}")



X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=test_size, random_state=42, stratify=strat
)

tfidf = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_df=0.9)
Xtr = tfidf.fit_transform(X_train)
Xte = tfidf.transform(X_test)

clf = LogisticRegression(max_iter=200)
clf.fit(Xtr, y_train)

# ---------- 5) Eval on LLM-labeled holdout ----------
pred = clf.predict(Xte)
print("\n=== Eval on LLM-labeled holdout ===")
print(classification_report(y_test, pred, digits=3, labels=LABEL_NAMES))
print("\nConfusion matrix (labels order):", LABEL_NAMES)
print(confusion_matrix(y_test, pred, labels=LABEL_NAMES))

# ---------- 6) Sanity check on HUMAN seed ----------
seed_df = pd.DataFrame(seed)
X_seed = tfidf.transform(seed_df["text"])
seed_pred = clf.predict(X_seed)
print("\n=== Eval on HUMAN seed (sanity check) ===")
print(classification_report(seed_df["label"], seed_pred, digits=3, labels=LABEL_NAMES))

# ---------- 7) Save artifacts ----------
joblib.dump(tfidf, ART / "tfidf.joblib")
joblib.dump(clf, ART / "logreg.joblib")
print("\nSaved artifacts to artifacts/")