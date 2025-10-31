import json
from pathlib import Path
import joblib, pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
tfidf = joblib.load(ROOT/"artifacts/tfidf.joblib")
clf   = joblib.load(ROOT/"artifacts/logreg.joblib")
LABELS = list(clf.classes_)

seed = [json.loads(l) for l in open(ROOT/"data/seed.jsonl", encoding="utf-8")]
df = pd.DataFrame(seed)
X = tfidf.transform(df["text"])
pred = clf.predict(X)

print("\n=== Eval on HUMAN seed ===")
print(classification_report(df["label"], pred, labels=LABELS, digits=3))
print("\nConfusion matrix (labels order):", LABELS)
print(confusion_matrix(df["label"], pred, labels=LABELS))