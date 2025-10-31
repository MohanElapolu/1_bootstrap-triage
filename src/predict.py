# src/predict.py
import argparse, json, sys
from pathlib import Path
import joblib
import pandas as pd

ART = Path(__file__).resolve().parents[1] / "artifacts"
tfidf = joblib.load(ART / "tfidf.joblib")
clf   = joblib.load(ART / "logreg.joblib")
LABELS = list(clf.classes_)

def predict_rows(texts):
    X = tfidf.transform(texts)
    probs = clf.predict_proba(X)
    preds = clf.predict(X)
    out = []
    for t, y, pr in zip(texts, preds, probs):
        out.append({
            "text": t,
            "pred_label": y,
            "scores": {LABELS[i]: float(pr[i]) for i in range(len(LABELS))}
        })
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", nargs="*", help="One or more texts to classify")
    ap.add_argument("--infile", type=str, help="Path to JSONL with {'text':...}")
    ap.add_argument("--outfile", type=str, help="Write JSONL predictions here")
    args = ap.parse_args()

    rows = []
    if args.text:
        rows = [{"text": t} for t in args.text]
    elif args.infile:
        rows = [json.loads(l) for l in open(args.infile)]
    else:
        print("Provide --text ... or --infile data.jsonl", file=sys.stderr); sys.exit(1)

    preds = predict_rows([r["text"] for r in rows])

    if args.outfile:
        with open(args.outfile, "w", encoding="utf-8") as f:
            for r in preds: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(preds)} rows to {args.outfile}")
    else:
        for r in preds: print(json.dumps(r, ensure_ascii=False))
        
if __name__ == "__main__":
    main()