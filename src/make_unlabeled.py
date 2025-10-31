# src/make_unlabeled.py
import json, random, pathlib
DATA = pathlib.Path(__file__).resolve().parents[1] / "data"

billing_tpl = [
  "I was charged twice this month for my subscription.",
  "Where can I find last month's invoice?",
  "Please refund the accidental yearly charge.",
  "My card was declined but I see a pending charge.",
  "How do I update my billing address on the receipt?",
]
bug_tpl = [
  "The app crashes whenever I click Export.",
  "I get a 500 error when saving the form.",
  "Upload spins forever and never completes.",
  "The dashboard loads blank after login.",
  "Button does nothing on Safari 17.",
]
howto_tpl = [
  "How do I invite a teammate to my workspace?",
  "Where can I change my email preferences?",
  "What are the steps to export data to CSV?",
  "How do I set up SSO for my org?",
  "Where do I find API keys?",
]

all_tpl = billing_tpl + bug_tpl + howto_tpl

rows = [{"text": random.choice(all_tpl)} for _ in range(150)]
with (DATA / "unlabeled.jsonl").open("w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print("Wrote 150 rows to data/unlabeled.jsonl")
