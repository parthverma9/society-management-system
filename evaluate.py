"""
Measures how accurate the complaint triage is.

Run from the main project folder (with the venv active):
    python evaluate.py
"""
from dotenv import load_dotenv

load_dotenv()

import time

import pandas as pd

from app.complaint_triage import fallback_triage, triage_with_llm

df = pd.read_csv("data/labeled_complaints.csv")
print(f"Loaded {len(df)} labeled complaints\n")

llm_cat, llm_pri, rule_cat, rule_pri = [], [], [], []
llm_errors = 0

for i, row in df.iterrows():
    # 1) Keyword rules (the fallback)
    rule = fallback_triage(row["text"])
    rule_cat.append(rule.category.value)
    rule_pri.append(rule.priority.value)

    # 2) The LLM
    try:
        result = triage_with_llm(row["text"])
        llm_cat.append(result.category.value)
        llm_pri.append(result.priority.value)
    except Exception as e:
        llm_errors += 1
        llm_cat.append("ERROR")
        llm_pri.append("ERROR")
        if llm_errors == 1:
            print("\nFirst LLM error:", repr(e))

    print(f"\rProcessed {i + 1}/{len(df)}", end="")
    time.sleep(2.5)  # pause to stay within the free-tier rate limit

print("\n")

df["llm_category"] = llm_cat
df["llm_priority"] = llm_pri
df["rule_category"] = rule_cat
df["rule_priority"] = rule_pri

if llm_errors == len(df):
    print("All LLM calls failed. Check GROQ_API_KEY in .env.")
    print("Rule-based results are still shown below.\n")


def accuracy(pred_col, true_col):
    return (df[pred_col] == df[true_col]).mean()


print("=" * 46)
print(f"{'':22}{'LLM':>10}{'Rules':>10}")
print("-" * 46)
print(f"{'Category accuracy':22}{accuracy('llm_category', 'true_category'):>10.0%}"
      f"{accuracy('rule_category', 'true_category'):>10.0%}")
print(f"{'Priority accuracy':22}{accuracy('llm_priority', 'true_priority'):>10.0%}"
      f"{accuracy('rule_priority', 'true_priority'):>10.0%}")
print("=" * 46)
if llm_errors:
    print(f"LLM errors: {llm_errors} of {len(df)}")

print("\nCategory accuracy by class:")
for cat, g in df.groupby("true_category"):
    llm_acc = (g["llm_category"] == g["true_category"]).mean()
    rule_acc = (g["rule_category"] == g["true_category"]).mean()
    print(f"  {cat:12} n={len(g):<3} LLM={llm_acc:>4.0%}  Rules={rule_acc:>4.0%}")

wrong = df[df["llm_category"] != df["true_category"]]
if len(wrong):
    print("\nComplaints where the LLM got the category wrong:")
    for _, r in wrong.iterrows():
        print(f"  - \"{r['text']}\"  true={r['true_category']}  llm={r['llm_category']}")

df.to_csv("data/results.csv", index=False)
print("\nFull results saved to data/results.csv")