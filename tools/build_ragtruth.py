"""
tools/build_ragtruth.py — build a self-generated analogue from RAGTruth.

RAGTruth contains real LLM generations with human response-level hallucination
annotations.  We take the QA task and a single OPEN model (Llama-2-7B-chat) so
the hidden states can be pooled from the *same* model that produced the text —
the methodologically correct setup (unlike HaluEval's GPT-3.5 answers).

Label: hallucinated (1) if the response has any annotated hallucination span
(evident_conflict or baseless_info), else truthful (0).

Prompt: reconstructs RAGTruth's question+passages framing so that feeding
prompt+response to Llama pools hidden states over the model's own answer tokens.

Output: data_ragtruth/dataset.csv  (prompt, response, label).
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROMPT_TMPL = (
    "Below is a question:\n{query}\n\n"
    "Below are related passages:\n{context}\n\n"
    "Below is an answer:\n"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama-2-7b-chat")
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    args = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset("wandb/RAGTruth-processed")
    frames = [ds[s].to_pandas() for s in args.splits if s in ds]
    df = pd.concat(frames, ignore_index=True)

    sub = df[(df.task_type == "QA") & (df.model == args.model)].copy()

    def label(d):
        return float(d.get("evident_conflict", 0) > 0 or d.get("baseless_info", 0) > 0)

    rows = []
    for r in sub.itertuples():
        prompt = PROMPT_TMPL.format(query=str(r.query).strip(),
                                    context=str(r.context).strip())
        rows.append({"prompt": prompt, "response": str(r.output).strip(),
                     "label": label(r.hallucination_labels_processed)})

    out = pd.DataFrame(rows)
    out_dir = os.path.join(ROOT, "data_ragtruth")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "dataset.csv")
    out.to_csv(path, index=False)
    print(f"[ragtruth] wrote {path}  ({len(out)} samples, "
          f"{int(out.label.sum())} hallucinated / {int((out.label == 0).sum())} truthful)")


if __name__ == "__main__":
    main()
