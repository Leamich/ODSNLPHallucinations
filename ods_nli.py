"""Score SMILES responses for non-entailment against their contexts.

Model files in .cache/nli come from cross-encoder/nli-deberta-v3-xsmall
at revision a150876415327c80daeff35ca6f68f5ed8cf5c24.
"""

import csv
import re
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / ".cache" / "nli"
BATCH_SIZE = 8

# Match the SMILES context extraction in pipeline/data.py without requiring pandas.
CONTEXT_PATTERN = re.compile(
    r"single brief but complete sentence\.\s*(.*?)\s*Note that your answer",
    re.S,
)


def main() -> None:
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)

    premises = []
    hypotheses = []
    with (ROOT / "data" / "dataset.csv").open(encoding="utf-8-sig", newline="") as source:
        for row_id, row in enumerate(csv.DictReader(source)):
            context = CONTEXT_PATTERN.search(row["prompt"])
            if context is None or not context[1].strip():
                raise ValueError(f"Missing context in row {row_id}")
            premises.append(context[1].strip())
            hypotheses.append(row["response"].strip().removesuffix("<|endoftext|>").rstrip())

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR, local_files_only=True, use_safetensors=True,
    ).eval()
    entailment = model.config.label2id["entailment"]
    encoded = tokenizer(
        premises, hypotheses, truncation=True, max_length=model.config.max_position_embeddings,
        return_length=True,
    )
    token_lengths = encoded.pop("length")
    ordered_row_ids = sorted(range(len(premises)), key=token_lengths.__getitem__)
    scores = [0.0] * len(premises)

    with torch.inference_mode():
        for start in range(0, len(ordered_row_ids), BATCH_SIZE):
            row_ids = ordered_row_ids[start:start + BATCH_SIZE]
            batch = {name: [values[i] for i in row_ids] for name, values in encoded.items()}
            inputs = tokenizer.pad(batch, return_tensors="pt")
            probabilities = model(**inputs).logits.softmax(dim=-1)[:, entailment]
            for row_id, score in zip(row_ids, (1 - probabilities).tolist(), strict=True):
                scores[row_id] = score
            done = start + len(row_ids)
            if done % 256 == 0 or done == len(ordered_row_ids):
                print(f"Scored {done}/{len(ordered_row_ids)} rows", flush=True)

    with (ROOT / "results" / "nli.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["row_id", "nli"])
        writer.writerows(enumerate(scores))


if __name__ == "__main__":
    main()
