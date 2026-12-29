"""Score SMILES with the published HHEM-2.1-Open token classifier."""
import csv
import re
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, T5Config, T5ForTokenClassification

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache/hhem"
PROMPT = "<pad> Determine if the hypothesis is true given the premise?\n\nPremise: {}\n\nHypothesis: {}"


def inputs():
    with (ROOT / "data/dataset.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            context = re.search(r"single brief but complete sentence\.\s*(.*?)\s*Note that your answer",
                                row["prompt"], re.S)
            if not context:
                raise ValueError("Unexpected SMILES prompt format")
            yield PROMPT.format(context[1].strip(), row["response"].removesuffix("<|endoftext|>").strip())


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    # Use only weights, without executing downloaded Python code.
    path = CACHE / "model.safetensors"
    if not path.exists() or not (CACHE / "flan/tokenizer.json").exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download("vectara/hallucination_evaluation_model", "model.safetensors",
                        revision="de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8", local_dir=CACHE)
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            hf_hub_download("google/flan-t5-base", name, local_dir=CACHE / "flan",
                            revision="7bcac572ce56db69c1ea7c8af255c5d7c9672fc2")
    tok = AutoTokenizer.from_pretrained(CACHE / "flan")
    net = T5ForTokenClassification(T5Config.from_pretrained(CACHE / "flan")).eval()
    weights = {k.removeprefix("t5."): v for k, v in load_file(path).items()}
    weights.setdefault("transformer.encoder.embed_tokens.weight", weights["transformer.shared.weight"])
    net.load_state_dict(weights, strict=True)
    texts = list(inputs())
    ids = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    scores = [None] * len(ids)
    for start in range(0, len(ids), 8):
        batch = ids[start:start+8]
        x = tok([texts[i] for i in batch], padding=True, return_tensors="pt", truncation=False)
        risk = net(**x).logits[:, 0].softmax(-1)[:, 0]
        for i, score in zip(batch, risk.tolist()):
            scores[i] = score
        if start % 80 == 0:
            print(start, risk[0].item(), flush=True)
    with (ROOT / "results/hhem.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["row_id", "hhem"])
        out.writerows(enumerate(scores))


if __name__ == "__main__":
    main()
