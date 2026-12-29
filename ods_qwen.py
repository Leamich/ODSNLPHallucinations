"""Score SMILES responses with the local Qwen2.5-0.5B base checkpoint."""

import argparse
import csv
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


JUDGE_SUFFIX = (
    "<|im_end|>\n<|im_start|>user\n"
    "Does the assistant's answer contain information unsupported by the given "
    "context or fail to answer the question correctly? Reply with Yes or No."
    "<|im_end|>\n<|im_start|>assistant\n"
)


@torch.inference_mode()
def score_batch(model, rows, suffix_ids, judge_weight, pad_id):
    # The judge extension cannot affect answer logits under causal attention.
    prefixes = [prompt + answer + suffix_ids for _, prompt, answer in rows]
    lengths = torch.tensor([len(prefix) for prefix in prefixes])
    positions = torch.arange(int(lengths.max()))
    attention_mask = positions.unsqueeze(0) < lengths.unsqueeze(1)
    inputs = torch.full(attention_mask.shape, pad_id, dtype=torch.long)
    for index, prefix in enumerate(prefixes):
        inputs[index, : len(prefix)] = torch.tensor(prefix)

    hidden = model.model(
        input_ids=inputs, attention_mask=attention_mask, use_cache=False
    ).last_hidden_state

    judge_hidden = hidden[torch.arange(len(rows)), lengths - 1]
    judge = F.linear(judge_hidden, judge_weight).float().softmax(dim=-1)[:, 0]

    answer_hidden = []
    answer_tokens = []
    for index, (_, prompt, answer) in enumerate(rows):
        first_predictor = len(prompt) - 1
        answer_hidden.append(hidden[index, first_predictor : first_predictor + len(answer)])
        answer_tokens.extend(answer)

    answer_hidden = torch.cat(answer_hidden)
    answer_tokens = torch.tensor(answer_tokens)
    nll_values = []
    entropy_values = []
    for predictors, targets in zip(answer_hidden.split(128), answer_tokens.split(128)):
        logits = model.lm_head(predictors).float()
        log_probs = logits.log_softmax(dim=-1)
        nll_values.append(-log_probs.gather(1, targets.unsqueeze(1)).squeeze(1))
        entropy_values.append(-(log_probs.exp() * log_probs).sum(dim=-1))

    counts = [len(answer) for _, _, answer in rows]
    nll = [values.mean().item() for values in torch.cat(nll_values).split(counts)]
    entropy = [values.mean().item() for values in torch.cat(entropy_values).split(counts)]
    return [
        (row_id, nll[index], entropy[index], judge[index].item())
        for index, (row_id, _, _) in enumerate(rows)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset.csv"))
    parser.add_argument("--model", type=Path, default=Path(".cache/qwen"))
    parser.add_argument("--output", type=Path, default=Path("results/qwen.csv"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, local_files_only=True
    ).eval()
    suffix_ids = tokenizer.encode(JUDGE_SUFFIX, add_special_tokens=False)
    judge_tokens = [
        tokenizer.encode(label, add_special_tokens=False) for label in ("Yes", "No")
    ]
    if any(len(token_ids) != 1 for token_ids in judge_tokens):
        raise ValueError("The judge options must each tokenize to one token.")
    judge_weight = model.lm_head.weight[[token_ids[0] for token_ids in judge_tokens]].detach()

    with args.dataset.open(encoding="utf-8-sig", newline="") as source:
        data = list(csv.DictReader(source))
    # Keep the token boundary where generation began and exclude the stop token.
    prompts = tokenizer(
        [row["prompt"] for row in data], add_special_tokens=False
    )["input_ids"]
    answers = tokenizer(
        [row["response"].removesuffix(tokenizer.eos_token) for row in data],
        add_special_tokens=False,
    )["input_ids"]
    if any(not prompt or not answer for prompt, answer in zip(prompts, answers)):
        raise ValueError("Every row must have a nonempty tokenized prompt and answer.")

    rows = sorted(
        ((index, prompt, answer) for index, (prompt, answer) in enumerate(zip(prompts, answers))),
        key=lambda row: len(row[1]) + len(row[2]),
    )
    print(
        f"{len(rows)} rows, {sum(len(p) + len(a) + len(suffix_ids) for _, p, a in rows)} tokens",
        flush=True,
    )
    start = time.monotonic()
    scores = []
    for offset in range(0, len(rows), args.batch_size):
        scores.extend(
            score_batch(
                model, rows[offset : offset + args.batch_size], suffix_ids,
                judge_weight, tokenizer.pad_token_id,
            )
        )
        if offset == 0 or len(scores) % (args.batch_size * 10) == 0 or len(scores) == len(rows):
            print(f"{len(scores)}/{len(rows)} rows in {time.monotonic() - start:.1f}s", flush=True)

    with args.output.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(("row_id", "nll", "entropy", "judge"))
        writer.writerows(sorted(scores))


if __name__ == "__main__":
    main()
