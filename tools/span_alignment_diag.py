"""
tools/span_alignment_diag.py — diagnose response-span alignment for extract.py.

The potential bug: extract.py calls _response_start(tokenizer, prompt) which
tokenizes the prompt ALONE and returns len(ids), then uses this as resp_from
when processing the joint tokenization of prompt+response. If the tokenizer is
NOT monotone (i.e., tokenize(a+b) != [tokenize(a); tokenize(b)]) then resp_from
is wrong.

This diagnostic requires the Qwen2.5-0.5B tokenizer to be installed (transformers).
If transformers is not available, it reports that and exits.

Run:
    python tools/span_alignment_diag.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

try:
    from transformers import AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

from pipeline import config, data

if not HAS_TRANSFORMERS:
    print("transformers not installed — cannot load tokenizer for span-alignment diagnostic.")
    print("GPU TODO: run this diagnostic on the GPU machine where transformers is installed.")
    sys.exit(0)

MODEL = config.dataset_model('smiles')
MAX_LEN = config.dataset_maxlen('smiles')

print(f"Loading tokenizer: {MODEL} ...")
try:
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
except Exception as e:
    print(f"Could not load tokenizer: {e}")
    print("GPU TODO: run this diagnostic on the GPU machine.")
    sys.exit(0)

print("Loading SMILES train data...")
train_df = data.load(config.dataset_path('smiles', 'train'))

# Sample 100 rows randomly
rng = np.random.RandomState(0)
sample_idx = rng.choice(len(train_df), min(100, len(train_df)), replace=False)
sample = train_df.iloc[sample_idx]

mismatches = []
prefix_ok = []

for _, row in sample.iterrows():
    prompt = str(row['prompt'])
    text = str(row['prompt']) + str(row['response'])

    # Tokenize joint
    joint_ids = tok(text, truncation=True, max_length=MAX_LEN)['input_ids']
    # Tokenize prompt alone
    prompt_ids = tok(prompt, truncation=True, max_length=MAX_LEN)['input_ids']
    resp_from = len(prompt_ids)

    # Check: is prompt_ids a prefix of joint_ids?
    actual_prefix = joint_ids[:len(prompt_ids)]
    is_prefix = (actual_prefix == prompt_ids)

    if not is_prefix:
        # Find first mismatch position
        mismatch_at = next((i for i, (a, b) in enumerate(zip(actual_prefix, prompt_ids)) if a != b), -1)
        mismatches.append({
            'resp_from_prompt_alone': resp_from,
            'mismatch_at': mismatch_at,
            'prompt_len': len(prompt_ids),
            'joint_len': len(joint_ids),
        })
    else:
        prefix_ok.append(resp_from)

n_total = len(sample)
n_mismatch = len(mismatches)
print(f"\nSpan alignment diagnostic over {n_total} sampled prompts:")
print(f"  Prompt tokens are exact prefix of joint tokens: {n_total - n_mismatch}/{n_total}")
print(f"  Mismatches (prefix NOT preserved): {n_mismatch}/{n_total}")
if n_mismatch > 0:
    mismatch_positions = [m['mismatch_at'] for m in mismatches]
    print(f"  First mismatch at token positions: {mismatch_positions[:10]}")
    print("  This indicates the tokenizer is NOT prefix-monotone for this template.")
    print("  resp_from is therefore systematically wrong, potentially by 0-2 tokens.")
    print("  RECOMMENDATION: GPU TODO — re-extract using joint tokenization and a")
    print("  sentinel token (e.g., find the response start in the joint token sequence).")
else:
    print("  OK — tokenizer is prefix-monotone for all sampled prompts.")
    print("  resp_from computed from prompt-alone tokenization is correct.")

if prefix_ok:
    arr = np.array(prefix_ok)
    print(f"  Prompt token lengths (correct): mean={arr.mean():.1f} std={arr.std():.1f} min={arr.min()} max={arr.max()}")
