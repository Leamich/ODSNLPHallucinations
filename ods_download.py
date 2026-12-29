"""Fetch the two local-only checkpoints for the ODS baselines."""
from pathlib import Path
from hashlib import file_digest

from huggingface_hub import hf_hub_download


CHECKPOINTS = {
    "nli": (
        "cross-encoder/nli-deberta-v3-xsmall",
        "a150876415327c80daeff35ca6f68f5ed8cf5c24",
        "4e4fc4977f8d29d2a164255c8f69b9d6c158deeb309bb5e70445b94666ccd9e9",
    ),
    "qwen": (
        "Qwen/Qwen2.5-0.5B",
        "060db6499f32faf8b98477b0a26969ef7d8b9987",
        "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342",
    ),
}


def main():
    for name, (repo, revision, digest) in CHECKPOINTS.items():
        folder = Path(__file__).resolve().parent / ".cache" / name
        for file in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
            if not (folder / file).exists():
                hf_hub_download(repo, file, revision=revision, local_dir=folder)
        with (folder / "model.safetensors").open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected weights for {repo}")
        print(f"Verified {repo} at {revision}")


if __name__ == "__main__":
    main()
