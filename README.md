# Detecting unsupported answers in grounded QA

**[English report (PDF)](report/en/paper.pdf)** | [LaTeX source](report/en/paper.tex) | [Отчёт на русском языке](report/paper.pdf) | [Stratified metrics](results/ods_metrics.csv) | [Context-held-out metrics](results/ods_group_metrics.csv)

This ODS NLP Course project extends the [original SMILES study](https://github.com/Leamich/SMILES-2026-Hallucination-Detection/tree/49f0bdee46e6f0f81611b706946f03f45b6404d8). The question is whether a supervised probe on a frozen language model ranks unsupported answers better than lexical classifiers, uncertainty scores and external verifiers.

**Main result.** The linear probe reproduced the archived 0.7603 AUROC on 689 labeled SMILES examples. It scored 0.7593 when entire contexts were held out. HHEM scored 0.7401. The probe's paired 95% interval for its AUROC advantage over HHEM spans zero ([-0.0224, 0.0644]). This comparison does not establish a dataset record.

## What was evaluated

SMILES supplied 483 positive and 206 negative labels in [data/dataset.csv](data/dataset.csv). The labeling script is unavailable. No new human annotation is claimed. The 100 rows of [data/test.csv](data/test.csv) have no labels and do not enter any metric. See the paper for data provenance, metrics and failure analysis.

- The fixed probe uses the configuration in [results/compare.json](results/compare.json), layers 8 through 15, response maxima, standardization, PCA to 128 dimensions and class-balanced logistic regression. The original sweep tried other layer sets and regularization values. Its best score is a separate historical result.
- Two TF-IDF classifiers fit on training folds. HHEM and DeBERTa NLI compare passage and answer. The base Qwen checkpoint scores the recorded answer by mean token NLL and entropy, and supplies an exploratory Yes/No self-judgment.
- Each score increases with estimated hallucination risk. Supervised probabilities use a threshold of 0.5. Fixed model scores use accuracy-maximizing thresholds from training rows only. Accuracy can differ from the archived threshold sweep. AP is non-interpolated average precision.
- Stratified folds use seed 42. Grouped folds keep all rows of each exact passage together. Both use five folds and 2,000 paired bootstrap samples of the 538 contexts. CSV differences are competitor minus probe. Intervals condition on fixed predictions.
- This is a comparison of available systems with different supervision and input limits. The automatic labels, short answers, truncation and prior model selection constrain interpretation.

## Reproduce the paper

Run commands from the repository root. Building either PDF requires XeLaTeX and Times New Roman. Metric replay works offline without model weights, hidden states or a GPU. The tested analysis environment used Python 3.13, NumPy 2.5.3, pandas 3.1.1, SciPy 1.18.1, scikit-learn 1.9.1 and Matplotlib 3.11.2.

```sh
python ods_compare.py --replay
python ods_compare.py --group --replay
python -m unittest test_ods
cd report/en
xelatex -halt-on-error paper.tex
xelatex -halt-on-error paper.tex
```

The two replay commands validate labels, row IDs and folds in [stratified scores](results/ods_scores.csv) and [grouped scores](results/ods_group_scores.csv). They regenerate metrics, including paired intervals. The English build uses the checked-in tables and figure in `report/en/`. To regenerate the Russian tables and figure, run `python ods_report.py tables` from the repository root and compile in `report/`. Prose refers to these specific runs.

### Refit the classifiers

The original activation cache is excluded from version control. Regenerate it with the upstream extraction pipeline or supply the original training NPZ via `--cache`. The run here reused the original NPZ (SHA-256 `dd5791b04392e97460a45914db556cb1f42d56135e635a95b6ac37904bd052b1`). Re-extraction can vary with hardware and model revision.

```sh
python run.py extract --dataset smiles
python ods_compare.py
python ods_compare.py --group
```

Both fits load [results/external.csv](results/external.csv) by default. Use `--external PATH` for another file containing unique zero-based row IDs in `row_id` and finite numeric risk scores. The archived experiments use the upstream [pipeline](pipeline), [run.py](run.py) and [requirements.txt](requirements.txt).

### Recompute external scores

The neural scripts ran locally on CPU with PyTorch 2.14.1, Transformers 5.20.2, safetensors 0.8.0 and huggingface-hub 2.3.0. Use Python 3.11 or newer for the download helper. The public checkpoints require about 1.8 GB of disk space plus the original probe cache. No examples are sent to hosted model APIs.

```sh
python ods_download.py
python ods_nli.py
python ods_hhem.py
python ods_qwen.py --threads 12
python ods_report.py collect
python ods_compare.py
python ods_compare.py --group
python ods_report.py tables
```

The helper pins DeBERTa and Qwen revisions and verifies their weight hashes. HHEM fetches its own pinned weights and FLAN-T5 tokenizer. It uses the published template and class-0 probability through the native T5 token classifier. The 512-token FLAN tokenizer advisory can appear on long inputs. HHEM runs without truncation. Qwen also reads full inputs. The original probe and NLI have 512-token limits.

The upstream license and archived results are preserved. Model and dataset terms remain those of their providers. The original experiments on RAGTruth pool QA examples from the original train and test splits, so their cross-validation numbers cannot be compared directly with the official test scores in [Niu et al., Table 5](https://aclanthology.org/2024.acl-long.585.pdf).
