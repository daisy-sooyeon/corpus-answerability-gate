# Learning Whether the Corpus Can Answer

Code for **Learning Whether the Corpus Can Answer: Contrastive Pre-Retrieval Detection of Corpus-Unanswerable
Queries** (Sooyeon Kim, B.S. thesis, Department of Industrial Engineering, Seoul National University, 2027).

A lightweight gate estimates, before retrieval, whether the designated corpus contains the evidence needed to
answer a query. Two projection heads on top of a frozen encoder (mxbai-embed-large-v1) are trained with a
symmetric InfoNCE loss on generated answerable question–passage pairs plus a repulsion term that pushes generated
corpus-unanswerable questions away from the corpus passages. At inference, a query is scored by its maximum
cosine similarity to the cached projected passages; queries below a calibrated threshold (U80) are answered
"Unanswerable" without retrieval or generation.

## Repository layout

```
src/
  generate_questions.py     corpus-derived question generation (Section 4.1.2)
  contrastive.py            contrastive gate: training, calibration, test evaluation (Sections 3.2-3.3)
  oneclass.py               one-class baselines (Mahalanobis, class-conditional Mahalanobis, OCSVM, IForest, Deep SVDD)
  main.py                   downstream RAG: ungated / retrieval-score gate / contrastive gate (Section 4.2.2)
  closed_book_eval.py       closed-book answers (Appendix A.3)
  eval_sets.py              data splits, metrics, embedding cache
  data/                     benchmark loaders and corpus construction (800 answerable / 200 unanswerable)
  retrieval/                retrievers, gate wrapper, question-generation prompts, GMM summary prompt
  evaluation/               outcome categories (Correct / Over-refusal / Incorrect, Safe refusal / Parametric leak / Hallucination)
  models/                   vLLM / Hugging Face / API clients
scripts/
  01_generate_questions.sh  ...  08_label_audit.sh   end-to-end pipeline (see below)
  common.sh                 shared settings (selected configuration, model list)
  oneclass_grid.sh          one-class search space (Table A.5)
  analysis/                 table builders and evaluation scripts
  plots/                    Figure 4.1 and Figure 4.2
  data/fetch_bioasq_factoid.py
configs/inference_config.yaml   generation settings (temperature 0, max 256 new tokens)
checkpoints/                    trained gates (HotpotQA, MuSiQue, 2WikiMultiHopQA; train seeds 0-4)
paper_results/                  the numbers reported in the paper (CSV)
```

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

All experiments were run on one NVIDIA RTX 3090 (24 GB). LLMs: Qwen3-4B, Qwen3-8B, gemma-3-4b-it,
Llama-3.1-8B-Instruct (vLLM); question generation and GMM summaries: Qwen3-8B; label-audit judges:
Llama-3.1-8B-Instruct and gemma-2-9b-it. Gated models need a Hugging Face token (`HF_TOKEN`).

### Data

Benchmarks are downloaded by the loaders and are not redistributed here:
HotpotQA (distractor, validation; `hotpot_qa`), MuSiQue-Ans (validation; `bdsaglam/musique`),
2WikiMultiHopQA (`dev.json` from `voidful/2WikiMultihopQA`), and BioASQ-Factoid
(`legacy107/bioasq10b-factoid`, revision `7db3f2a3`; `python -m scripts.data.fetch_bioasq_factoid`).
Check each dataset's license and access terms before use (Section 5.2 of the thesis).

Each benchmark is sampled to 1,000 questions (seed 42); 200 become corpus-unanswerable by removing their
supporting passages. The target corpus is the set of gold supporting passages of the other 800.

The generated question caches (`results/dataset/qgen_*.json`) are not included; they are shared on request
where the source terms permit, or can be regenerated with `scripts/01_generate_questions.sh`.

## Reproducing the paper

Run the scripts from the repository root, in order. Every step skips outputs that already exist.

| Step | Script | Produces |
|---|---|---|
| Question generation | `scripts/01_generate_questions.sh` | `results/dataset/qgen_*.json` |
| Configuration selection (seed 0) | `scripts/02_select_configs.sh` | `results/contrastive_grid/val_f1_mean4.csv`, `results/baseline_grid_s0/selected.csv` |
| Gates with seeds 0-4, detection | `scripts/03_train_and_detect.sh` | Table 4.1, Table A.7, Section 4.2.4 |
| Downstream RAG at U80 | `scripts/04_downstream.sh` | Figure 4.1, Table 4.2 |
| Computational cost | `scripts/05_efficiency.sh` | Section 4.2.3, Table 4.3 |
| Ablations | `scripts/06_ablations.sh` | Table 4.4, Table 4.5, Figure 4.2 |
| Appendix | `scripts/07_appendix.sh` | Table A.1, Table A.2, Figure A.1 data |
| Label audit | `scripts/08_label_audit.sh` | Section 5.1 |

Selected configurations (one per method, shared across datasets):

| Method | Configuration |
|---|---|
| Contrastive gate | d = 128, tau = 0.1, 40 epochs, alpha = 2, delta = 0 (lr 1e-4, batch 256, 32 unanswerable questions per step) |
| K-means | generated-question space, r = 0.20 |
| GMM | generated-question space, spherical, summary centers, r = 0.20 |
| One-class | class-conditional Mahalanobis, r = 0.20, PCA 256 |

### Using the released checkpoints

```bash
mkdir -p results && ln -s ../checkpoints/contrastive_seeds results/contrastive_seeds
python -m src.main --dataset hotpotqa --model Qwen/Qwen3-8B --output_dir results/downstream/ours_u80 \
  --gate contrastive \
  --gate_ckpt results/contrastive_seeds/hotpotqa/infonce_d128_t0.1_e40_q_repel_a2m0_sp2024_ts0_origeval_v20/contrastive_hotpotqa \
  --gate_threshold 0.3514
```

U80 thresholds of the seed-0 gates: HotpotQA 0.3514, MuSiQue 0.2882, 2WikiMultiHopQA 0.2625.
The BioASQ-Factoid checkpoint is not released (Section 5.2).

## Protocol notes

* Thresholds are always chosen on the calibration split of the generated questions, never on test questions.
  Table 4.1 uses the calibration balanced-accuracy threshold; downstream experiments use U80, the smallest
  threshold with calibration unanswerable recall >= 80%. For the retrieval-score gate, which has no training
  split, all generated unsupported questions serve as calibration questions for U80.
* Downstream retrieval searches the union of all remaining passages (gold + bundled distractors). For a
  corpus-unanswerable query, passages matching its removed gold passages are masked (substring or > 30% word
  overlap). For corpus-answerable queries the gold passages are placed first in the top-5 context. The
  retrieval-score gate is scored on the gold-only pool without masking.
* Generation uses temperature 0. Results can still differ slightly between runs because of vLLM batching.
* The end-to-end runtime in Table 4.3 was measured on a GPU shared with another process and is reported only as
  relative change to ungated RAG within the same model and dataset.

## License

The code in this repository is released under the [MIT License](LICENSE). The license covers the code and the
released gate checkpoints only; the benchmark datasets and pretrained models keep their own licenses and terms
(see Section 5.2 of the thesis).

## Citation

If you use this code, please cite the thesis; the numbers in this repository follow it. A version of this work
is under review at ACL Rolling Review (October 2026).

```bibtex
@thesis{kim2027corpus,
  title  = {Learning Whether the Corpus Can Answer: Contrastive Pre-Retrieval Detection of Corpus-Unanswerable Queries},
  author = {Kim, Sooyeon},
  school = {Seoul National University},
  type   = {B.S. thesis},
  year   = {2027}
}

@misc{kim2026corpus,
  title  = {Learning Whether the Corpus Can Answer: Contrastive Pre-Retrieval Detection of Corpus-Unanswerable Queries},
  author = {Kim, Sooyeon and Kang, Pilsung},
  year   = {2026},
  note   = {Under review at ACL Rolling Review (October 2026)}
}
```
