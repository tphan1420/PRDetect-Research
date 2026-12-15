# PRDetect Research

A research extension of [PRDetect](https://aclanthology.org/2025.findings-naacl.464/) for detecting AI-generated text under domain shift and text perturbations. The main model in this repository is **V5 Full (`edge_twenty`)**. This is a follow-up research repository; the [original PRDetect implementation](https://github.com/thulx18/PRDetect) is maintained separately.

## Model

V5 uses frozen RoBERTa features and a spaCy dependency graph. Its two components share one graph backbone:

- **RGM (Robust Graph Modeling):** A two-layer relational GCN over directed token-to-head dependency edges. The `edge_twenty` recipe uses 0.20 edge dropout during training. RGM produces node states `hL` and a document logit `zL`.
- **AFH (Aligned Feature Head):** Uses word-aligned RoBERTa features together with the frozen RGM node states `hL` to produce a second document logit `zA`. AFH is not an independent backbone.

V5 Full predicts *Human* if `min(zL, zA) >= 0` and *AI-generated* otherwise. It uses neither text repair nor an ensemble across seeds.

Training has two stages on clean HC3: train RGM and select its **Raw + robust** checkpoint, then freeze RGM and train AFH. Checkpoint selection uses clean validation and two synthetic Repeat-25% validation sets, not the test sets.

| Reported model | Definition |
| --- | --- |
| **PRDetect (retrained)** | The original GCN baseline retrained by this project. |
| **+ RGM** | The only model ablation. It uses the same RGM checkpoint as V5 Full but predicts from `zL` alone, without AFH or fusion. |
| **V5 Full** | RGM + AFH with minimum-logit fusion. |

The difference between **+ RGM** and **V5 Full** measures the effect of adding AFH **and** the fusion rule together. It does not isolate the effect of edge dropout. See the [architecture notes](docs/V5_Full_KienTruc.md) and [model implementation](prdetect_v5/models.py).

## Main results

Accuracy in percent, reported as mean ± sample standard deviation over seeds **2020, 2022, 2024, 2025, and 2026**. All three models are trained on HC3. Conditions are averaged within each seed before aggregating across seeds.

| Benchmark | PRDetect (retrained) | + RGM | V5 Full |
| --- | ---: | ---: | ---: |
| Table 2 — HC3, clean and synonym replacement | 98.44 ± 0.48 | 98.59 ± 0.24 | **98.67 ± 0.26** |
| Table 3 — HC3 → GPT-3.5-Mixed, clean and synonym replacement | 68.58 ± 1.03 | 71.99 ± 3.49 | **80.93 ± 3.21** |
| Table 4 — HC3, four structural perturbations | 82.42 ± 1.48 | 90.96 ± 1.51 | **91.02 ± 1.46** |

Tables 2 and 3 average the clean condition and synonym replacement at 5%, 10%, 20%, and 30%. The Table 4 mean covers Insert, Repeat, Replace, and Delete at 25%; it excludes clean HC3.

V5 Full shows its largest gain over **+ RGM** on the cross-domain benchmark. On structural perturbations, **+ RGM** already accounts for most of the gain over the retrained baseline. These are descriptive results on the evaluated splits, not a significance test or a comparison against the paper's published scores. The configuration was chosen after reviewing benchmark results, so an independent holdout is needed to confirm generalization.

See the [full report](result/v5/edge_twenty/reports/TongHop_KetQua_V5_HienTai.md), [per-condition scores](result/v5/edge_twenty/reports/results_by_seed.csv), and [per-seed table averages](result/v5/edge_twenty/reports/table_average_by_seed.csv).

## Run V5

From the repository root, use an environment with PyTorch installed for your hardware. A CUDA GPU is recommended for training and full evaluation.

```bash
python -m pip install -r requirements-v3-eval.txt torch-geometric pandas
python -m spacy download en_core_web_sm
python -m prdetect_v5 --help
```

The pipeline uses the [benchmark splits](data/README.md) in the repository and the RoBERTa revision pinned in [config.py](prdetect_v5/config.py). The encoder is downloaded on first use unless it is already cached.

### Train on HC3

```bash
python -m prdetect_v5 train --train-domain hc3 --output output/v5/train --cache output/v5/train_cache
```

Use an empty or new output directory. Training saves both the RGM and AFH checkpoints there.

### Evaluate the trained model

Pass the training output directory to both checkpoint arguments. The evaluator loads the matching RGM and AFH for each seed.

```bash
python -m prdetect_v5 evaluate --legacy-input output/v5/train --head-input output/v5/train --output output/v5/eval --cache output/v5/eval_cache --reference prdetect_v5/prdetect_reference.json
```

The optional `--reference` adds saved per-seed accuracy for PRDetect (retrained) after checking the dataset hashes. The evaluator reports predictions, accuracy, AUROC, F1 for the Human class, and recall for both classes. It processes one test source at a time and removes temporary graphs between sources. If you already have local checkpoints, see the [V5 guide](prdetect_v5/README.md) for loading them.

### Kaggle notebooks

| Notebook | Purpose |
| --- | --- |
| [14 — V5 edge_twenty](notebooks/kaggle/v5/14_v5_edge_twenty_main.ipynb) | Train or evaluate the main configuration. |
| [16A — cross-domain and length-matched](notebooks/kaggle/v5/16a_v5_gpt35_transfer_length_matched.ipynb) | Evaluate HC3-trained checkpoints on GPT-3.5-Mixed and length-matched subsets. |
| [16B — RAID subsets and short text](notebooks/kaggle/v5/16b_v5_raid_short_text.ipynb) | Evaluate HC3-trained checkpoints on selected RAID subsets and short GPT-3.5-Mixed texts. |

Notebooks 16A and 16B are evaluation-only and use the same separately supplied `v5_notebook16_input.zip`. Neither notebook requires GPT-trained V5 weights or output from the other notebook.

## Repository guide

| Location | Contents |
| --- | --- |
| [`prdetect_v5/`](prdetect_v5/) | V5 training, evaluation, graph construction, and checkpoint loading. |
| [`model/`](model/) | The shared RGCN backbone and baseline model implementations. |
| [`notebooks/kaggle/v5/`](notebooks/kaggle/v5/) | Kaggle workflows and notes on checkpoint provenance. |
| [`result/`](result/README.md) | Main reports, score tables, and checkpoint provenance. Large Zips and raw outputs are kept outside Git. |
| [`docs/`](docs/) | Architecture notes and [research history](docs/PRDetect_TongHop_NenTang_Va_LichSu.md), including retired experiments. |
| [`tests/`](tests/) | Model, checkpoint, and benchmark contract checks. |

## Citation

If you use the original PRDetect method or benchmarks, cite Xiang Li, Zhiyi Yin, Hexiang Tan, Shaoling Jing, Du Su, Yi Cheng, Huawei Shen, and Fei Sun. 2025. [*PRDetect: Perturbation-Robust LLM-generated Text Detection Based on Syntax Tree*](https://aclanthology.org/2025.findings-naacl.464/). Findings of ACL: NAACL 2025, pages 8305–8316. DOI: `10.18653/v1/2025.findings-naacl.464`.
