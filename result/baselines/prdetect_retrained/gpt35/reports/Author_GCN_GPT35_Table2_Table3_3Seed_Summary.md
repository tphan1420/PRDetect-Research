# Author GCN train GPT-3.5: tổng hợp Table 2 và Table 3 theo seed

## Phạm vi

- Model: GCN2 của tác giả, train trên **GPT-3.5 Mixed**, batch size 1, threshold cố định 0.5.
- Seed: **2022, 2024, 2026**. Mỗi condition có 1,000 mẫu.
- **Table 2**: đánh giá in-domain trên GPT-3.5 Mixed và lexical synonym noise.
- **Table 3**: đánh giá chuyển miền GPT-3.5 Mixed → HC3 và lexical synonym noise.
- F1 Human là F1 của nhãn human; Recall AI/Human lần lượt là recall của nhãn AI/human.

## Table 2 — GPT-3.5 Mixed lexical synonym noise

| Condition | Seed | Accuracy | AUC | F1 Human | Recall AI | Recall Human |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 2022 | 96.90% | 99.62% | 96.93% | 95.80% | 98.00% |
| Original | 2024 | 96.40% | 99.64% | 96.44% | 95.20% | 97.60% |
| Original | 2026 | 96.60% | 99.62% | 96.64% | 95.40% | 97.80% |
| Synonym 5% | 2022 | 96.30% | 99.59% | 96.35% | 94.80% | 97.80% |
| Synonym 5% | 2024 | 96.20% | 99.61% | 96.25% | 95.00% | 97.40% |
| Synonym 5% | 2026 | 96.50% | 99.58% | 96.53% | 95.60% | 97.40% |
| Synonym 10% | 2022 | 96.40% | 99.58% | 96.45% | 95.00% | 97.80% |
| Synonym 10% | 2024 | 96.30% | 99.61% | 96.34% | 95.20% | 97.40% |
| Synonym 10% | 2026 | 96.50% | 99.57% | 96.53% | 95.60% | 97.40% |
| Synonym 20% | 2022 | 96.50% | 99.57% | 96.55% | 95.00% | 98.00% |
| Synonym 20% | 2024 | 96.20% | 99.58% | 96.25% | 95.00% | 97.40% |
| Synonym 20% | 2026 | 96.70% | 99.55% | 96.74% | 95.60% | 97.80% |
| Synonym 30% | 2022 | 96.40% | 99.55% | 96.46% | 94.80% | 98.00% |
| Synonym 30% | 2024 | 96.20% | 99.56% | 96.25% | 95.00% | 97.40% |
| Synonym 30% | 2026 | 96.60% | 99.54% | 96.63% | 95.60% | 97.60% |

## Table 3 — GPT-3.5 Mixed → HC3 lexical synonym noise

| Condition | Seed | Accuracy | AUC | F1 Human | Recall AI | Recall Human |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 2022 | 87.90% | 94.20% | 88.20% | 86.44% | 89.33% |
| Original | 2024 | 87.80% | 94.09% | 88.02% | 87.04% | 88.54% |
| Original | 2026 | 87.30% | 93.82% | 87.56% | 86.23% | 88.34% |
| Synonym 5% | 2022 | 87.80% | 94.23% | 88.13% | 86.03% | 89.53% |
| Synonym 5% | 2024 | 87.50% | 94.19% | 87.78% | 86.23% | 88.74% |
| Synonym 5% | 2026 | 87.40% | 93.89% | 87.70% | 86.03% | 88.74% |
| Synonym 10% | 2022 | 87.50% | 94.03% | 87.90% | 85.22% | 89.72% |
| Synonym 10% | 2024 | 87.50% | 94.01% | 87.78% | 86.23% | 88.74% |
| Synonym 10% | 2026 | 87.10% | 93.68% | 87.44% | 85.43% | 88.74% |
| Synonym 20% | 2022 | 87.50% | 93.95% | 87.97% | 84.62% | 90.32% |
| Synonym 20% | 2024 | 87.00% | 94.01% | 87.35% | 85.22% | 88.74% |
| Synonym 20% | 2026 | 86.60% | 93.59% | 87.04% | 84.21% | 88.93% |
| Synonym 30% | 2022 | 87.40% | 93.75% | 87.91% | 84.21% | 90.51% |
| Synonym 30% | 2024 | 86.80% | 93.89% | 87.31% | 83.81% | 89.72% |
| Synonym 30% | 2026 | 86.80% | 93.44% | 87.36% | 83.40% | 90.12% |

## Nguồn dữ liệu

- Table 2 và các mức lexical noise của Table 3: [author_gcn_gpt35_table2_table3_results.zip](../runs/author_gcn_gpt35_table2_table3_results.zip), tệp `results/per_seed_metrics.csv`.
- Table 3 Original được kiểm tra chéo từ ba artifact: [seed 2022](../runs/author_gcn_gpt35_to_hc3_0pct_seed2022.zip), [seed 2024](../runs/author_gcn_gpt35_to_hc3_0pct_seed2024.zip), [seed 2026](../runs/author_gcn_gpt35_to_hc3_0pct_seed2026.zip).

## Tổng hợp thống kê (3 seed)

Các giá trị dưới đây là **mean ± sample standard deviation** của seed 2022, 2024 và 2026 (`n = 3`).

### Table 2 — GPT-3.5 Mixed lexical synonym noise

| Condition | Accuracy | AUC | F1 Human | Recall AI | Recall Human |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 96.63% ± 0.25% | 99.63% ± 0.01% | 96.67% ± 0.25% | 95.47% ± 0.31% | 97.80% ± 0.20% |
| Synonym 5% | 96.33% ± 0.15% | 99.59% ± 0.02% | 96.38% ± 0.14% | 95.13% ± 0.42% | 97.53% ± 0.23% |
| Synonym 10% | 96.40% ± 0.10% | 99.59% ± 0.02% | 96.44% ± 0.10% | 95.27% ± 0.31% | 97.53% ± 0.23% |
| Synonym 20% | 96.47% ± 0.25% | 99.57% ± 0.02% | 96.51% ± 0.25% | 95.20% ± 0.35% | 97.73% ± 0.31% |
| Synonym 30% | 96.40% ± 0.20% | 99.55% ± 0.01% | 96.45% ± 0.19% | 95.13% ± 0.42% | 97.67% ± 0.31% |

### Table 3 — GPT-3.5 Mixed → HC3 lexical synonym noise

| Condition | Accuracy | AUC | F1 Human | Recall AI | Recall Human |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 87.67% ± 0.32% | 94.04% ± 0.19% | 87.92% ± 0.33% | 86.57% ± 0.42% | 88.74% ± 0.52% |
| Synonym 5% | 87.57% ± 0.21% | 94.11% ± 0.19% | 87.87% ± 0.23% | 86.10% ± 0.12% | 89.00% ± 0.46% |
| Synonym 10% | 87.37% ± 0.23% | 93.91% ± 0.20% | 87.71% ± 0.24% | 85.63% ± 0.54% | 89.06% ± 0.57% |
| Synonym 20% | 87.03% ± 0.45% | 93.85% ± 0.23% | 87.45% ± 0.47% | 84.68% ± 0.51% | 89.33% ± 0.86% |
| Synonym 30% | 87.00% ± 0.35% | 93.69% ± 0.23% | 87.52% ± 0.33% | 83.81% ± 0.40% | 90.12% ± 0.40% |
