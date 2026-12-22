# Experiment Results

This document summarizes the evaluation metrics recorded in the project's experiment artifacts.

Results from different files and experiment runs are reported separately because their configurations, parameter counts, and recorded metrics are not identical.

## 1. DistilBERT: Held-Out Test Evaluation

**Source:** `artifacts/transformer/distilbert_banking77_results.json`

| Metric | Validation | Test |
| --- | ---: | ---: |
| Accuracy | 0.9170 | **0.9205** |
| Macro-F1 | 0.9183 | **0.9203** |

**Model identifier:** `distilbert/distilbert-base-uncased`<br>
**Reported parameter count:** 67 million<br>
**Recorded training time:** 148.9 seconds

The model achieved 92.05% test accuracy and a 92.03% test macro-F1 score on the held-out test set.

## 2. Validation Model Comparison

**Source:** `reports/model_comparison/validation_model_comparison.csv`

| Model | Parameters | Training Time (s) | Validation Accuracy | Validation Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| DistilBERT | 67,000,000 | 148.9 | **0.9170** | **0.9183** |
| EmbeddingBag MLP | 323,789 | 14.3 | 0.8720 | 0.8718 |
| GRU | 515,277 | 14.5 | 0.8610 | 0.8597 |
| LSTM | 581,325 | 18.5 | 0.8510 | 0.8512 |
| RNN | 383,181 | 18.3 | 0.8060 | 0.8036 |

These results represent validation performance, not test performance.

Within this comparison, DistilBERT achieved the highest validation accuracy and macro-F1. The smaller neural models had fewer parameters and shorter recorded training times, but lower validation scores.

## 3. Separate Neural Experiment Comparison

**Source:** `reports/neural/neural_model_comparison.csv`

| Model | Parameters | Best Epoch | Epochs Completed | Training Time (s) | Validation Accuracy | Validation Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EmbeddingBag MLP | 309,197 | 22 | 27 | 15.7 | **0.8590** | **0.8592** |
| GRU | 797,133 | 8 | 13 | 22.0 | 0.8450 | 0.8466 |
| LSTM | 961,997 | 7 | 12 | 21.0 | 0.8260 | 0.8263 |
| RNN | 467,405 | 10 | 15 | 25.1 | 0.7945 | 0.8015 |

This table represents a separate set of neural experiments.

Its parameter counts and evaluation metrics differ from those in the combined validation comparison. These records should not be merged or treated as measurements from identical model configurations.

## 4. From-Scratch Transformer

**Source:** `artifacts/transformer/metrics.json`

| Metric | Validation |
| --- | ---: |
| Accuracy | 0.8705 |
| Macro-F1 | 0.8697 |
| Weighted-F1 | 0.8710 |

The saved metrics file contains validation results only. No test performance should be inferred from these values.

## 5. Interpretation

DistilBERT achieved the strongest recorded validation and test results among the listed experiments.

The smaller neural architectures trained faster in the recorded runs, although their validation scores were lower. This demonstrates a trade-off between model complexity, predictive performance, and training cost.

Smaller models may still be useful when computational resources, memory requirements, or deployment constraints are important. However, training time alone is insufficient to determine deployment efficiency. Inference latency, memory consumption, hardware requirements, and operational costs should also be evaluated.

**Important considerations:**

- Validation and test metrics represent different evaluation stages and must not be interchanged.
- The two neural comparison tables represent distinct experiment records.
- Training times are environment-specific measurements, not guaranteed performance benchmarks.
- The reported results do not establish which model has the lowest inference latency or deployment cost.
- Macro-F1 is particularly useful for evaluating classification performance across multiple classes because it gives each class equal weight.

Overall, DistilBERT provides the strongest recorded predictive performance in this project, while the smaller neural architectures offer alternative approaches with lower model complexity.
