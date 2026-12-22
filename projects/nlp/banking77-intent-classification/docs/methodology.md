# Methodology

## 1. Task Definition

This project addresses supervised, single-label, multi-class text classification.

Given a banking customer message, the model predicts one of 77 possible intent labels.

For an input message \(x\), the classifier produces a score for each class \(c\), where \(c \in \{1, \ldots, 77\}\). The predicted class is the one with the highest score:

\[
\hat{y} = \arg\max_{c \in \{1,\ldots,77\}} s_c(x)
\]

For the deployed DistilBERT model, the output logits are converted into softmax scores. The class with the highest softmax score is returned as the predicted intent.

## 2. Dataset and Local Data Contract

The project stores its local CSV files in `data/raw/`:

- `train.csv`
- `test.csv`

The data loader expects two columns:

| Column | Description |
| --- | --- |
| `text` | Banking customer message |
| `label` | Corresponding intent category |

The audited local dataset contains:

- 10,003 training examples.
- 3,080 test examples.
- 77 intent categories.
- 40 test examples per category.

The audit found no missing values or duplicate rows in these local files.

### Data Preparation

The project's data utilities implement the following operations:

- Text whitespace trimming.
- Duplicate-row removal when the relevant preparation function is used.
- Validation of required columns.
- Validation of missing and empty values.
- Stratified train/validation splitting.

Intermediate data representations are generally created in memory. The current implementation does not persist every preprocessing stage as separate CSV files in `data/processed/`.

### Vocabulary and Tokenization

Vocabulary construction and tokenization depend on the model architecture:

- **Classical machine learning:** BoW and TF-IDF vectorizers learn their vocabulary and statistical weights from training messages.
- **Neural sequence models:** Their text representations use vocabulary information derived from training messages.
- **From-scratch Transformer:** Keras `TextVectorization` is adapted using training messages only.
- **DistilBERT:** The pretrained Hugging Face tokenizer converts input messages into token IDs and attention masks.

Fitting vocabulary-based transformations on training data only helps prevent information leakage from validation data.

## 3. Experiment Tracks

### 3.1 Classical Machine Learning

The project explores two sparse text representations.

**Bag-of-Words (BoW)**

Represents text using token or n-gram occurrence counts.

**Term Frequency-Inverse Document Frequency (TF-IDF)**

Assigns weights to tokens based on their frequency within a document and their distribution across the document collection.

The evaluated classifiers are:

- Logistic Regression
- Linear Support Vector Classifier (Linear SVC)
- Multinomial Naive Bayes
- Complement Naive Bayes
- SGD Classifier

The training workflow fits the vectorizer on training messages and uses the fitted vectorizer to transform validation messages.

### 3.2 Neural Sequence Models

The project implements four neural approaches:

1. EmbeddingBag MLP
2. Vanilla RNN
3. Long Short-Term Memory (LSTM)
4. Gated Recurrent Unit (GRU)

The neural experiment reports include model parameter counts, training time, best epoch, validation loss, validation accuracy, macro-F1, and weighted-F1.

The recorded neural comparison ranks models using validation macro-F1.

### 3.3 Transformer Built from Scratch

A separate PyTorch Transformer classifier is implemented in:

- `src/models/transformer.py`
- `src/training/trainer_transformer.py`

Its text vocabulary is created using Keras `TextVectorization`, which is adapted on training messages only.

The training script supports optional test-set evaluation through the `--evaluate-test` argument.

The saved file `artifacts/transformer/metrics.json` currently records validation metrics only:

| Metric | Validation |
| --- | ---: |
| Accuracy | 0.8705 |
| Macro-F1 | 0.8697 |

These results belong exclusively to the from-scratch Transformer experiment. They must not be attributed to the fine-tuned DistilBERT model.

### 3.4 Fine-Tuned DistilBERT

The strongest recorded experiment fine-tunes the pretrained model:

`distilbert/distilbert-base-uncased`

The model is adapted for the 77-class banking intent classification task.

The result artifact reports approximately 67 million parameters and a recorded training runtime of 148.9 seconds.

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 0.9170 | 0.9205 |
| Macro-F1 | 0.9183 | 0.9203 |

**Source:** `artifacts/transformer/distilbert_banking77_results.json`

The best checkpoint path recorded in the results JSON points to a training checkpoint directory.

The inference service loads the saved model from:

```text
artifacts/transformer/
└── distilbert-banking77-best-colab/
    └── distilbert-banking77-best/
```

These are distinct artifact locations and should not be treated as interchangeable.

## 4. Evaluation Metrics

The project uses accuracy, precision, recall, macro-F1, and weighted-F1 to evaluate classification performance.

### 4.1 Accuracy

Accuracy measures the proportion of correctly classified examples:

\[
\text{Accuracy} =
\frac{\text{Number of correct predictions}}
{\text{Total number of predictions}}
\]

Although intuitive, accuracy does not show how performance varies across individual classes.

### 4.2 Precision

Precision measures the proportion of positive predictions for a class that are correct:

\[
\text{Precision} = \frac{TP}{TP+FP}
\]

Where:

- \(TP\): True Positives
- \(FP\): False Positives

### 4.3 Recall

Recall measures the proportion of actual positive examples for a class that the model correctly identifies:

\[
\text{Recall} = \frac{TP}{TP+FN}
\]

Where \(FN\) represents False Negatives.

### 4.4 F1-Score

The F1-score is the harmonic mean of precision and recall:

\[
F1 = 2 \cdot
\frac{\text{Precision}\cdot\text{Recall}}
{\text{Precision}+\text{Recall}}
\]

It balances precision and recall into a single metric.

### 4.5 Macro-F1

Macro-F1 calculates the F1-score independently for each class and then takes the unweighted average:

\[
\text{Macro-F1} =
\frac{1}{K}\sum_{k=1}^{K}F1_k
\]

Where \(K=77\) represents the number of intent categories.

Each class contributes equally, regardless of how many examples it contains.

### 4.6 Weighted-F1

Weighted-F1 calculates the per-class F1-scores and averages them using each class's support as its weight.

Unlike macro-F1, classes with more examples contribute more heavily to the final score.

Macro-F1 is particularly useful when evaluating performance across multiple intent categories because it prevents larger classes from dominating the overall metric.

## 5. Interpretation and Comparison Rules

The saved validation comparison ranks DistilBERT above the four neural baselines in validation accuracy and macro-F1.

The separate neural comparison file records a different experiment run, with its own parameter counts and evaluation results. These files represent distinct experiment records and should not be merged without reconciling their configurations and data splits.

The test metrics in the DistilBERT results file represent its recorded held-out test performance.

The validation set should guide model selection and hyperparameter decisions. The test set should be reserved for final evaluation rather than repeatedly used to select models or tune configurations.

Training time, model size, and predictive performance should also be interpreted as separate measurements. A model with higher accuracy is not necessarily the most efficient choice for deployment.

## 6. Reproducibility Caveats

Several limitations should be considered when reproducing the experiments:

- The repository does not contain a complete dependency lockfile covering every experiment track.
- Recorded training times depend on hardware, software versions, and the execution environment.
- The project contains multiple experiment tracks and artifacts. Every reported metric should be associated with its exact model and result file.
- The audit did not establish a unified experiment registry.
- There is no single end-to-end command that reproduces every reported experiment.
- Different experiment records contain different configurations and parameter counts.

Consequently, the saved artifacts provide evidence of the recorded experimental results, but exact reproduction requires identifying the corresponding configuration, dependencies, data split, and execution environment.
