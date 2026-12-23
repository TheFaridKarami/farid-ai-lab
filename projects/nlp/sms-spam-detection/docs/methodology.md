# SMS Spam Detection: Methodology

## 1. Objective

The objective of this project is to classify SMS messages into two categories:

- **Ham:** Legitimate messages.
- **Spam:** Unwanted or potentially fraudulent messages.

The project explores classical machine learning and deep learning approaches to evaluate their effectiveness in SMS spam classification.

The main objective is to identify spam messages while minimizing false positives, where legitimate messages are incorrectly classified as spam.

## 2. Dataset

The project uses the SMS Spam Collection dataset.

After removing duplicate messages, the dataset contains 5,169 unique messages:

| Class | Number of messages |
| --- | ---: |
| Ham | 4,516 |
| Spam | 653 |
| **Total** | **5,169** |

Spam represents approximately 12.6% of the dataset, making this an imbalanced binary classification problem.

## 3. Data Preparation

### Duplicate Removal

Duplicate messages were removed to reduce redundancy and prevent repeated samples from influencing model training and evaluation.

The resulting dataset was used for the subsequent splitting process.

### Train, Validation, and Test Splits

The dataset was divided into three subsets using stratified splitting with random seed 42.

| Split | Number of messages |
| --- | ---: |
| Training | 3,617 |
| Validation | 776 |
| Test | 776 |
| **Total** | **5,169** |

Stratification preserves approximately the same class proportions across the three subsets.

The intended roles of these subsets are:

- **Training:** Used to fit model parameters.
- **Validation:** Used for model selection and development decisions.
- **Test:** Used to assess performance on held-out data.

**Evaluation consideration:** Although the test set was initially designated for final evaluation, its results were also used to compare the reported models. Therefore, the reported test metrics should not be interpreted as a completely independent estimate of generalization performance.

### Text Processing

Text processing depends on the model architecture.

For classical machine learning, messages are converted into numerical feature representations using TF-IDF.

For the Transformer, Keras `TextVectorization` converts messages into integer sequences that can be processed by the neural network.

Vocabulary adaptation and text preprocessing are performed without using the test set.

## 4. Classical Machine Learning

Classical machine learning models provide a baseline for evaluating the deep learning approach.

The following classifiers were implemented:

- Logistic Regression
- Multinomial Naive Bayes
- Linear Support Vector Classification (LinearSVC)

Text features are extracted using:

- Bag of Words (BoW)
- Term Frequency–Inverse Document Frequency (TF-IDF)

LinearSVC was selected as the classical baseline based on validation performance.

## 5. Deep Learning

The project includes implementations of several neural network architectures:

- Simple Recurrent Neural Network (SimpleRNN)
- Long Short-Term Memory (LSTM)
- Gated Recurrent Unit (GRU)
- Custom Transformer

The Transformer was selected as the final deep learning model.

### Transformer Architecture and Pipeline

The classification pipeline consists of the following stages:

1. **Text Vectorization:** Keras `TextVectorization` converts input messages into integer sequences.
2. **Embedding and Sequence Processing:** The Transformer processes the numerical sequences to learn relationships between tokens.
3. **Classification:** The classification layer produces a score representing the model's prediction.
4. **Probability Estimation:** The model output is interpreted as a spam probability.
5. **Thresholding:** A classification threshold determines whether the message is classified as spam or ham.

The trained Transformer and its associated text vectorizer are saved separately and loaded together during inference.

## 6. Evaluation Metrics

The models are evaluated using accuracy, precision, recall, F1-score, and confusion matrices.

### Accuracy

Measures the proportion of all predictions that are correct.

\[
Accuracy = \frac{TP + TN}{TP + TN + FP + FN}
\]

### Precision

Measures how many messages predicted as spam are actually spam.

\[
Precision = \frac{TP}{TP + FP}
\]

High spam precision helps reduce legitimate messages incorrectly classified as spam.

### Recall

Measures how many actual spam messages are correctly identified.

\[
Recall = \frac{TP}{TP + FN}
\]

High spam recall helps reduce the number of spam messages that pass undetected.

### F1-score

The harmonic mean of precision and recall.

\[
F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}
\]

It provides a single measure that balances both metrics.

### Confusion Matrix

The confusion matrix presents the counts of correct and incorrect predictions for each class.

Because the dataset is imbalanced, accuracy alone is insufficient for assessing model performance.

## 7. Results

The following results were obtained on the held-out test set containing 776 messages.

### LinearSVC

| Metric | Score |
| --- | ---: |
| Accuracy | 97.81% |
| Precision | 95.51% |
| Recall | 86.73% |
| F1-score | 90.91% |

Confusion matrix:

| Actual / Predicted | Ham | Spam |
| --- | ---: | ---: |
| Ham | 674 | 4 |
| Spam | 13 | 85 |

### Transformer

| Metric | Score |
| --- | ---: |
| Accuracy | 98.84% |
| Precision | 97.85% |
| Recall | 92.86% |
| F1-score | 95.29% |

Confusion matrix:

| Actual / Predicted | Ham | Spam |
| --- | ---: | ---: |
| Ham | 676 | 2 |
| Spam | 7 | 91 |

### Model Comparison

The Transformer achieved a higher F1-score than LinearSVC on the test set.

It also produced fewer false positives and false negatives:

| Error Type | LinearSVC | Transformer |
| --- | ---: | ---: |
| False Positives | 4 | 2 |
| False Negatives | 13 | 7 |

These results indicate that the Transformer performed better than the classical baseline in this evaluation.

However, because the test results were used during model comparison, further evaluation on an independent dataset is necessary to establish generalization performance more reliably.

## 8. Inference

The inference pipeline loads the saved Transformer and its associated `TextVectorization` model.

For a new SMS message, the pipeline:

1. Converts the input text into a numerical sequence.
2. Passes the sequence to the trained Transformer.
3. Obtains a spam probability.
4. Applies the classification threshold.
5. Returns the predicted class (`spam` or `ham`) and its associated confidence score.

The separation of training and inference allows the trained model to be reused without repeating the training process.

The inference functionality is exposed through both a command-line interface and a FastAPI REST API.

## 9. Limitations

- The dataset is relatively small and primarily contains English SMS messages.
- The class distribution is imbalanced.
- Real-world spam patterns may differ from those represented in the dataset.
- Performance on the test set may not generalize to every deployment environment.
- The default classification threshold may not be optimal for all applications.
- Test-set involvement in model comparison limits the independence of the reported evaluation.

## 10. Future Work

Potential improvements include:

- Evaluating the model on newer and independent SMS datasets.
- Investigating classification thresholds based on application requirements.
- Performing more detailed error analysis, particularly on false positives and false negatives.
- Comparing additional model architectures under consistent experimental conditions.
- Evaluating robustness against variations in spelling, abbreviations, and previously unseen vocabulary.
- Improving API monitoring and production reliability.

## 11. Conclusion

This project demonstrates an end-to-end SMS spam classification workflow, covering data preparation, classical machine learning baselines, neural network architectures, Transformer-based classification, and reusable inference.

On the reported test set, the Transformer outperformed the LinearSVC baseline across all four reported metrics.

The results demonstrate the potential of Transformer-based architectures for SMS spam classification while highlighting the importance of independent evaluation when assessing real-world generalization.