# Data

## Dataset

This project uses BANKING77, a banking customer-service intent-classification dataset containing 77 intent categories.

Each record consists of a customer message and its corresponding intent label.

## Expected Directory Structure

```text
data/
├── raw/
│   ├── train.csv
│   └── test.csv
└── processed/
```

The project expects the following CSV files:

- `data/raw/train.csv`
- `data/raw/test.csv`

Each CSV file must contain these two columns:

| Column | Description |
|---|---|
| `text` | Customer message |
| `label` | One of the 77 intent categories |

The data loader reads these files from `data/raw/`.

## Audited Local Dataset Snapshot

The local dataset files were audited with the following results:

| Split | Number of examples |
|---|---:|
| Training | 10,003 |
| Test | 3,080 |
| Total | 13,083 |

Additional findings:

- Number of intent categories: 77.
- Test examples per intent: 40.
- Missing values: 0.
- Duplicate rows: 0.

These statistics describe the local CSV snapshot that was audited. They are not a guarantee that every future copy or version of the dataset will be identical.

## Preprocessing Pipeline

The project implements data preparation utilities that perform the following operations:

1. **Loading:** Read the training and test CSV files.
2. **Text normalization:** Remove leading and trailing whitespace from customer messages.
3. **Duplicate removal:** Remove duplicate rows when the corresponding preparation function is used.
4. **Validation:** Check the expected columns and identify missing or empty text and label values.
5. **Data splitting:** Create stratified training and validation subsets from the original training data.

The test dataset remains separate from the training and validation workflow.

### Model-Specific Feature Extraction and Tokenization

After general data preparation, each modeling workflow applies its own representation strategy:

- **Classical Machine Learning:** Bag-of-Words and TF-IDF convert text into numerical feature vectors.
- **Neural Models:** Text is converted into numerical sequences or representations using the corresponding vocabulary and embedding approach.
- **Transformer from Scratch:** Keras `TextVectorization` builds its vocabulary using training messages only and converts text into token IDs.
- **DistilBERT:** The pretrained DistilBERT tokenizer converts customer messages into token IDs and attention masks suitable for the model.

For vocabulary-based workflows, vocabulary adaptation is performed using training data only to avoid information leakage from validation or test data.

## Processed Data Storage

The `data/processed/` directory is reserved for processed dataset artifacts.

**The current project does not persist intermediate processed datasets as CSV files in this directory.**

Instead, data preparation, feature extraction, and tokenization are performed programmatically. The resulting DataFrames, feature representations, and tokenized inputs are created in memory when required by each modeling workflow.

Therefore, an empty `data/processed/` directory is expected and does not indicate a missing preprocessing step.

## Data Handling and Redistribution

Do not commit private customer information or datasets that you do not have permission to redistribute.

Before publishing or redistributing BANKING77 dataset files, review the original dataset's license, attribution requirements, and distribution terms.

The project audit did not establish a project-level license or independently verify redistribution permissions.