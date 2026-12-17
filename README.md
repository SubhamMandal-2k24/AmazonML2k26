# Business Entity Resolution at Scale

> Finding the same business across three large, noisy data sources.
> Designed and built by me as part of our team entry for the **Amazon ML Challenge 2026**, a 72-hour hackathon hosted on Unstop.

**Leaderboard score: 0.825336 (macro F0.5)** · **1,732,544 test businesses** · **Python, LightGBM, RapidFuzz**

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Solution Overview](#2-solution-overview)
3. [Approach in Detail](#3-approach-in-detail)
4. [Engineering Challenges](#4-engineering-challenges)
5. [Results](#5-results)
6. [Getting Started](#6-getting-started)
7. [Project Structure](#7-project-structure)
8. [Future Work](#8-future-work)

---

## 1. Problem Statement

### 1.1 Background

Business data usually comes from several independent sources. The same company can be recorded differently in each one: abbreviated legal suffixes (`Pvt Ltd` and `Private Limited`), shortened address words (`Rd` and `Road`), changed word order, missing details or spelling mistakes. There is no shared ID to join on.

**Entity resolution** is the task of working out which of these records refer to the same real-world business.

### 1.2 Objective

Given three data sources, find **for every business in Source 1 all the records in Source 2 and Source 3 that refer to the same business**. A business may have one match, several matches or none.

### 1.3 Data

All files are tab-separated, and each record has four fields.

| Field | Description |
|---|---|
| `entity_id` | Unique identifier of the record |
| `business_name` | Name of the business |
| `business_address` | Address as a single text field |
| `country` | Country of the business |

| Training file | Approximate rows |
|---|---|
| Source 1 | 2.2 million |
| Source 2 | 5 million |
| Source 3 | 5.3 million |
| Ground truth | Correct matches for Source 1 businesses |

The task covers the **US, India and France**. The training data is labelled **US and India only**, so the solution also has to cope with a country it was not trained on.

### 1.4 Expected Output

| File | Columns | Purpose |
|---|---|---|
| `matching_results.tsv` | `source1_entity_id`, `matched_entity_ids` | Final predicted matches |
| `candidate_pairs.tsv` | `source1_entity_id`, `candidate_entity_ids` | Records that were compared |

Every Source 1 business needs a row. Multiple IDs are comma-separated, and the field is left empty when there is no match.

### 1.5 Evaluation Metric

Submissions are scored using **macro F0.5**, calculated per Source 1 business and then averaged.

```
F0.5 = (1.25 × Precision × Recall) / (0.25 × Precision + Recall)
```

F0.5 gives precision more weight than recall:

| Precision | Recall | F0.5 |
|---|---|---|
| 1.0 | 0.5 | 0.833 |
| 0.5 | 1.0 | 0.556 |

A wrong link therefore costs much more than a missed one. For a business with no true match, predicting nothing scores **1** and predicting any match scores **0**.

### 1.6 Constraints

- No external data, APIs or geocoding services
- Model licensed under MIT or Apache 2.0, with at most 8 billion parameters
- Candidate generation must scale, without comparing every pair
- A maximum of 5 submissions per day

---

## 2. Solution Overview

Comparing every Source 1 business with every record in the other sources would mean trillions of comparisons. I solved this in two stages:

1. **Blocking:** quickly narrow millions of records down to a few likely candidates.
2. **Matching:** study only those candidates with a machine learning classifier.

With at most 6 candidates per source, each business needs **no more than 12 detailed comparisons**.

```mermaid
flowchart TD
    A[Source 1, 2 and 3 records] --> B[Text normalization]
    B --> C[Blocking with an inverted index]
    C --> D[Candidate pairs]
    D --> E[11 similarity features]
    E --> F[LightGBM classifier]
    F --> G{Probability above threshold?}
    G -- Yes --> H[Match]
    G -- No --> I[Rejected]
```

---

## 3. Approach in Detail

### 3.1 Text Normalization

Cleaning removes surface differences before records are compared.

| Step | Example |
|---|---|
| Lowercase and remove punctuation | `M.G. Road,` → `m g road` |
| Expand legal suffixes | `Pvt. Ltd.` → `private limited` |
| Expand address abbreviations | `12, Park Rd` → `12 park road` |
| Handle French terms | `SARL` → `limited liability company` |

Numbers such as street numbers and PIN or ZIP codes are also extracted from the raw address. All rules are static, with no external lookups.

### 3.2 Blocking

I built an **inverted index** that maps each token to the records containing it, separately for each country.

| Step | Setting |
|---|---|
| Ignore tokens that are too common | Found in more than 800 records |
| Search using only the rarest tokens | 7 per business |
| Rank candidates | Jaccard similarity of token sets |
| Discard weak candidates | Similarity below 0.13 |
| Keep the best candidates | 6 per source |

Rare tokens such as unusual words and PIN codes narrow the search far better than words like `private` or `road`.

### 3.3 Feature Engineering

Each candidate pair is converted into 11 numeric features.

| Feature | What it measures |
|---|---|
| `name_char_ratio` | Character-level similarity of names |
| `name_token_jaccard` | Shared words in names |
| `name_first_token_match` | Whether the first words match |
| `name_len_diff` | Difference in name length |
| `name_exact_match` | Whether the cleaned names are identical |
| `addr_char_ratio` | Character-level similarity of addresses |
| `addr_token_jaccard` | Shared words in addresses |
| `addr_digit_jaccard` | Shared numbers in addresses |
| `addr_len_diff` | Difference in address length |
| `country_match` | Whether the countries match |
| `combined_token_jaccard` | Shared words across name and address |

### 3.4 Classification

A **LightGBM** binary classifier estimates the probability that a pair is a match.

| Parameter | Value |
|---|---|
| Number of trees | 400 |
| Learning rate | 0.05 |
| Leaves per tree | 31 |
| Class weighting | Balanced |

If LightGBM is not available, training falls back to scikit-learn's `HistGradientBoostingClassifier`.

### 3.5 Validation and Threshold Tuning

- Data is split **80/20 by business**, so one business never appears in both training and validation.
- Probability thresholds from **0.30 to 0.94** are tested.
- The threshold with the highest validation macro F0.5 is saved with the model.
- A local copy of the scorer lets results be checked before using a submission.

---

## 4. Engineering Challenges

| Challenge | Solution |
|---|---|
| Brute-force TF-IDF search could not handle millions of rows | Replaced it with an inverted index |
| Common words produced very large candidate pools | Capped bucket size and searched with rare tokens only |
| Building pairs exhausted memory | Processed pairs, training and prediction in batches |
| Full runs took hours and could be lost midway | Added a `--sample-size` option for faster test runs |

---

## 5. Results

| Run | Candidates per source | Minimum similarity | Threshold | Validation F0.5 |
|---|---|---|---|---|
| First (scored **0.825336** on the leaderboard) | 8 | 0.12 | 0.94 | 0.8288 |
| Second (**settings in this repository**) | 6 | 0.13 | 0.80 | **0.8345** |

Both models were trained using a sample of 200,000 Source 1 businesses. The second run also added French normalization terms.

During development, blocking recall on Source 2 training data improved from **0.7242 to 0.8484**, measured with a wider setting of 35 candidates and 0.05 minimum similarity.

---

## 6. Getting Started

### Prerequisites

Python 3 and the packages listed in `requirements.txt`.

### Installation

```bash
git clone https://github.com/SubhamMandal-2k24/AmazonML2k26.git
cd AmazonML2k26
pip install -r requirements.txt
```

### Dataset Layout

The contest dataset is not included in this repository.

```
dataset/
├── train/
│   ├── train_source1.tsv
│   ├── train_source2.tsv
│   ├── train_source3.tsv
│   └── train_ground_truth.tsv
└── test/
    ├── test_source1.tsv
    ├── test_source2.tsv
    └── test_source3.tsv
```

### Train and Predict

```bash
cd src
python train.py --data-dir ../dataset --out-dir ../artifacts --sample-size 200000
python predict.py --data-dir ../dataset --artifacts-dir ../artifacts --out-dir ../output
```

Training saves the model and threshold to `artifacts/`. Prediction writes both result files to `output/`. A run on the full test set takes several hours.

---

## 7. Project Structure

```
├── src/
│   ├── normalize.py    # Name and address cleaning
│   ├── blocking.py     # Candidate generation
│   ├── features.py     # Pairwise similarity features
│   ├── train.py        # Model training and threshold tuning
│   ├── predict.py      # Inference and output files
│   └── utils.py        # File handling and F0.5 scorer
├── requirements.txt
└── README.md
```

**Tech stack:** Python, pandas, NumPy, scikit-learn, LightGBM, RapidFuzz, joblib, tqdm

---

## 8. Future Work

- Character n-gram blocking to catch typos and reworded names
- Accent removal for more reliable French matching
- Converting `&` to `and` before punctuation is removed
- A wider threshold search above 0.94
- Training on more than the 200,000-business sample

---

[GitHub](https://github.com/SubhamMandal-2k24) · [LinkedIn](https://linkedin.com/in/subham-mandal-215383343)