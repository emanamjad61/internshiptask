# Text Classification Project

This project builds a simple text classification model in Python using a public dataset from scikit-learn's 20 Newsgroups collection.

## Dataset

The script uses two categories from the 20 Newsgroups dataset: `rec.autos` and `sci.space`.

Why this dataset:

- It is publicly available.
- It contains far more than 200 rows.
- It is a realistic text classification task with short, noisy posts.

## Approach

The implementation follows a standard baseline pipeline:

1. Load the dataset with scikit-learn.
2. Remove headers, footers, and quoted text to reduce noise.
3. Split the data into training and testing sets.
4. Convert text to TF-IDF features.
5. Train a logistic regression classifier.
6. Evaluate the model using accuracy, precision, recall, and F1-score.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the training script:

```bash
python src/train_text_classifier.py
```

Optional arguments:

```bash
python src/train_text_classifier.py --test-size 0.2 --random-state 42
```

## Expected Output

The script prints:

- dataset size
- train/test split counts
- accuracy, precision, recall, and F1-score
- a classification report
- a confusion matrix

## Verified Results

On the current environment, the script was run successfully on 1,977 samples and produced the following test-set results:

- Accuracy: 0.9369
- Precision: 0.9626
- Recall: 0.9091
- F1-score: 0.9351

## Assumptions

- The first run requires internet access because scikit-learn downloads the dataset if it is not already cached locally.
- A binary classification task was chosen to keep the solution simple and easy to explain.

## Repository Notes

If you want to submit this for an internship task, push the repository to GitHub and include the repo link in the form requested by the submission instructions.
