# A Comparative Study of Machine Learning Algorithms for Sentiment Classification on Amazon Reviews

**Author:** Mohamed Mahmoud Salah Maklad  
**Supervised by:** Dr. Sarah Elsayed | **Teaching Assistant:** Eng. Mahmoud Abas

## Overview
This repository presents a reproducible Python experimental pipeline and LaTeX manuscript comparing classical machine learning classifiers (`DummyClassifier`, `Multinomial Naive Bayes`, `Logistic Regression`, and `Random Forest`) across `Bag-of-Words (BoW)` and `TF-IDF` unigram-bigram representations (`10,000` features) on the **Amazon Fine Food Reviews** dataset (`Reviews.csv`).

## Dataset & Preprocessing
- **Raw Dataset:** [Amazon Fine Food Reviews (`Reviews.csv`)]([YOUR_DATASET_URL](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)) (`568,454` raw records, `10` columns).
- **Target Mapping:** Excludes neutral reviews (`Score == 3`); maps `Score > 3` to positive (`1`) and `Score < 3` to negative (`0`).
- **Sampling & Split:** Stratified sample of `50,000` reviews (`84.32%` positive, `15.68%` negative) split into `40,000` training (`80%`) and `10,000` test (`20%`) instances with `random_state = 42`.
- **Leakage Prevention:** Text cleaning, deduplication, stratified splitting, and `5-fold` stratified cross-validation (`StratifiedKFold`) are executed within `scikit-learn` pipelines using fixed random seeds.

## Key Results (`50,000` Stratified Sample)
- **Best Overall Model:** `Logistic Regression` with `BoW` achieved `Test Accuracy = 0.9251`, `Test Macro F1 = 0.8525`, and `5-Fold CV Macro F1 = 0.8444 ± 0.0063`.
- **Best `TF-IDF` Model:** `Logistic Regression` achieved `Test Accuracy = 0.9223` and `Test Macro F1 = 0.8265`.
- **Imbalance Takeaway:** Majority-class `DummyClassifier` reached `0.8432` accuracy but only `0.4575` Macro F1, demonstrating why `Macro F1` and confusion matrix analysis are essential on imbalanced review data.

![Model Comparison](fig1_model_comparison.png)
![Confusion Matrix](fig2_confusion_matrix.png)

## Reproducibility Steps
1. Download `Reviews.csv` from the dataset link above and place it locally.
2. Update `FILE_PATH` in `ML task.py` to point to your local `Reviews.csv` file.
3. Install the required packages:
   ```bash
   pip install -r requirements.txt
