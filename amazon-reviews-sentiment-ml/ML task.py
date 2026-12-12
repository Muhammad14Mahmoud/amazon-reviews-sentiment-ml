import re
import time
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# ==========================================
# 1. إعدادات قابلة لإعادة الإنتاج (Reproducibility)
# ==========================================
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# اكتب هنا مسار ملف Reviews.csv على جهازك (مع حرف r في الأول)
FILE_PATH = r"C:\Users\LOQ\OneDrive\Desktop\archive (1)\Reviews.csv"
SAMPLE_SIZE = 50000  # عينة طبقية 50 ألف مراجعة عشان الكود يشتغل بسرعة وثبات (أو None للداتا كلها)

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

# ==========================================
# 2. قراءة ملف الـ CSV وتنظيفه
# ==========================================
df = pd.read_csv(FILE_PATH)
print("Raw dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# حذف القيم الفارغة في النص أو التقييم
df = df.dropna(subset=["Text", "Score"]).copy()

# إزالة التكرارات لمنع تسرب نفس المراجعة بين التدريب والاختبار
dedup_cols = [c for c in ["UserId", "ProfileName", "Time", "Text"] if c in df.columns]
df = df.drop_duplicates(subset=dedup_cols).copy()

# استبعاد التقييم المحايد (3) وتحويل Score لـ Sentiment (1 = إيجابي، 0 = سلبي)
df = df[df["Score"] != 3].copy()
df["Sentiment"] = (df["Score"] > 3).astype(int)

# أخذ عينة طبقية متوازنة بنفس نسب الفئات الأصلية
if SAMPLE_SIZE is not None and len(df) > SAMPLE_SIZE:
    df, _ = train_test_split(
        df,
        train_size=SAMPLE_SIZE,
        stratify=df["Sentiment"],
        random_state=RANDOM_SEED,
    )

print("Processed dataset shape:", df.shape)
print("Class distribution:\n", df["Sentiment"].value_counts(normalize=True).round(4))

# ==========================================
# 3. تنظيف النصوص (Text Preprocessing)
# ==========================================
stop_words = set(stopwords.words("english")) - {"not", "no", "nor", "never", "neither"}
lemmatizer = WordNetLemmatizer()

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)          # إزالة وسوم HTML مثل <br />
    text = re.sub(r"http\S+|www\S+", " ", text) # إزالة الروابط
    text = re.sub(r"[^a-z\s]", " ", text)       # الإبقاء على الحروف الإنجليزية والمسافات فقط
    tokens = [
        lemmatizer.lemmatize(w)
        for w in text.split()
        if w not in stop_words and len(w) > 1
    ]
    return " ".join(tokens)

print("\nCleaning text... please wait.")
df["Cleaned_Text"] = df["Text"].apply(clean_text)

# ==========================================
# 4. تقسيم البيانات قبل استخراج الميزات (منع Data Leakage)
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    df["Cleaned_Text"],
    df["Sentiment"],
    test_size=0.20,
    stratify=df["Sentiment"],
    random_state=RANDOM_SEED,
)

# ==========================================
# 5. مقارنة TF-IDF vs BoW وتدريب النماذج (5-Fold CV + Test)
# ==========================================
vectorizers = {
    "TF-IDF": TfidfVectorizer(max_features=10000, ngram_range=(1, 2)),
    "BoW": CountVectorizer(max_features=10000, ngram_range=(1, 2)),
}

models = {
    "Dummy (Baseline)": DummyClassifier(strategy="most_frequent", random_state=RANDOM_SEED),
    "Multinomial NB": MultinomialNB(alpha=1.0),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=30, n_jobs=-1, random_state=RANDOM_SEED
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
scoring = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
results = []

print("\nRunning 5-Fold Cross-Validation and Test Evaluation...")
for vec_name, vectorizer in vectorizers.items():
    for model_name, clf in models.items():
        pipe = Pipeline([
            ("vectorizer", vectorizer),
            ("classifier", clf),
        ])

        cv_scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)

        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = pipe.predict(X_test)
        test_time = time.perf_counter() - t1

        results.append({
            "Representation": vec_name,
            "Model": model_name,
            "CV_Acc": f"{cv_scores['test_accuracy'].mean():.4f} ± {cv_scores['test_accuracy'].std():.4f}",
            "CV_F1": f"{cv_scores['test_f1_macro'].mean():.4f} ± {cv_scores['test_f1_macro'].std():.4f}",
            "Test_Acc": round(accuracy_score(y_test, y_pred), 4),
            "Test_Precision": round(precision_score(y_test, y_pred, average="macro", zero_division=0), 4),
            "Test_Recall": round(recall_score(y_test, y_pred, average="macro", zero_division=0), 4),
            "Test_F1": round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4),
            "Train_Time_s": round(train_time, 3),
            "Infer_Time_s": round(test_time, 3),
        })

        if vec_name == "TF-IDF" and model_name == "Logistic Regression":
            best_preds = y_pred

results_df = pd.DataFrame(results)
print("\n=== FINAL RESULTS TABLE ===")
print(results_df.to_string(index=False))
results_df.to_csv("experiment_results.csv", index=False)

# ==========================================
# 6. مصفوفة الارتباك وأمثلة الأخطاء (Error Analysis)
# ==========================================
print("\n=== CONFUSION MATRIX (TF-IDF + Logistic Regression) ===")
print(confusion_matrix(y_test, best_preds))

test_analysis = pd.DataFrame({
    "Original_Text": df.loc[X_test.index, "Text"].str.slice(0, 120),
    "True_Sentiment": y_test,
    "Predicted_Sentiment": best_preds,
})
errors = test_analysis[test_analysis["True_Sentiment"] != test_analysis["Predicted_Sentiment"]]
print("\n=== SAMPLE MISCLASSIFIED REVIEWS ===")
print(errors.head(5).to_string(index=False))