from pathlib import Path
import json
import re
import warnings

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "данные/обработанные/отзывы_для_модели.csv"
OUT = ROOT / "отчеты/NLP"
MODELS = ROOT / "python/04_NLP/модели"

OUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

print("Загружаем данные...")
df = pd.read_csv(DATA, encoding="utf-8-sig")

df["текст"] = df["текст"].fillna("").astype(str).str.strip()
df["оценка"] = pd.to_numeric(df["оценка"], errors="coerce")
df = df.dropna(subset=["оценка"])
df = df[df["текст"].str.len() > 0].copy()

def normalize(text):
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["группа_текста"] = df["текст"].apply(normalize)

df["тональность"] = df["оценка"].apply(
    lambda x: "Негатив" if x <= 2
    else "Нейтральный" if x == 3
    else "Позитив"
)

print("\nРаспределение классов:")
print(df["тональность"].value_counts())

print("\nРазделяем данные без пересечения одинаковых текстов...")
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(
        df["текст"],
        df["тональность"],
        groups=df["группа_текста"]
    )
)

X_train = df.iloc[train_idx]["текст"]
X_test = df.iloc[test_idx]["текст"]
y_train = df.iloc[train_idx]["тональность"]
y_test = df.iloc[test_idx]["тональность"]

print("Обучающая выборка:", len(X_train))
print("Тестовая выборка:", len(X_test))

print("\nОбучаем TF-IDF + Logistic Regression...")

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=3,
            max_features=100000,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )
    )
])

model.fit(X_train, y_train)

print("\nОцениваем модель...")
predictions = model.predict(X_test)

labels = ["Негатив", "Нейтральный", "Позитив"]

report = classification_report(
    y_test,
    predictions,
    labels=labels,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()
report_df.to_csv(
    OUT / "метрики_модели.csv",
    encoding="utf-8-sig"
)

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

fig, ax = plt.subplots(figsize=(8, 6))
display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=labels
)
display.plot(ax=ax, cmap="Blues", values_format="d")
ax.set_title("Матрица ошибок модели тональности")
plt.tight_layout()
plt.savefig(
    OUT / "матрица_ошибок_тональности.png",
    dpi=160
)
plt.close()

metrics = {
    "количество_отзывов": int(len(df)),
    "обучающая_выборка": int(len(X_train)),
    "тестовая_выборка": int(len(X_test)),
    "accuracy": float(accuracy_score(y_test, predictions)),
    "f1_macro": float(
        f1_score(y_test, predictions, average="macro")
    ),
    "f1_weighted": float(
        f1_score(y_test, predictions, average="weighted")
    )
}

with open(
    OUT / "общие_метрики_модели.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metrics, file, ensure_ascii=False, indent=4)

joblib.dump(
    model,
    MODELS / "модель_тональности_tfidf.joblib"
)

examples = pd.DataFrame({
    "текст": X_test.values,
    "реальная_тональность_по_оценке": y_test.values,
    "предсказанная_тональность": predictions
})

examples["совпадение"] = (
    examples["реальная_тональность_по_оценке"]
    == examples["предсказанная_тональность"]
)

examples.sample(
    n=min(100, len(examples)),
    random_state=42
).to_csv(
    OUT / "примеры_предсказаний.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nОБУЧЕНИЕ ЗАВЕРШЕНО")
print("\nОбщие метрики:")
for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nМетрики по классам:")
print(
    classification_report(
        y_test,
        predictions,
        labels=labels,
        zero_division=0
    )
)

print("\nСозданы файлы:")
print(OUT / "метрики_модели.csv")
print(OUT / "матрица_ошибок_тональности.png")
print(OUT / "общие_метрики_модели.json")
print(OUT / "примеры_предсказаний.csv")
print(MODELS / "модель_тональности_tfidf.joblib")
