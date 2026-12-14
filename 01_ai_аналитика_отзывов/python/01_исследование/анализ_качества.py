from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "данные/исходные/kaspi_reviews.csv"
CLEAN = ROOT / "данные/очищенные/cleaned_kaspi_reviews.csv"
OUT = ROOT / "отчеты"
CHARTS = OUT / "графики"

OUT.mkdir(exist_ok=True)
CHARTS.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (11, 6)

def load_data(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [
        str(col).strip() if str(col).strip() else "технический_индекс"
        for col in df.columns
    ]

    df = df.loc[
        :,
        ~df.columns.isin(["технический_индекс", "Unnamed: 0"])
    ]

    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    return df

raw = load_data(RAW)
clean = load_data(CLEAN)

def prepare_text(df):
    if "combined_text" in df.columns:
        text = df["combined_text"].fillna("").astype(str)
    else:
        columns = ["text", "plus", "minus"]
        available = [c for c in columns if c in df.columns]
        text = df[available].fillna("").astype(str).agg(" ".join, axis=1)

    return text.str.strip()

raw["текст"] = prepare_text(raw)
clean["текст"] = prepare_text(clean)

print("\n" + "=" * 60)
print("1. ОБЩАЯ ИНФОРМАЦИЯ")
print("=" * 60)

for name, df in [("Исходные данные", raw), ("Очищенные данные", clean)]:
    print(f"\n{name}")
    print("Строк:", len(df))
    print("Столбцы:", list(df.columns))
    print("Дубликаты:", df.duplicated().sum())
    print("Пропуски:")
    print(df.isna().sum().to_string())

print("\n" + "=" * 60)
print("2. РАСПРЕДЕЛЕНИЕ ЯЗЫКОВ")
print("=" * 60)

if "language" in raw.columns:
    print(raw["language"].value_counts(dropna=False).to_string())

print("\n" + "=" * 60)
print("3. РАСПРЕДЕЛЕНИЕ КАТЕГОРИЙ")
print("=" * 60)

if "category" in raw.columns:
    print(raw["category"].value_counts().head(20).to_string())

print("\n" + "=" * 60)
print("4. РАСПРЕДЕЛЕНИЕ ОЦЕНОК")
print("=" * 60)

print(raw["rating"].value_counts(dropna=False).sort_index().to_string())

print("\n" + "=" * 60)
print("5. АНАЛИЗ РУССКОЯЗЫЧНЫХ ОТЗЫВОВ")
print("=" * 60)

def russian_only(df):
    if "language" not in df.columns:
        return df.iloc[0:0].copy()

    mask = (
        df["language"].astype(str).str.lower().str.strip()
        .isin(["russian", "ru", "русский"])
    )
    return df.loc[mask].copy()

ru_raw = russian_only(raw)
ru_clean = russian_only(clean)

for name, df in [
    ("Исходные", ru_raw),
    ("Очищенные", ru_clean)
]:
    print(f"\n{name}: {len(df)} отзывов")
    print("Средняя оценка:", round(df["rating"].mean(), 2))
    print("Медианная оценка:", df["rating"].median())
    print("Средняя длина текста:", round(df["текст"].str.len().mean(), 1))
    print("Пустые отзывы:", (df["текст"].str.len() == 0).sum())

print("\n" + "=" * 60)
print("6. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ")
print("=" * 60)

summary = pd.DataFrame([
    {
        "набор": name,
        "количество_строк": len(df),
        "количество_дубликатов": int(df.duplicated().sum()),
        "пропуски_оценки": int(df["rating"].isna().sum()),
        "средняя_оценка": df["rating"].mean(),
        "средняя_длина_текста": df["текст"].str.len().mean()
    }
    for name, df in [("исходный", raw), ("очищенный", clean)]
])

summary.to_csv(
    OUT / "сводка_качества.csv",
    index=False,
    encoding="utf-8-sig"
)

languages = raw["language"].value_counts(dropna=False).rename_axis(
    "язык"
).reset_index(name="количество")
languages.to_csv(
    OUT / "распределение_языков.csv",
    index=False,
    encoding="utf-8-sig"
)

categories = raw["category"].value_counts().rename_axis(
    "категория"
).reset_index(name="количество")
categories.to_csv(
    OUT / "распределение_категорий.csv",
    index=False,
    encoding="utf-8-sig"
)

# График 1. Оценки
plt.figure()
sns.countplot(data=raw, x="rating", color="steelblue")
plt.title("Распределение оценок пользователей")
plt.xlabel("Оценка")
plt.ylabel("Количество отзывов")
plt.tight_layout()
plt.savefig(CHARTS / "01_распределение_оценок.png", dpi=150)
plt.close()

# График 2. Языки
plt.figure()
raw["language"].value_counts().plot(kind="bar")
plt.title("Распределение отзывов по языкам")
plt.xlabel("Язык")
plt.ylabel("Количество")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(CHARTS / "02_языки.png", dpi=150)
plt.close()

# График 3. Категории
plt.figure()
raw["category"].value_counts().head(15).sort_values().plot(kind="barh")
plt.title("15 крупнейших категорий")
plt.xlabel("Количество отзывов")
plt.ylabel("Категория")
plt.tight_layout()
plt.savefig(CHARTS / "03_категории.png", dpi=150)
plt.close()

# График 4. Сравнение оценок
rating_compare = pd.concat([
    raw.assign(набор="Исходный"),
    clean.assign(набор="Очищенный")
], ignore_index=True)

plt.figure()
sns.countplot(
    data=rating_compare,
    x="rating",
    hue="набор"
)
plt.title("Сравнение распределения оценок")
plt.xlabel("Оценка")
plt.ylabel("Количество отзывов")
plt.tight_layout()
plt.savefig(CHARTS / "04_сравнение_оценок.png", dpi=150)
plt.close()

# График 5. Длина русскоязычных отзывов
lengths = pd.DataFrame({
    "Исходный": ru_raw["текст"].str.len(),
    "Очищенный": ru_clean["текст"].str.len()
})

plt.figure()
sns.boxplot(data=lengths)
plt.ylim(0, 1000)
plt.title("Длина русскоязычных отзывов")
plt.ylabel("Количество символов")
plt.tight_layout()
plt.savefig(CHARTS / "05_длина_отзывов.png", dpi=150)
plt.close()

print("\nСводка:")
print(summary.to_string(index=False))
print("\nРезультаты сохранены в:", OUT)
print("Графики сохранены в:", CHARTS)
print("\nАНАЛИЗ ЗАВЕРШЕН")
