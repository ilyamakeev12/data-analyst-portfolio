from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "данные/исходные/kaspi_reviews.csv"
CLEAN = ROOT / "данные/очищенные/cleaned_kaspi_reviews.csv"
OUT = ROOT / "данные/обработанные"
OUT.mkdir(parents=True, exist_ok=True)

raw = pd.read_csv(RAW, encoding="utf-8-sig")
clean = pd.read_csv(CLEAN, encoding="utf-8-sig")

raw_text = (
    raw[["text", "plus", "minus"]]
    .fillna("")
    .astype(str)
    .agg(" ".join, axis=1)
    .str.strip()
)

def prepare(df, text):
    result = pd.DataFrame({
        "язык": df["language"],
        "оценка": pd.to_numeric(df["rating"], errors="coerce"),
        "категория": df["category"],
        "текст": text
    })
    result["длина_текста"] = result["текст"].str.len()
    result["дубликат_текста"] = result.duplicated(
        subset=["язык", "оценка", "категория", "текст"],
        keep=False
    )
    result["тональность_по_оценке"] = result["оценка"].map({
        1: "негативная",
        2: "негативная",
        3: "нейтральная",
        4: "позитивная",
        5: "позитивная"
    })
    return result

raw_data = prepare(raw, raw_text)
clean_data = prepare(
    clean,
    clean["combined_text"].fillna("").astype(str).str.strip()
)

russian = raw_data[
    raw_data["язык"].str.lower() == "russian"
].copy()

model_data = russian[
    (russian["текст"].str.len() > 0) &
    russian["оценка"].notna()
].copy()

for name, df in [
    ("отзывы_все.csv", raw_data),
    ("отзывы_русские.csv", russian),
    ("отзывы_для_модели.csv", model_data)
]:
    df.to_csv(OUT / name, index=False, encoding="utf-8-sig")

comparison = pd.DataFrame([
    {
        "набор": name,
        "строк": len(df),
        "пустых_текстов": int((df["текст"].str.len() == 0).sum()),
        "уникальных_текстов": df["текст"].nunique(),
        "средняя_оценка": df["оценка"].mean()
    }
    for name, df in [
        ("Исходный", raw_data),
        ("Очищенный", clean_data)
    ]
])

comparison.to_csv(
    OUT / "сравнение_наборов.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nПОДГОТОВКА ЗАВЕРШЕНА")
print(comparison.to_string(index=False))
print("\nРусскоязычных отзывов:", len(russian))
print("Отзывов для модели:", len(model_data))
print("Пустых текстов:", (russian["текст"].str.len() == 0).sum())
print("\nСозданные файлы:")
for file in OUT.glob("*.csv"):
    print(file.name)
