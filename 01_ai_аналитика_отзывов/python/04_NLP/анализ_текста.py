from pathlib import Path
from collections import Counter
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "данные/обработанные/отзывы_для_модели.csv"
OUT = ROOT / "отчеты/NLP"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA, encoding="utf-8-sig")
df["текст"] = df["текст"].fillna("").astype(str)

stopwords = set("""
и в во не что он на я с со как а то все она так его но да ты к у же
вы за бы по только ее мне было вот от меня еще нет о из ему теперь
когда даже ну вдруг ли если уже или ни быть был него до вас нибудь
опять уж вам ведь там потом себя ничего ей может они тут где есть
надо ней для мы тебя их чем была сам чтоб без будто чего раз
тоже себе под подо будет ж мой тем чтобы тогда кто этот того
потому этого какой совсем ним здесь этом один почти мой тем
чтобы него который которая которые это эта эти тот та те
""".split())

def tokenize(text):
    words = re.findall(r"[а-яё]{3,}", text.lower())
    return [
        word for word in words
        if word not in stopwords and not word.isdigit()
    ]

def top_words(series, limit=40):
    counter = Counter()
    for text in series:
        counter.update(tokenize(text))
    return counter.most_common(limit)

negative = df[df["оценка"] <= 2]
neutral = df[df["оценка"] == 3]
positive = df[df["оценка"] >= 4]

print("Количество отзывов:")
print("Негативные:", len(negative))
print("Нейтральные:", len(neutral))
print("Позитивные:", len(positive))

# Частотность слов по тональности
results = []
for label, subset in [
    ("Негативные", negative),
    ("Нейтральные", neutral),
    ("Позитивные", positive)
]:
    for word, count in top_words(subset["текст"], 60):
        results.append({
            "тональность": label,
            "слово": word,
            "количество": count
        })

frequencies = pd.DataFrame(results)
frequencies.to_csv(
    OUT / "частотность_слов.csv",
    index=False,
    encoding="utf-8-sig"
)

# Сравнение категорий по негативным отзывам
category_results = []
for category, subset in negative.groupby("категория"):
    for word, count in top_words(subset["текст"], 15):
        category_results.append({
            "категория": category,
            "слово": word,
            "количество": count
        })

pd.DataFrame(category_results).to_csv(
    OUT / "слова_в_негативных_отзывах_по_категориям.csv",
    index=False,
    encoding="utf-8-sig"
)

# Примеры негативных отзывов для ручной проверки
examples = (
    negative[["категория", "оценка", "текст"]]
    .drop_duplicates(subset=["текст"])
    .sample(n=min(30, len(negative)), random_state=42)
)
examples.to_csv(
    OUT / "примеры_негативных_отзывов.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nТОП-20 СЛОВ В НЕГАТИВНЫХ ОТЗЫВАХ")
for word, count in top_words(negative["текст"], 20):
    print(f"{word:20} {count}")

print("\nТОП-20 СЛОВ В ПОЗИТИВНЫХ ОТЗЫВАХ")
for word, count in top_words(positive["текст"], 20):
    print(f"{word:20} {count}")

print("\nСОЗДАНЫ ФАЙЛЫ:")
for path in sorted(OUT.glob("*.csv")):
    print(path.name)
