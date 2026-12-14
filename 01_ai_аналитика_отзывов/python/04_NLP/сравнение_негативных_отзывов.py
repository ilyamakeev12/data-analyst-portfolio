from pathlib import Path
from collections import Counter
from math import log2
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "данные/обработанные/отзывы_для_модели.csv"
OUT = ROOT / "отчеты/NLP"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA, encoding="utf-8-sig")
df["текст"] = df["текст"].fillna("").astype(str)
df["категория"] = df["категория"].fillna("не указана")

stopwords = set("""
и в во не что он на я с со как а то все она так его но да ты к у же
вы за бы по только ее мне было вот от меня еще нет о из ему теперь
когда даже ну вдруг ли если уже или ни быть был него до вас нибудь
опять уж вам ведь там потом себя ничего ей может они тут где есть
надо ней для мы тебя их чем была сам чтоб без будто чего раз
тоже себе под подо будет ж мой тем чтобы тогда кто этот того
потому этого какой совсем ним здесь этом один почти мой тем
который которая которые это эта эти тот та те при про для после
очень просто вообще пока всем всем спасибо
""".split())

category_names = {
    "smartphones": "Смартфоны",
    "big-home-appl": "Крупная бытовая техника",
    "small-home-appl": "Малая бытовая техника",
    "kitchen-home-appl": "Техника для кухни",
    "headphones": "Наушники",
    "beauty": "Красота и уход",
    "tires": "Шины",
    "climate-equipment": "Климатическая техника",
    "car-electronics": "Автоэлектроника",
    "perfumes": "Парфюмерия",
    "watches": "Часы",
    "car-audio": "Автоакустика",
    "wearables": "Носимые устройства",
    "power-banks": "Внешние аккумуляторы",
    "portable-speakers": "Портативные колонки",
    "books": "Книги",
    "memory-cards": "Карты памяти"
}

def tokenize(text):
    words = re.findall(r"[а-яё]{3,}", text.lower())
    return [w for w in words if w not in stopwords]

def document_frequency(frame):
    counter = Counter()
    for text in frame["текст"]:
        counter.update(set(tokenize(text)))
    return counter

negative = df[df["оценка"] <= 2].copy()
positive = df[df["оценка"] >= 4].copy()

neg_freq = document_frequency(negative)
pos_freq = document_frequency(positive)

# Сравнение распространённости слов на 1000 отзывов
rows = []
for word, neg_count in neg_freq.items():
    if neg_count < 20:
        continue
    pos_count = pos_freq.get(word, 0)
    neg_rate = neg_count / len(negative) * 1000
    pos_rate = pos_count / len(positive) * 1000
    lift = (neg_rate + 0.1) / (pos_rate + 0.1)

    rows.append({
        "слово": word,
        "негативных_отзывов_со_словом": neg_count,
        "позитивных_отзывов_со_словом": pos_count,
        "доля_негативных_на_1000": round(neg_rate, 2),
        "доля_позитивных_на_1000": round(pos_rate, 2),
        "индекс_характерности_негатива": round(lift, 2)
    })

comparison = pd.DataFrame(rows)
comparison = comparison.sort_values(
    "индекс_характерности_негатива", ascending=False
)
comparison.to_csv(
    OUT / "характерные_слова_негативных_отзывов.csv",
    index=False, encoding="utf-8-sig"
)

# Характерные слова внутри каждой товарной категории
category_rows = []
for category, group in negative.groupby("категория"):
    freq = document_frequency(group)
    for word, count in freq.most_common():
        if count < 10:
            continue
        category_rows.append({
            "категория": category_names.get(category, category),
            "слово": word,
            "количество_отзывов": count,
            "доля_от_негативных_отзывов_категории": round(
                count / len(group) * 100, 2
            )
        })

category_result = pd.DataFrame(category_rows)
category_result.to_csv(
    OUT / "характерные_слова_по_категориям.csv",
    index=False, encoding="utf-8-sig"
)

# Частые пары слов в негативных отзывах
bigram_counter = Counter()
for text in negative["текст"]:
    words = tokenize(text)
    bigram_counter.update(
        set(zip(words, words[1:]))
    )

bigram_rows = [
    {"словосочетание": f"{a} {b}", "количество_отзывов": count}
    for (a, b), count in bigram_counter.most_common(100)
    if count >= 5
]
pd.DataFrame(bigram_rows).to_csv(
    OUT / "словосочетания_в_негативных_отзывах.csv",
    index=False, encoding="utf-8-sig"
)

# Примеры отзывов из категорий для проверки гипотез
focus = negative[
    negative["категория"].isin(
        ["perfumes", "headphones", "smartphones"]
    )
].copy()

focus["категория"] = focus["категория"].map(
    lambda x: category_names.get(x, x)
)

examples = (
    focus.groupby("категория", group_keys=False)
    .head(15)[["категория", "оценка", "текст"]]
)
examples.to_csv(
    OUT / "примеры_негатива_по_категориям.csv",
    index=False, encoding="utf-8-sig"
)

print("ХАРАКТЕРНЫЕ СЛОВА НЕГАТИВНЫХ ОТЗЫВОВ")
print(comparison.head(25).to_string(index=False))

print("\nХАРАКТЕРНЫЕ СЛОВА ПО КАТЕГОРИЯМ")
for category, group in category_result.groupby("категория"):
    print(f"\n{category}:")
    print(
        group.sort_values(
            "доля_от_негативных_отзывов_категории",
            ascending=False
        ).head(10)[["слово", "количество_отзывов"]].to_string(index=False)
    )

print("\nЧАСТЫЕ СЛОВОСОЧЕТАНИЯ")
print(pd.DataFrame(bigram_rows).head(20).to_string(index=False))

print("\nФАЙЛЫ СОЗДАНЫ:")
for path in sorted(OUT.glob("*.csv")):
    print(path.name)
