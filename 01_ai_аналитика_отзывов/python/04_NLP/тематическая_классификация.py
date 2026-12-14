from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "данные/обработанные/отзывы_для_модели.csv"
OUT = ROOT / "отчеты/NLP"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA, encoding="utf-8-sig")
df["текст"] = df["текст"].fillna("").astype(str)
df["категория"] = df["категория"].fillna("не указана")

names = {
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

# Темы и корни слов. Совпадение означает упоминание темы,
# но не доказывает, что именно она стала причиной низкой оценки.
topics = {
    "Возврат и обмен": [
        r"возврат\w*", r"вернул\w*", r"вернут\w*",
        r"сда[лт]\w*", r"обмен\w*"
    ],
    "Поломка и надёжность": [
        r"сломал\w*", r"перестал\w*", r"полома\w*",
        r"неработ\w*", r"завис\w*", r"глюч\w*",
        r"работа\w*"
    ],
    "Батарея и заряд": [
        r"батаре\w*", r"аккумулятор\w*", r"заряд\w*",
        r"разряжа\w*", r"садится"
    ],
    "Камера и экран": [
        r"камер\w*", r"экран\w*", r"диспле\w*",
        r"фотограф\w*", r"снимк\w*"
    ],
    "Звук и микрофон": [
        r"звук\w*", r"микрофон\w*", r"тих\w*",
        r"шум\w*", r"наушник\w*"
    ],
    "Стойкость аромата": [
        r"запах\w*", r"аромат\w*", r"стойк\w*",
        r"нестойчив\w*", r"держится"
    ],
    "Качество и дефекты": [
        r"брак\w*", r"дефект\w*", r"качеств\w*",
        r"слом\w*", r"царапин\w*", r"поврежд\w*"
    ],
    "Цена и ценность": [
        r"цен\w*", r"дорог\w*", r"дешев\w*",
        r"денег", r"стоимост\w*"
    ],
    "Доставка и комплектность": [
        r"достав\w*", r"упаков\w*", r"комплект\w*",
        r"коробк\w*", r"недоста\w*"
    ]
}

compiled = {
    topic: re.compile(r"(?<![а-яё])(?:" + "|".join(patterns) + r")(?![а-яё])")
    for topic, patterns in topics.items()
}

negative = df[df["оценка"] <= 2].copy()
negative["категория_ru"] = negative["категория"].map(
    lambda x: names.get(x, x)
)

rows = []
examples = []

for topic, pattern in compiled.items():
    matched = negative[
        negative["текст"].str.lower().str.contains(pattern, na=False)
    ]

    rows.append({
        "тема": topic,
        "негативных_отзывов_с_упоминанием": len(matched),
        "доля_негативных_отзывов_процентов": round(
            len(matched) / len(negative) * 100, 2
        )
    })

    for category, group in matched.groupby("категория_ru"):
        examples.append({
            "тема": topic,
            "категория": category,
            "количество_отзывов": len(group),
            "доля_негатива_категории_процентов": round(
                len(group) /
                max(1, len(negative[negative["категория_ru"] == category]))
                * 100, 2
            )
        })

summary = pd.DataFrame(rows).sort_values(
    "негативных_отзывов_с_упоминанием", ascending=False
)
by_category = pd.DataFrame(examples).sort_values(
    ["тема", "количество_отзывов"], ascending=[True, False]
)

summary.to_csv(
    OUT / "темы_негативных_отзывов.csv",
    index=False, encoding="utf-8-sig"
)
by_category.to_csv(
    OUT / "темы_по_категориям.csv",
    index=False, encoding="utf-8-sig"
)

# Небольшая выборка для ручной проверки найденных совпадений
sample_rows = []
for topic, pattern in compiled.items():
    matched = negative[
        negative["текст"].str.lower().str.contains(pattern, na=False)
    ]
    for _, row in matched.head(5).iterrows():
        sample_rows.append({
            "тема": topic,
            "категория": row["категория_ru"],
            "оценка": row["оценка"],
            "текст": row["текст"]
        })

pd.DataFrame(sample_rows).to_csv(
    OUT / "проверка_тематической_классификации.csv",
    index=False, encoding="utf-8-sig"
)

print("ТЕМЫ НЕГАТИВНЫХ ОТЗЫВОВ")
print(summary.to_string(index=False))

print("\nТЕМЫ ПО КАТЕГОРИЯМ")
for topic, group in by_category.groupby("тема"):
    print(f"\n{topic}:")
    print(group.head(5).to_string(index=False))

print("\nСозданы файлы:")
for path in sorted(OUT.glob("*.csv")):
    print(path.name)
