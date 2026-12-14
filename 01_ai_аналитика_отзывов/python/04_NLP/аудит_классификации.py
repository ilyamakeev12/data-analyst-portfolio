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

# Более конкретные признаки проблем.
# Это всё ещё словарная классификация, а не понимание смысла текста.
topics = {
    "Поломка и надёжность": [
        r"сломал\w*", r"полома\w*", r"перестал\w*",
        r"завис\w*", r"глюч\w*", r"не включа\w*",
        r"не заряжа\w*", r"не работает", r"перегора\w*"
    ],
    "Цена и ценность": [
        r"дорог\w*", r"завышен\w* цена",
        r"не стоит своих денег", r"своих денег не стоит",
        r"таких денег", r"переплат\w*"
    ],
    "Звук и микрофон": [
        r"плох\w* звук", r"тих\w* звук",
        r"звук плох\w*", r"хрип\w*", r"шип\w*",
        r"плох\w* микрофон", r"не слышно",
        r"микрофон не"
    ],
    "Качество и дефекты": [
        r"брак\w*", r"дефект\w*", r"царапин\w*",
        r"поврежд\w*", r"некачествен\w*",
        r"плох\w* качеств\w*", r"низк\w* качеств\w*"
    ],
    "Батарея и заряд": [
        r"быстро разряжа\w*", r"быстро садится",
        r"плохо держит заряд", r"не держит заряд",
        r"батарея быстро", r"аккумулятор быстро",
        r"маленьк\w* заряд"
    ],
    "Камера и экран": [
        r"плох\w* камер\w*", r"камер\w* плох\w*",
        r"плох\w* фотограф\w*", r"мыл\w* фотограф\w*",
        r"бит\w* пиксел\w*", r"плох\w* экран\w*",
        r"экран\w* плох\w*", r"не работает экран"
    ],
    "Возврат и обмен": [
        r"возврат\w*", r"вернул\w*", r"вернут\w*",
        r"сдать товар", r"сдал товар", r"обмен\w*"
    ],
    "Стойкость аромата": [
        r"нестойк\w*", r"не стойк\w*", r"не держится",
        r"быстро выветрива\w*", r"запах быстро",
        r"аромат быстро"
    ],
    "Доставка и комплектность": [
        r"не достав\w*", r"задерж\w* достав\w*",
        r"не хват\w* комплект\w*", r"неполны\w* комплект\w*",
        r"не было в комплекте", r"поврежд\w* упаков\w*",
        r"пуст\w* коробк\w*"
    ]
}

compiled = {
    topic: re.compile(
        r"(?<![а-яё])(?:" + "|".join(patterns) + r")(?![а-яё])"
    )
    for topic, patterns in topics.items()
}

negative = df[df["оценка"] <= 2].copy().reset_index(drop=True)
negative["категория_ru"] = negative["категория"].map(
    lambda x: names.get(x, x)
)

for topic, pattern in compiled.items():
    negative[topic] = negative["текст"].str.lower().str.contains(
        pattern, na=False
    )

topic_columns = list(compiled.keys())
negative["найденные_темы"] = negative[topic_columns].apply(
    lambda row: "; ".join(
        topic for topic in topic_columns if row[topic]
    ),
    axis=1
)
negative["количество_тем"] = negative[topic_columns].sum(axis=1)

summary = []
for topic in topic_columns:
    matched = negative[negative[topic]]
    summary.append({
        "тема": topic,
        "количество_отзывов": len(matched),
        "доля_от_всех_негативных_процентов": round(
            len(matched) / len(negative) * 100, 2
        )
    })

summary = pd.DataFrame(summary).sort_values(
    "количество_отзывов", ascending=False
)

summary.to_csv(
    OUT / "аудит_тем_сводка.csv",
    index=False, encoding="utf-8-sig"
)

# Полный список совпадений для ручной проверки
matched = negative[negative["количество_тем"] > 0][
    ["категория_ru", "оценка", "текст", "найденные_темы", "количество_тем"]
]
matched.to_csv(
    OUT / "аудит_тем_примеры.csv",
    index=False, encoding="utf-8-sig"
)

# Отдельная выборка для проверки: до 10 примеров на тему
samples = []
for topic in topic_columns:
    subset = negative[negative[topic]]
    if len(subset):
        sample = subset.sample(
            n=min(10, len(subset)), random_state=42
        )
        for _, row in sample.iterrows():
            samples.append({
                "тема": topic,
                "категория": row["категория_ru"],
                "оценка": row["оценка"],
                "текст": row["текст"]
            })

pd.DataFrame(samples).to_csv(
    OUT / "аудит_тем_выборка_для_проверки.csv",
    index=False, encoding="utf-8-sig"
)

print("СВОДКА ПО ОБНОВЛЁННОМУ СЛОВАРЮ")
print(summary.to_string(index=False))

print("\nПЕРЕСЕЧЕНИЕ ТЕМ")
print(
    negative["количество_тем"]
    .value_counts()
    .sort_index()
    .rename_axis("количество_тем_в_отзыве")
    .to_string()
)

print("\nСозданы файлы:")
for path in sorted(OUT.glob("аудит_тем_*.csv")):
    print(path.name)
