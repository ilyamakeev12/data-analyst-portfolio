from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "данные/обработанные/отзывы_для_модели.csv"
OUT = ROOT / "отчеты/NLP"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA, encoding="utf-8-sig")
df["текст"] = df["текст"].fillna("").astype(str)

topics = {
    "Поломка и надёжность": [
        r"сломал\w*", r"перестал\w*", r"полома\w*",
        r"неработ\w*", r"завис\w*", r"глюч\w*"
    ],
    "Возврат и обмен": [
        r"возврат\w*", r"вернул\w*", r"вернут\w*",
        r"сда[лт]\w*", r"обмен\w*"
    ],
    "Качество и дефекты": [
        r"брак\w*", r"дефект\w*", r"качеств\w*",
        r"царапин\w*", r"поврежд\w*"
    ],
    "Стойкость аромата": [
        r"запах\w*", r"аромат\w*", r"стойк\w*",
        r"нестойчив\w*", r"держится"
    ],
    "Цена и ценность": [
        r"цен\w*", r"дорог\w*", r"дешев\w*",
        r"денег", r"стоимост\w*"
    ],
    "Звук и микрофон": [
        r"звук\w*", r"микрофон\w*", r"тих\w*",
        r"шум\w*", r"наушник\w*"
    ],
    "Батарея и заряд": [
        r"батаре\w*", r"аккумулятор\w*", r"заряд\w*",
        r"разряжа\w*", r"садится"
    ],
    "Камера и экран": [
        r"камер\w*", r"экран\w*", r"диспле\w*",
        r"фотограф\w*", r"снимк\w*"
    ],
    "Доставка и комплектность": [
        r"достав\w*", r"упаков\w*", r"комплект\w*",
        r"коробк\w*", r"недоста\w*"
    ]
}

compiled = {
    name: re.compile(
        r"(?<![а-яё])(?:" + "|".join(patterns) + r")(?![а-яё])"
    )
    for name, patterns in topics.items()
}

negative = df[df["оценка"] <= 2].copy()

def find_topics(text):
    text = text.lower()
    return [
        name for name, pattern in compiled.items()
        if pattern.search(text)
    ]

negative["найденные_темы"] = negative["текст"].apply(
    lambda text: "; ".join(find_topics(text))
)
negative["статус_словаря"] = negative["найденные_темы"].apply(
    lambda x: "Есть совпадение" if x else "Нет совпадений"
)

matched = negative[negative["найденные_темы"] != ""]
unmatched = negative[negative["найденные_темы"] == ""]

sample_matched = matched.sample(
    n=min(100, len(matched)), random_state=42
)
sample_unmatched = unmatched.sample(
    n=min(100, len(unmatched)), random_state=42
)

sample = pd.concat(
    [sample_matched, sample_unmatched]
).sample(frac=1, random_state=42)

sample = sample[[
    "категория", "оценка", "текст",
    "найденные_темы", "статус_словаря"
]].copy()

sample["проверенная_тема"] = ""
sample["комментарий_аналитика"] = ""

output = OUT / "ручная_разметка_200_отзывов.xlsx"

with pd.ExcelWriter(output, engine="openpyxl") as writer:
    sample.to_excel(writer, sheet_name="Разметка", index=False)

    instructions = pd.DataFrame({
        "Инструкция": [
            "Проверь текст каждого отзыва.",
            "В столбце проверенная_тема укажи реальную проблему.",
            "Если проблем несколько, перечисли их через точку с запятой.",
            "Если проблема неясна, напиши Не определено.",
            "Если отзыв не описывает проблему, напиши Другая причина.",
            "Не копируй автоматически найденную тему: проверяй смысл текста."
        ]
    })
    instructions.to_excel(
        writer, sheet_name="Инструкция", index=False
    )

print("ФАЙЛ ДЛЯ РУЧНОЙ РАЗМЕТКИ СОЗДАН:")
print(output)
print("\nОтзывов с совпадениями:", len(sample_matched))
print("Отзывов без совпадений:", len(sample_unmatched))
print("Всего в выборке:", len(sample))
