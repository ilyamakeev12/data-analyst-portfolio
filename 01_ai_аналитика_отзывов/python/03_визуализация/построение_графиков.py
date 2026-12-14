from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "отчеты/таблицы"
CHARTS = ROOT / "отчеты/графики"
CHARTS.mkdir(parents=True, exist_ok=True)

categories = pd.read_csv(
    TABLES / "аналитика_категорий.csv",
    encoding="utf-8-sig"
)

ratings = pd.read_csv(
    TABLES / "аналитика_оценок.csv",
    encoding="utf-8-sig"
)

required_categories = {
    "категория", "количество_отзывов",
    "средняя_оценка", "негативные_отзывы", "доля_негатива"
}
if not required_categories.issubset(categories.columns):
    raise ValueError(f"Неожиданные столбцы категорий: {categories.columns.tolist()}")

if not {"оценка", "количество_отзывов", "доля_процентов"}.issubset(ratings.columns):
    raise ValueError(f"Неожиданные столбцы оценок: {ratings.columns.tolist()}")

plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# График 1. Доля негатива по категориям
data = categories.sort_values("доля_негатива", ascending=True)

fig, ax = plt.subplots(figsize=(11, 8))
ax.barh(data["категория"], data["доля_негатива"])
ax.set_title("Доля негативных отзывов по категориям")
ax.set_xlabel("Негативные отзывы, %")
ax.set_ylabel("Категория товаров")
ax.grid(axis="x", alpha=0.25)

for i, value in enumerate(data["доля_негатива"]):
    ax.text(value + 0.1, i, f"{value:.2f}%", va="center", fontsize=8)

fig.tight_layout()
fig.savefig(CHARTS / "01_доля_негатива_по_категориям.png", dpi=180)
plt.close(fig)

# График 2. Количество отзывов по категориям
data = categories.sort_values("количество_отзывов", ascending=True)

fig, ax = plt.subplots(figsize=(11, 8))
ax.barh(data["категория"], data["количество_отзывов"])
ax.set_title("Количество отзывов по категориям")
ax.set_xlabel("Количество отзывов")
ax.set_ylabel("Категория товаров")
ax.grid(axis="x", alpha=0.25)

fig.tight_layout()
fig.savefig(CHARTS / "02_количество_отзывов_по_категориям.png", dpi=180)
plt.close(fig)

# График 3. Распределение оценок
ratings = ratings.sort_values("оценка")

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(
    ratings["оценка"].astype(str),
    ratings["количество_отзывов"]
)
ax.set_title("Распределение оценок покупателей")
ax.set_xlabel("Оценка")
ax.set_ylabel("Количество отзывов")
ax.grid(axis="y", alpha=0.25)

for bar, value in zip(bars, ratings["количество_отзывов"]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{int(value):,}".replace(",", " "),
        ha="center",
        va="bottom"
    )

fig.tight_layout()
fig.savefig(CHARTS / "03_распределение_оценок.png", dpi=180)
plt.close(fig)

# График 4. Средняя оценка по категориям
data = categories.sort_values("средняя_оценка", ascending=True)

fig, ax = plt.subplots(figsize=(11, 8))
ax.barh(data["категория"], data["средняя_оценка"])
ax.set_title("Средняя оценка товаров по категориям")
ax.set_xlabel("Средняя оценка из 5")
ax.set_ylabel("Категория товаров")
ax.set_xlim(0, 5)
ax.grid(axis="x", alpha=0.25)

for i, value in enumerate(data["средняя_оценка"]):
    ax.text(value + 0.03, i, f"{value:.2f}", va="center", fontsize=8)

fig.tight_layout()
fig.savefig(CHARTS / "04_средняя_оценка_по_категориям.png", dpi=180)
plt.close(fig)

print("ГРАФИКИ УСПЕШНО СОЗДАНЫ")
for path in sorted(CHARTS.glob("*.png")):
    print(path.name)
