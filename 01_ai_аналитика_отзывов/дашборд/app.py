from pathlib import Path
import json
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "отчеты/таблицы"
NLP = ROOT / "отчеты/NLP"

st.set_page_config(
    page_title="Аналитика клиентского опыта",
    page_icon="📊",
    layout="wide"
)

st.title("AI-аналитика клиентского опыта")
st.caption("Анализ русскоязычных отзывов о товарах Kaspi")

categories = pd.read_csv(
    TABLES / "аналитика_категорий.csv",
    encoding="utf-8-sig"
)

ratings = pd.read_csv(
    TABLES / "аналитика_оценок.csv",
    encoding="utf-8-sig"
)

categories.columns = categories.columns.str.strip()
ratings.columns = ratings.columns.str.strip()
categories["категория"] = categories["категория"].astype(str).str.strip()

total = int(categories["количество_отзывов"].sum())
negative = int(categories["негативные_отзывы"].sum())
mean_rating = (
    categories["средняя_оценка"] *
    categories["количество_отзывов"]
).sum() / total

with open(NLP / "общие_метрики_модели.json", encoding="utf-8") as file:
    metrics = json.load(file)

st.subheader("Ключевые показатели")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Всего отзывов", f"{total:,}".replace(",", " "))
c2.metric("Средняя оценка", f"{mean_rating:.2f} / 5")
c3.metric("Негативные отзывы", f"{negative:,}".replace(",", " "))
c4.metric("Доля негатива", f"{negative / total:.2%}")

st.divider()

left, right = st.columns(2)

with left:
    st.subheader("Распределение оценок")
    fig = px.bar(
        ratings,
        x="оценка",
        y="количество_отзывов",
        text="количество_отзывов",
        labels={
            "оценка": "Оценка",
            "количество_отзывов": "Количество отзывов"
        }
    )
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Доля негатива по категориям")
    chart_data = categories.sort_values("доля_негатива")
    fig = px.bar(
        chart_data,
        x="доля_негатива",
        y="категория",
        orientation="h",
        text="доля_негатива",
        labels={
            "доля_негатива": "Доля негатива, %",
            "категория": "Категория"
        }
    )
    st.plotly_chart(fig, use_container_width=True)

st.divider()

st.subheader("Количество негативных отзывов по категориям")

chart_data = categories.sort_values(
    "негативные_отзывы",
    ascending=False
)

fig = px.bar(
    chart_data,
    x="категория",
    y="негативные_отзывы",
    labels={
        "категория": "Категория",
        "негативные_отзывы": "Количество негативных отзывов"
    }
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Сводная таблица категорий")

st.dataframe(
    categories.sort_values("доля_негатива", ascending=False),
    use_container_width=True,
    hide_index=True
)

st.divider()

st.subheader("Проблемные темы в негативных отзывах")

themes_path = NLP / "аудит_тем_сводка.csv"

if themes_path.exists():
    themes = pd.read_csv(themes_path, encoding="utf-8-sig")
    st.dataframe(themes, use_container_width=True, hide_index=True)
else:
    st.info("Файл со сводкой проблемных тем не найден.")

st.divider()

st.subheader("Качество NLP-модели")

m1, m2, m3 = st.columns(3)
m1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
m2.metric("Macro F1", f"{metrics['f1_macro']:.2%}")
m3.metric("Weighted F1", f"{metrics['f1_weighted']:.2%}")

matrix_path = NLP / "матрица_ошибок_тональности.png"
if matrix_path.exists():
    st.image(
        str(matrix_path),
        caption="Матрица ошибок модели тональности",
        use_container_width=True
    )

st.caption(
    "Источник: русскоязычные отзывы Kaspi. "
    "Тональность для обучения модели определялась по оценкам товаров."
)
