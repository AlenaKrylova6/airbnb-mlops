"""Streamlit: анализ предсказаний модели и сравнение двух выборок.

Запуск: streamlit run app.py
"""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Анализ предсказаний", layout="wide")
st.title("Анализ предсказаний цены Airbnb")
st.write("Загрузите CSV с колонкой предсказаний. Для сравнения загрузите вторую (новую) выборку.")

DEFAULT_COLUMN = "predicted_price"


def load_csv(uploaded):
    return pd.read_csv(uploaded) if uploaded is not None else None


def pick_column(df, label):
    numeric = df.select_dtypes("number").columns.tolist()
    if not numeric:
        st.error(f"{label}: в файле нет числовых колонок.")
        return None
    index = numeric.index(DEFAULT_COLUMN) if DEFAULT_COLUMN in numeric else 0
    return st.selectbox(f"Колонка с предсказаниями ({label})", numeric, index=index, key=label)


def summary(series):
    return {
        "Число объектов": int(series.count()),
        "Пропуски": int(series.isna().sum()),
        "Среднее": series.mean(),
        "Медиана": series.median(),
        "Std": series.std(),
        "Min": series.min(),
        "Q25": series.quantile(0.25),
        "Q75": series.quantile(0.75),
        "Max": series.max(),
    }


left, right = st.columns(2)
with left:
    base_file = st.file_uploader("Базовая выборка (CSV)", type="csv", key="base")
with right:
    new_file = st.file_uploader("Новая выборка (CSV)", type="csv", key="new")

base_df, new_df = load_csv(base_file), load_csv(new_file)

if base_df is None and new_df is None:
    st.info("Загрузите хотя бы один CSV, например sample_data/baseline_predictions.csv.")
    st.stop()

series = {}
for label, df in (("база", base_df), ("новая", new_df)):
    if df is not None:
        column = pick_column(df, label)
        if column is not None:
            series[label] = df[column].dropna()

if not series:
    st.stop()

st.header("Статистики")
stats = pd.DataFrame({name: summary(s) for name, s in series.items()})
st.dataframe(stats.round(2).astype(object), width="stretch")

st.header("Визуализации")
col1, col2 = st.columns(2)

with col1:
    st.subheader("Гистограмма предсказаний")
    bins = st.slider("Число корзин", 10, 100, 40)
    fig, ax = plt.subplots()
    for name, s in series.items():
        ax.hist(s, bins=bins, alpha=0.6, label=name, density=len(series) > 1)
    ax.set_xlabel("Предсказание")
    ax.set_ylabel("Плотность" if len(series) > 1 else "Число объектов")
    ax.legend()
    st.pyplot(fig)

with col2:
    st.subheader("Boxplot")
    fig, ax = plt.subplots()
    ax.boxplot(list(series.values()), tick_labels=list(series.keys()), showfliers=False)
    ax.set_ylabel("Предсказание")
    st.pyplot(fig)

if len(series) == 2:
    st.header("Сравнение базовой и новой выборок")
    a, b = series["база"], series["новая"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Сдвиг среднего", f"{b.mean() - a.mean():+.2f}", f"{(b.mean() / a.mean() - 1) * 100:+.1f}%")
    c2.metric("Сдвиг медианы", f"{b.median() - a.median():+.2f}", f"{(b.median() / a.median() - 1) * 100:+.1f}%")
    c3.metric("Сдвиг std", f"{b.std() - a.std():+.2f}")

    quantiles = [0.05, 0.25, 0.5, 0.75, 0.95]
    table = pd.DataFrame({
        "квантиль": quantiles,
        "база": [a.quantile(q) for q in quantiles],
        "новая": [b.quantile(q) for q in quantiles],
    })
    table["разница"] = table["новая"] - table["база"]
    st.dataframe(table.style.format({"квантиль": "{:.2f}", "база": "{:.2f}", "новая": "{:.2f}", "разница": "{:+.2f}"}), width="stretch")
