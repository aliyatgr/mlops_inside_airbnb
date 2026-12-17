from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Inside Airbnb. Предсказание цены жилья", layout="wide")
st.title("Inside Airbnb. Предсказание цены жилья")
st.caption("Прогноз цены за ночь в фунтах. Сравниваем объявления из двух выборок.")

st.sidebar.header("Данные")
st.sidebar.write("Можно заменить любую выборку своим CSV со столбцом predicted_price.")
base_file = st.sidebar.file_uploader("Базовая выборка (июнь)", type=["csv"])
new_file = st.sidebar.file_uploader("Новая выборка (сентябрь)", type=["csv"])


def read_prices(uploaded, filename):
    source = uploaded if uploaded is not None else Path(__file__).with_name(filename)
    try:
        df = pd.read_csv(source)
    except (OSError, ValueError):
        st.error(f"Не удалось прочитать {source.name}. Проверьте формат CSV.")
        st.stop()

    if "predicted_price" not in df.columns:
        st.error(f"В файле {source.name} нет столбца predicted_price.")
        st.stop()

    prices = pd.to_numeric(df["predicted_price"], errors="coerce")
    if prices.empty or not prices.between(0, float("inf"), inclusive="left").all():
        st.error(f"В {source.name} нужны числовые прогнозы без пропусков и отрицательных цен.")
        st.stop()
    return prices


base = read_prices(base_file, "predictions_june.csv")
new = read_prices(new_file, "predictions_september.csv")
base_name = "Июнь" if base_file is None else "Базовая"
new_name = "Сентябрь" if new_file is None else "Новая"

left, right = st.columns(2)
for column, name, prices in [(left, base_name, base), (right, new_name, new)]:
    with column:
        st.subheader(name)
        c1, c2, c3 = st.columns(3)
        c1.metric("Объявлений", len(prices))
        c2.metric("Средняя цена", f"£{prices.mean():.2f}")
        c3.metric("Медиана", f"£{prices.median():.2f}")

st.subheader("Распределение прогнозов по цене за ночь")

# в выборках разное кол-во объявлений, поэтому сравним доли
bins = [0, 100, 200, 300, 400, 500, 750, float("inf")]
labels = ["0–100", "100–200", "200–300", "300–400", "400–500", "500–750", "750+"]


def price_shares(prices):
    groups = pd.cut(prices, bins, labels=labels, right=False)
    return groups.value_counts(normalize=True, sort=False) * 100


hist = pd.DataFrame({base_name: price_shares(base), new_name: price_shares(new)})
hist.index = labels
difference = hist[new_name] - hist[base_name]

fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
hist.plot.barh(ax=left, color=["#3776b6", "#ed9341"], width=0.75)
left.invert_yaxis()
left.set_title("Доля объявлений, %")
left.set_ylabel("Цена за ночь, £")
left.set_xlim(0, hist.max().max() * 1.22)
left.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncol=2, frameon=False)
for bars in left.containers:
    left.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)

colors = ["#3776b6" if value < 0 else "#ed9341" for value in difference]
bars = right.barh(labels, difference, color=colors, height=0.5)
right.set_title("Изменение доли, п. п.")
right.axvline(0, color="grey", linewidth=1)
limit = max(difference.abs().max() * 1.3, 0.01)
right.set_xlim(-limit, limit)
right.bar_label(bars, fmt="%.2f", padding=4)

for ax in (left, right):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks([])

fig.tight_layout(pad=1.5)
st.pyplot(fig)
plt.close(fig)
st.caption(f"Справа – разница в процентных пунктах ({new_name.lower()} минус {base_name.lower()}).")

st.subheader("Разброс прогнозов")
st.caption("Толстая полоса охватывает средние 50% прогнозов, тонкая – средние 80%. Точка показывает медиану.")

fig, ax = plt.subplots(figsize=(13, 2.6))
left, right = st.columns(2)
for y, name, prices, color, column in [
    (1, base_name, base, "#3776b6", left),
    (0, new_name, new, "#ed9341", right)
]:
    p10, p25, median, p75, p90 = prices.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
    ax.hlines(y, p10, p90, color=color, linewidth=2)
    ax.hlines(y, p25, p75, color=color, linewidth=16)
    ax.scatter(median, y, color="white", edgecolor=color, s=90, zorder=3)
    column.write(f"**{name}** · У половины объявлений прогноз от £{p25:.2f} до £{p75:.2f}. "
                 f"Порог для самых дорогих 10% – £{p90:.2f}.")

ax.set_yticks([1, 0], [base_name, new_name])
ax.set_ylim(-0.5, 1.5)
ax.set_xlabel("Цена за ночь, £")
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)
