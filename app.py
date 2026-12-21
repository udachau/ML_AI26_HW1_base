from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.ticker import FuncFormatter

st.set_page_config(page_title="Оценка автомобиля", layout="wide")
folder = Path(__file__).resolve().parent
if not (folder / "model.pickle").is_file() or not (folder / "eda.csv").is_file():
    st.error("Положите model.pickle и eda.csv рядом с app.py. Их создаёт последняя часть блокнота.")
    st.stop()


@st.cache_resource
def load_model():
    with open(folder / "model.pickle", "rb") as file:
        return pickle.load(file)


model = load_model()
data = pd.read_csv(folder / "eda.csv")
teal, brown = "#11766C", "#BD572E"
st.title("Оценка подержанного автомобиля")
st.caption("Учебная модель Ridge · Машины 1983–2020 годов выпуска · Цены в единицах исходных данных")
forecast, charts, weights = st.tabs(["Прогноз", "Данные", "Коэффициенты"])

with forecast:
    st.subheader("Характеристики автомобиля")
    with st.form("car"):
        left, right = st.columns(2)
        with left:
            year = st.number_input("Год выпуска", 1983, 2020, 2015)
            km = st.number_input("Пробег, км", 0, 2360457, 60000, step=1000)
            engine = st.number_input("Объём двигателя, см³", 624, 3604, 1498)
            power = st.number_input("Мощность, bhp", 0.1, 400.0, 100.0, step=1.0)
            mileage = st.number_input("Расстояние на единицу топлива, км/л или км/кг",
                                      0.1, 42.0, 18.0, step=0.1,
                                      help="Для бензина и дизеля укажите км/л, для газа — км/кг.")
        with right:
            fuel = st.selectbox("Топливо", ["Diesel", "Petrol", "CNG", "LPG"])
            transmission = st.selectbox("Коробка передач", ["Manual", "Automatic"],
                                        format_func={"Manual": "Механика", "Automatic": "Автомат"}.get)
            seller = st.selectbox("Продавец", ["Individual", "Dealer", "Trustmark Dealer"],
                                  format_func={"Individual": "Частное лицо", "Dealer": "Дилер",
                                               "Trustmark Dealer": "Дилер Trustmark"}.get)
            owners = {"First Owner": "Первый", "Second Owner": "Второй", "Third Owner": "Третий",
                      "Fourth & Above Owner": "Четвёртый или больше", "Test Drive Car": "Тест-драйв"}
            owner = st.selectbox("Владелец", list(owners), format_func=owners.get)
            seats = st.selectbox("Число мест", [2, 4, 5, 6, 7, 8, 9, 10, 14], index=2)
        submitted = st.form_submit_button("Оценить стоимость", type="primary")
    if submitted:
        car = pd.DataFrame([{
            "year": year, "km_driven": km, "fuel": fuel, "seller_type": seller,
            "transmission": transmission, "owner": owner, "mileage": mileage,
            "engine": engine, "max_power": power, "seats": seats
        }])
        st.session_state["last_car"] = car
    if "last_car" in st.session_state:
        saved_car = st.session_state["last_car"]
        price = model.predict(saved_car)[0]
        if price <= 0:
            st.warning("Модель дала неположительную цену. Проверьте значения. Надёжной оценки для этой машины нет.")
        else:
            st.metric("Прогноз цены", f"{price:,.0f}".replace(",", " "))
            st.caption("После изменения полей нажмите кнопку ещё раз.")
        if saved_car.at[0, "owner"] == "Test Drive Car" or saved_car.at[0, "seats"] in [2, 14]:
            st.warning("Таких примеров очень мало в обучении. Прогноз может сильно ошибаться.")
    st.info("На тесте 249 из 1 000 оценок отличались от реальной цены не более чем на 10%. "
            "Модель не учитывает марку и состояние автомобиля. Это учебный пример.")

with charts:
    st.subheader("Обучающая выборка после очистки")
    group = st.radio("Коробка передач", ["Все", "Механика", "Автомат"], horizontal=True)
    selection = {"Механика": "Manual", "Автомат": "Automatic"}
    portion = data if group == "Все" else data[data["transmission"] == selection[group]]
    left, right = st.columns(2)
    left.metric("Машин", f"{len(portion):,}".replace(",", " "))
    right.metric("Медианная цена", f"{portion['selling_price'].median():,.0f}".replace(",", " "))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    axes[0].hist(portion["selling_price"] / 1e6, bins=32, color=teal, edgecolor="white")
    axes[0].set(xlabel="Цена, млн", ylabel="Число машин", title="Распределение цен")
    axes[1].scatter(portion["max_power"], portion["selling_price"] / 1e6,
                    s=10, alpha=0.35, color=teal, linewidths=0)
    axes[1].set(xlabel="Мощность, bhp", ylabel="Цена, млн", title="Мощность и цена")
    st.pyplot(fig)
    plt.close(fig)
    st.caption("У более мощных машин цены обычно выше. Сравните медианы для двух типов коробки.")

with weights:
    st.subheader("Как признаки входят в прогноз")
    names = model.named_steps["prep"].get_feature_names_out()
    coef = pd.Series(model.named_steps["model"].coef_, index=names)
    numeric = ["year", "km_driven", "mileage", "engine", "max_power"]
    view = st.radio("Группа признаков", ["Числа", "Категории", "Все"], horizontal=True)
    if view == "Числа":
        coef = coef[numeric]
    elif view == "Категории":
        coef = coef.drop(numeric)
    coef = coef.sort_values()
    fig, ax = plt.subplots(figsize=(10, max(3.2, 0.39 * len(coef))), layout="constrained")
    ax.barh(coef.index, coef, color=[teal if value >= 0 else brown for value in coef])
    ax.axvline(0, color="0.3", linewidth=0.9)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x / 1000:,.0f}".replace(",", " ")))
    ax.set_xlabel("Изменение прогноза, тыс. единиц цены")
    st.pyplot(fig)
    plt.close(fig)
    st.write("Для чисел показан эффект прибавки одного стандартного отклонения при прочих равных. "
             "Для категории это разница с базовым вариантом в той же группе.")
    st.caption("Базовые варианты — CNG, Dealer, Automatic, First Owner и 2 места. "
               "У Test Drive Car всего четыре примера, поэтому его большой вес ненадёжен.")
    with st.expander("Показать значения коэффициентов"):
        st.dataframe(coef.rename("Вес").round(2).to_frame())