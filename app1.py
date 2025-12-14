import streamlit as st  # импортирую Streamlit для интерфейса веб-приложения
import pandas as pd  # импортирую pandas для работы с DataFrame
import joblib  # импортирую joblib для загрузки сохранённых объектов (модель, scaler, списки колонок)

model = joblib.load("model.pkl")  # загружаю обученную модель (GradientBoostingClassifier)
scaler = joblib.load("scaler.pkl")  # загружаю StandardScaler для масштабирования числовых признаков
ohe_columns = joblib.load("ohe_columns.pkl")  # загружаю список колонок после one-hot (как при обучении)
num_features = joblib.load("num_columns.pkl")  # загружаю список числовых признаков (как при обучении)

st.set_page_config(  # задаю настройки страницы приложения
    page_title="Прогноз дохода > 50K",  # заголовок вкладки браузера
    page_icon="🎄",  # иконка вкладки браузера
    layout="centered"  # выравнивание контента по центру
)

st.markdown(  # добавляю кастомные CSS-стили
    """
    <style>
      .block-container {max-width: 900px; padding-top: 1.5rem;}
      .stButton>button {width: 100%; border-radius: 14px; font-weight: 600;}
      .stSelectbox>div>div, .stNumberInput>div>div>input {border-radius: 12px;}
    </style>
    """,
    unsafe_allow_html=True  # разрешаю вставку HTML/CSS
)

st.image("header.jpeg", width="stretch")  # вывожу верхнюю картинку (из файла header.jpeg)

st.title("Прогноз дохода: больше или меньше 50K? 🎄")  # заголовок приложения

st.write("Введите данные и узнайте вероятность дохода выше $50 000 в год.")  # короткое пояснение о назначении анкеты
st.header("Ваши данные:")  # заголовок блока с вводом данных пользователем

st.divider()  # рисую разделительную линию

fnlwgt_default = 177937  # фиксированное значение веса наблюдения (признак есть в модели, но пользователю не показываем)

workclass_map = {  # словарь: русская подпись - значение категории, которое понимает модель
    "Частный сектор (Private)": "Private",
    "ИП без регистрации компании (Self-emp-not-inc)": "Self-emp-not-inc",
    "ИП с компанией (Self-emp-inc)": "Self-emp-inc",
    "Федеральные гос. органы (Federal-gov)": "Federal-gov",
    "Местные органы (Local-gov)": "Local-gov",
    "Региональные органы (State-gov)": "State-gov",
    "Без оплаты (Without-pay)": "Without-pay",
    "Никогда не работал(а) (Never-worked)": "Never-worked",
}

education_map = {  # словарь: русская подпись - значение категории образования
    "Оконченная школа (HS-grad)": "HS-grad",
    "Колледж (Some-college)": "Some-college",
    "Бакалавриат (Bachelors)": "Bachelors",
    "Магистратура (Masters)": "Masters",
    "Ассоц. степень (академ.) (Assoc-acdm)": "Assoc-acdm",
    "Ассоц. степень (проф.) (Assoc-voc)": "Assoc-voc",
    "Проф. школа (Prof-school)": "Prof-school",
    "Докторантура (Doctorate)": "Doctorate",
    "10 класс (10th)": "10th",
    "11 класс (11th)": "11th",
    "12 класс (12th)": "12th",
    "9 класс (9th)": "9th",
    "1–4 класс (1st-4th)": "1st-4th",
    "5–6 класс (5th-6th)": "5th-6th",
    "7–8 класс (7th-8th)": "7th-8th",
    "Дошкольное (Preschool)": "Preschool",
}

marital_map = {  # словарь: русская подпись - значение семейного положения
    "Разведён(а) (Divorced)": "Divorced",
    "Женат/замужем (AF spouse) (Married-AF-spouse)": "Married-AF-spouse",
    "Женат/замужем (гражд. брак) (Married-civ-spouse)": "Married-civ-spouse",
    "Супруг(а) отсутствует (Married-spouse-absent)": "Married-spouse-absent",
    "Никогда не был(а) в браке (Never-married)": "Never-married",
    "Раздельно (Separated)": "Separated",
    "Вдовец/вдова (Widowed)": "Widowed",
}

occupation_map = {  # словарь: русская подпись - значение профессии
    "Техподдержка (Tech-support)": "Tech-support",
    "Ремесло/ремонт (Craft-repair)": "Craft-repair",
    "Сервис (Other-service)": "Other-service",
    "Продажи (Sales)": "Sales",
    "Руководитель (Exec-managerial)": "Exec-managerial",
    "Проф. специалист (Prof-specialty)": "Prof-specialty",
    "Уборка/обслуживание (Handlers-cleaners)": "Handlers-cleaners",
    "Оператор/инспектор (Machine-op-inspct)": "Machine-op-inspct",
    "Админ. работа (Adm-clerical)": "Adm-clerical",
    "С/х и рыболовство (Farming-fishing)": "Farming-fishing",
    "Транспорт (Transport-moving)": "Transport-moving",
    "Дом. персонал (Priv-house-serv)": "Priv-house-serv",
    "Охрана (Protective-serv)": "Protective-serv",
    "Армия (Armed-Forces)": "Armed-Forces",
}

relationship_map = {  # словарь: русская подпись - значение семейной роли
    "Жена (Wife)": "Wife",
    "Свой ребёнок (Own-child)": "Own-child",
    "Муж (Husband)": "Husband",
    "Не в семье (Not-in-family)": "Not-in-family",
    "Другой родственник (Other-relative)": "Other-relative",
    "Не женат/не замужем (Unmarried)": "Unmarried",
}

race_map = {  # словарь: русская подпись - значение расы
    "Белый (White)": "White",
    "Чёрный (Black)": "Black",
    "Азиат/тихоокеанский регион (Asian-Pac-Islander)": "Asian-Pac-Islander",
    "Коренной американец (Amer-Indian-Eskimo)": "Amer-Indian-Eskimo",
    "Другое (Other)": "Other",
}

sex_map = {"Мужской (Male)": "Male", "Женский (Female)": "Female"}  # словарь: русская подпись - значение пола

with st.container(border=True):  # создаю контейнер с рамкой для числовых полей
    c1, c2 = st.columns(2)  # делю контейнер на две колонки
    with c1:  # левая колонка
        age = st.number_input("Возраст", 18, 90, 18, 1)  # ввод возраста (целое число)
        education_num = st.number_input("Уровень образования (числом)", 1, 16, 10, 1)  # ввод education-num (целое)
        hours_per_week = st.number_input("Часов работы в неделю", 1, 80, 40, 1)  # ввод hours-per-week (целое)
    with c2:  # правая колонка
        capital_gain = st.number_input("Прирост капитала ($)", 0, 100000, 0, 1)  # ввод capital-gain (целое)
        capital_loss = st.number_input("Убыток капитала ($)", 0, 10000, 0, 1)  # ввод capital-loss (целое)

with st.container(border=True):  # создаю контейнер с рамкой для категориальных полей
    c1, c2 = st.columns(2)  # делю контейнер на две колонки
    with c1:  # левая колонка
        workclass = st.selectbox("Тип занятости", list(workclass_map.keys()))  # выбор workclass (русские подписи)
        education = st.selectbox("Образование", list(education_map.keys()))  # выбор education
        marital_status = st.selectbox("Семейное положение", list(marital_map.keys()))  # выбор marital-status
        occupation = st.selectbox("Профессия", list(occupation_map.keys()))  # выбор occupation
    with c2:  # правая колонка
        relationship = st.selectbox("Семейная роль", list(relationship_map.keys()))  # выбор relationship
        race = st.selectbox("Раса", list(race_map.keys()))  # выбор race
        sex = st.selectbox("Пол", list(sex_map.keys()))  # выбор sex

st.divider()  # разделительная линия перед кнопкой

if st.button("Сделать предсказание"):  # если пользователь нажал кнопку
    input_data = {  # собираем введённые значения в словарь с ИМЕНАМИ ПРИЗНАКОВ, как в обучении
        "age": age,  # возраст
        "fnlwgt": fnlwgt_default,  # вес наблюдения (фиксирую, т.к. пользователю не показываем)
        "education-num": education_num,  # education-num
        "capital-gain": capital_gain,  # capital-gain
        "capital-loss": capital_loss,  # capital-loss
        "hours-per-week": hours_per_week,  # hours-per-week
        "workclass": workclass_map[workclass],  # перевожу выбранную русскую подпись в значение категории модели
        "education": education_map[education],  # перевожу education
        "marital-status": marital_map[marital_status],  # перевожу marital-status
        "occupation": occupation_map[occupation],  # перевожу occupation
        "relationship": relationship_map[relationship],  # перевожу relationship
        "race": race_map[race],  # перевожу race
        "sex": sex_map[sex],  # перевожу sex
    }

    df = pd.DataFrame([input_data])  # создаю DataFrame из одной строки (одного пользователя)

    df[num_features] = scaler.transform(df[num_features])  # масштабирую только те числовые колонки, что были при обучении

    df_ohe = pd.get_dummies(df)  # one-hot кодирую категориальные признаки

    for col in ohe_columns:  # прохожу по всем колонкам, которые были при обучении one-hot
        if col not in df_ohe.columns:  # если какой-то колонки нет (категория не встретилась)
            df_ohe[col] = 0  # добавляю её и заполняю нулями

    df_ohe = df_ohe.reindex(columns=model.feature_names_in_, fill_value=0)  # привожу столбцы к точному виду, как при fit()

    proba = model.predict_proba(df_ohe)[0, 1]  # считаю вероятность класса 1 (доход > 50K)

    st.subheader("Результат")  # заголовок блока результата
    st.metric("Вероятность дохода > 50K", f"{proba:.2f}")  # вывожу метрику вероятности
    st.progress(float(proba))  # показываю прогресс-бар вероятности

    if proba >= 0.5:  # если вероятность >= 0.5
        st.success("🎉 Доход с высокой вероятностью превышает $50K")  # показываю сообщение
        st.balloons()  # запускаем шарики только в случае дохода > 50K
    else:  # иначе
        st.info("💼 Доход, скорее всего, не превышает $50K")  # показываю сообщение
