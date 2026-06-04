import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import pickle
import plotly.graph_objects as go

st.set_page_config(
    page_title='Car Price Predictor ML',
    page_icon='🚗',
    layout='centered'
)

st.markdown("""
<style>
    /* Стилізація головної метрики (ціни) */
    div[data-testid="stMetricValue"] {
        font-size: 3.5rem !important;
        color: #0D9488 !important; /* Стильний бірюзовий колір */
        font-weight: 800 !important;
    }
    /* Стилізація кнопки */
    div[data-testid="stButton"] button {
        background: linear-gradient(135deg, #0D9488 0%, #0F766E 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        transition: all 0.3s ease;
    }
    div[data-testid="stButton"] button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(13, 148, 136, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------
# Завантаження моделi та scaler
# -------------------------------------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model('models/car_price_model.keras')
    with open('models/scaler.pkl', 'rb') as f:
        data = pickle.load(f)
    return model, data['scaler'], data['feature_names']

model, scaler, feature_names = load_model()

# -------------------------------------------------------
# Шапка застосунку
# -------------------------------------------------------
st.title('🚗 ML Car Price Predictor')
st.markdown('Інтелектуальна система оцінки вартості вживаних автомобілів на базі нейронної мережі **(Багатошаровий перцептрон)**.')
st.divider()

# -------------------------------------------------------
# Форма введення даних
# -------------------------------------------------------
with st.container():
    col1, col2 = st.columns(2)

    with col1:
        st.subheader('📌 Основнi параметри')
        make = st.selectbox('Марка автомобiля', sorted([
            'Toyota', 'Honda', 'Ford', 'Chevrolet', 'BMW',
            'Mercedes-Benz', 'Audi', 'Volkswagen', 'Hyundai',
            'Nissan', 'Subaru', 'Lexus', 'Jeep', 'Dodge',
            'Mazda', 'Kia', 'Volvo', 'Cadillac', 'GMC', 'Ram'
        ]))
        year = st.slider('Рiк випуску', 1990, 2024, 2018)
        mileage = st.number_input('Пробiг (милi)', min_value=0, max_value=300000, value=50000, step=1000)
        engine_hp = st.number_input('Потужнiсть двигуна (к.с.)', min_value=50, max_value=1000, value=180, step=10)
        owner_count = st.slider('Кiлькiсть власникiв', 1, 5, 1)

    with col2:
        st.subheader('⚙️ Технічний стан')
        transmission = st.selectbox('Трансмiсiя', ['Automatic', 'Manual', 'CVT'])
        fuel_type = st.selectbox('Тип пального', ['Gasoline', 'Diesel', 'Hybrid', 'Electric'])
        drivetrain = st.selectbox('Привiд', ['FWD', 'RWD', 'AWD', '4WD'])
        body_type = st.selectbox('Тип кузова', sorted(['Sedan', 'SUV', 'Truck', 'Coupe', 'Hatchback', 'Van', 'Wagon', 'Convertible']))
        seller_type = st.selectbox('Тип продавця', ['Dealer', 'Private'])
        condition = st.select_slider('Стан автомобiля', options=['Poor', 'Fair', 'Good', 'Excellent'], value='Good')
        has_accident = st.radio('Iсторiя ДТП', ['Немає', 'Є'], horizontal=True)

st.divider()

# -------------------------------------------------------
# Кнопка прогнозу та обробка
# -------------------------------------------------------
if st.button('🚀 Розрахувати ринкову вартість', use_container_width=True):

    with st.spinner('Нейронна мережа аналізує дані...'):
        # --- Розрахунок похiдних ознак ---
        vehicle_age      = 2024 - year
        mileage_per_year = mileage / (vehicle_age + 1)
        brand_popularity = 0.04   # середнє значення з датасету
        age_squared      = vehicle_age ** 2
        log_mileage      = np.log1p(mileage)
        km_per_year      = mileage / (vehicle_age + 1)
        has_accident_val = 1 if has_accident == 'Є' else 0

        # --- Збираємо базовi числовi ознаки ---
        input_dict = {
            'year':             year,
            'mileage':          mileage,
            'engine_hp':        engine_hp,
            'owner_count':      owner_count,
            'vehicle_age':      vehicle_age,
            'mileage_per_year': mileage_per_year,
            'brand_popularity': brand_popularity,
            'has_accident':     has_accident_val,
            'age_squared':      age_squared,
            'log_mileage':      log_mileage,
            'km_per_year':      km_per_year,
        }

        # --- One-Hot кодування ---
        for cat_name, val in [('make', make), ('transmission', transmission), 
                              ('fuel_type', fuel_type), ('drivetrain', drivetrain), 
                              ('body_type', body_type), ('seller_type', seller_type), 
                              ('condition', condition)]:
            cols = [c for c in feature_names if c.startswith(f'{cat_name}_')]
            for col in cols:
                input_dict[col] = 1 if col == f'{cat_name}_{val}' else 0

        # --- Формуємо вектор ---
        input_vector = [input_dict.get(f, 0) for f in feature_names]
        input_array  = np.array([input_vector], dtype=np.float32)
        input_scaled = scaler.transform(input_array)

        # --- Прогноз ---
        pred_log = model.predict(input_scaled, verbose=0)[0][0]
        price    = np.expm1(pred_log)

        price_low  = price * (1 - 0.0533)
        price_high = price * (1 + 0.0533)

    # ==========================================
    # ВІЗУАЛІЗАЦІЯ РЕЗУЛЬТАТУ
    # ==========================================
    st.markdown("### 📊 Результати оцінки")
    
    res_col1, res_col2 = st.columns([1, 2])
    
    with res_col1:
        st.metric(label="Прогнозована ринкова ціна", value=f"${price:,.0f}")
        st.caption(f"Діапазон (MAPE 5.33%): **${price_low:,.0f} - ${price_high:,.0f}**")

    with res_col2:
        # Інтерактивний Gauge Chart (Спідометр)
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = price,
            number = {'prefix': "$", 'valueformat': ",.0f", 'font': {'size': 40, 'color': '#0D9488'}},
            domain = {'x': [0, 1], 'y': [0, 1]},
            gauge = {
                'axis': {'range': [None, max(80000, price*1.2)], 'tickwidth': 1, 'tickcolor': "darkblue"},
                'bar': {'color': "#0D9488"},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "#e2e8f0",
                'steps': [
                    {'range': [0, 20000], 'color': '#f1f5f9'},
                    {'range': [20000, 50000], 'color': '#e2e8f0'},
                    {'range': [50000, 150000], 'color': '#cbd5e1'}],
            }
        ))
        fig.update_layout(height=250, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig, use_container_width=True)

    # --- Аналітичні інсайти ---
    if mileage_per_year > 15000:
        st.warning(f"⚠️ **Висока інтенсивність використання:** Авто проходило в середньому **{mileage_per_year:,.0f} миль/рік**. Це вище норми і суттєво знижує прогнозовану вартість.")
    elif mileage_per_year < 5000:
        st.success(f"✨ **Гаражне зберігання:** Авто використовувалося дуже рідко (в середньому **{mileage_per_year:,.0f} миль/рік**), що позитивно впливає на його залишкову вартість.")

    st.info("💡 **Інсайт моделі:** Аналіз (Permutation Importance) показав, що найбільший вплив на формування цієї ціни склали потужність двигуна, вік авто та його загальний пробіг.")

# -------------------------------------------------------
# Iнформацiя про модель та Disclaimer
# -------------------------------------------------------
st.divider()
with st.expander('ℹ️ Iнформацiя про модель та метрики'):
    st.markdown('''
    **Архiтектура:** Багатошаровий перцептрон (MLP: 512 -> 256 -> 128 -> 64 -> 32 -> 16 -> 1)

    **Набір даних:** Automotive Price Prediction Dataset (Kaggle)
    — 1 000 000 записiв, з яких 200 000 використано для навчання.

    **Метрики на тестовiй вибiрцi (згідно зі звітом):**
    - MAE: **$1,003.48**
    - RMSE: **$1,522.08**
    - R²: **0.9857**
    - MAPE: **5.33%**

    **Стек технологій:** Python, TensorFlow / Keras, Scikit-learn, Plotly, Streamlit
    ''')

st.caption('''
⚠️ **Академічне застереження:** Цей застосунок розроблено в рамках курсової роботи. 
Модель не враховує регіональні відмінності в ціноутворенні, наявність тюнінгу або приховані технічні дефекти.
''')