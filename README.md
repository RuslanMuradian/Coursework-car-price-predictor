# Car Price Prediction — Курсова робота

Прогнозування ціни вживаного автомобіля за його характеристиками
за допомогою багатошарового перцептрона (MLP).

---

## Датасет

- **Джерело:** Kaggle — Automotive Price Prediction Dataset
- **Посилання:** https://www.kaggle.com/datasets/metawave/vehicle-price-prediction
- **Розмір:** 1 000 000 записів, 20 ознак
- **Ліцензія:** CC0 (Public Domain)

---

## Результати моделі (на тестовій вибірці)

| Метрика | Значення    |
|---------|-------------|
| MAE     | $1,003.48   |
| RMSE    | $1,522.08   |
| R²      | 0.9857      |
| MAPE    | 5.33%       |

---

## Структура проєкту

```text
car_price_project/
│
├── data/
│   └── vehicle_price_prediction.csv
│
├── models/
│   ├── car_price_model.keras
│   └── scaler.pkl
│
├── plots/
│   ├── price_distribution.png
│   ├── correlation_matrix.png
│   ├── categorical_analysis.png
│   ├── numeric_vs_price.png
│   ├── makes_analysis.png
│   ├── data_split.png
│   ├── model_architecture.png
│   ├── training_history.png
│   ├── predictions_vs_actual.png
│   ├── residuals.png
│   ├── feature_importance.png
│   └── best_worst_predictions.png
│
├── car_price_notebook.ipynb
├── app.py
├── requirements.txt
└── README.md
```

## Встановлення залежностей

```bash
pip install -r requirements.txt
```

---

## Запуск застосунку

```bash
streamlit run app.py
```

Відкрити у браузері: http://localhost:8501

---

## Відтворення навчання

Відкрити та виконати всі клітинки:

```bash
jupyter notebook car_price_notebook.ipynb
```

---

## Технічний стек

- Python 3.10+
- TensorFlow / Keras
- Scikit-learn
- Pandas, NumPy
- Matplotlib, Seaborn
- Plotly
- Streamlit