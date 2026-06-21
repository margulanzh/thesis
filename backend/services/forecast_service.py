"""
Forecast Service — Level 1
Адаптация level1_forecasting.py под backend.
Вся логика вычислений сохранена, matplotlib убран.
Возвращает JSON-совместимый словарь.
"""

import io
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings("ignore")


# ─── CONSTANTS ────────────────────────────────────────────────────────────────

N_FORECAST      = 12
N_SIMULATIONS   = 1000
RANDOM_SEED     = 42
PERCENTILE_LOW  = 10
PERCENTILE_HIGH = 90

MONTH_NAMES_EN = {
    1: "January", 2: "February", 3: "March",
    4: "April",   5: "May",      6: "June",
    7: "July",    8: "August",   9: "September",
    10: "October", 11: "November", 12: "December",
}

MONTH_SHORT_EN = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr",
    5: "May", 6: "Jun", 7: "Jul", 8: "Aug",
    9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}


# ─── STEP 1: LOAD DATA ────────────────────────────────────────────────────────

def load_data(file_bytes: bytes) -> pd.DataFrame:
    """
    Загружает исторические данные из байтов CSV файла.

    Ожидаемые колонки: month, month_num, year, period, t,
                       season, revenue, tourists_count, avg_check,
                       marketing_spend, operational_cost
    """
    df = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig")
    df = df.sort_values("t").reset_index(drop=True)

    required = {"t", "month_num", "year", "revenue", "period"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")
    if df["revenue"].isnull().any():
        raise ValueError("Missing values in revenue column")
    if (df["revenue"] <= 0).any():
        raise ValueError("Revenue values must be positive")

    return df


# ─── STEP 2: BUILD FEATURES ───────────────────────────────────────────────────

def build_features(t_vals: np.ndarray, month_vals: np.ndarray) -> np.ndarray:
    """
    Строит матрицу признаков для регрессии.

    Признаки:
        1.    t              — линейный тренд
        2-7.  Fourier (3)    — 3 гармоники для гладкой сезонности
        8-18. Month dummies  — 11 бинарных признаков (Feb..Dec, January=base)

    Гибрид Fourier + month dummies позволяет точно подогнать пик каждого
    месяца и значительно снижает MAPE для туристических данных с ~30x пиком.

    Returns:
        np.ndarray shape (n, 18)
    """
    sin1 = np.sin(2 * np.pi * month_vals / 12)
    cos1 = np.cos(2 * np.pi * month_vals / 12)
    sin2 = np.sin(4 * np.pi * month_vals / 12)
    cos2 = np.cos(4 * np.pi * month_vals / 12)
    sin3 = np.sin(6 * np.pi * month_vals / 12)
    cos3 = np.cos(6 * np.pi * month_vals / 12)
    dummies = np.column_stack([
        (month_vals == m).astype(float) for m in range(2, 13)
    ])
    return np.column_stack([t_vals, sin1, cos1, sin2, cos2, sin3, cos3, dummies])


# ─── STEP 3: TRAIN REGRESSION ─────────────────────────────────────────────────

def train_regression(df: pd.DataFrame) -> dict:
    """
    Обучает множественную линейную регрессию на log(revenue).

    Модель (в log-пространстве):
        log(Revenue) = β₀ + β₁·t
                          + β₂·sin(2πm/12) + β₃·cos(2πm/12)
                          + β₄·sin(4πm/12) + β₅·cos(4πm/12)
                          + β₆·sin(6πm/12) + β₇·cos(6πm/12)
                          + β₈·I(m=2) + ... + β₁₈·I(m=12)

    Log-трансформация переводит мультипликативную сезонность (~30x пик)
    в аддитивную, которую линейная регрессия аппроксимирует точнее.
    Предсказания конвертируются обратно через exp().
    """
    t_vals     = df["t"].values.astype(float)
    month_vals = df["month_num"].values.astype(float)
    y          = df["revenue"].values.astype(float)
    log_y      = np.log(y)

    X        = build_features(t_vals, month_vals)
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model        = LinearRegression()
    model.fit(X_scaled, log_y)

    log_pred     = model.predict(X_scaled)
    y_pred       = np.exp(log_pred)
    mape         = mean_absolute_percentage_error(y, y_pred) * 100
    residual_std = np.std(y - y_pred)

    return {
        "model":        model,
        "scaler":       scaler,
        "mape":         mape,
        "residual_std": residual_std,
        "y_pred":       y_pred,
    }


# ─── STEP 4: POINT FORECAST ───────────────────────────────────────────────────

def predict_future(reg: dict, last_t: int, last_month: int,
                   last_year: int, n_forecast: int = N_FORECAST) -> dict:
    """
    Строит точечный прогноз регрессии на n_forecast месяцев вперёд.
    """
    future_t      = []
    future_months = []
    future_labels = []
    future_short  = []

    m  = last_month
    yr = last_year

    for i in range(1, n_forecast + 1):
        m += 1
        if m > 12:
            m = 1
            yr += 1
        future_t.append(last_t + i)
        future_months.append(m)
        future_labels.append(f"{MONTH_NAMES_EN[m]} {yr}")
        future_short.append(f"{MONTH_SHORT_EN[m]} {yr}")

    X_fut    = build_features(
        np.array(future_t, float),
        np.array(future_months, float)
    )
    X_scaled = reg["scaler"].transform(X_fut)
    values   = np.exp(reg["model"].predict(X_scaled)).tolist()

    return {
        "values":       [round(v, 0) for v in values],
        "months":       future_labels,
        "months_short": future_short,
    }


# ─── STEP 5: MONTE CARLO ──────────────────────────────────────────────────────

def monte_carlo(base_forecast: list, residual_std: float,
                n_sim: int = N_SIMULATIONS,
                seed: int = RANDOM_SEED) -> np.ndarray:
    """
    Запускает Monte Carlo симуляцию для оценки неопределённости прогноза.

    Revenue_sim(m) = base_forecast(m) * (1 + N(0, σ_rel))
    σ_rel = residual_std / mean(base_forecast)
    """
    np.random.seed(seed)
    base      = np.array(base_forecast)
    sigma_rel = residual_std / np.mean(base)

    noise       = np.random.normal(1.0, sigma_rel, size=(n_sim, len(base)))
    simulations = base[np.newaxis, :] * noise

    return np.maximum(simulations, 0)


# ─── STEP 6: EXTRACT SCENARIOS ────────────────────────────────────────────────

def extract_scenarios(simulations: np.ndarray) -> dict:
    """
    Формирует 3 сценария на основе перцентилей симуляций.

        Pessimistic : P10
        Base        : P50 (медиана)
        Optimistic  : P90
    """
    def pct(p):
        return [round(v, 0) for v in np.percentile(simulations, p, axis=0).tolist()]

    return {
        "pessimistic": pct(PERCENTILE_LOW),
        "base":        pct(50),
        "optimistic":  pct(PERCENTILE_HIGH),
    }


# ─── STEP 7: VALIDATION ───────────────────────────────────────────────────────

def compute_validation(df: pd.DataFrame) -> dict | None:
    """
    Out-of-sample validation: trains on all years except the last,
    predicts the last year. Returns data for two validation charts.
    """
    all_years = sorted(df["year"].unique())
    if len(all_years) < 2:
        return None

    test_year  = int(all_years[-1])
    df_train   = df[df["year"] < test_year].copy()
    df_test    = df[df["year"] == test_year].copy()

    X_train  = build_features(
        df_train["t"].values.astype(float),
        df_train["month_num"].values.astype(float),
    )
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    model    = LinearRegression()
    model.fit(X_scaled, np.log(df_train["revenue"].values.astype(float)))

    X_test = build_features(
        df_test["t"].values.astype(float),
        df_test["month_num"].values.astype(float),
    )
    y_real = df_test["revenue"].values.astype(float)
    y_pred = np.exp(model.predict(scaler.transform(X_test)))

    mape = mean_absolute_percentage_error(y_real, y_pred) * 100
    mae  = float(np.mean(np.abs(y_real - y_pred)))

    train_years_str = f"{all_years[0]}–{all_years[-2]}"
    months_short    = [MONTH_SHORT_EN[int(r["month_num"])] for _, r in df_test.iterrows()]
    errors_pct      = [
        round((float(y_pred[i]) - float(y_real[i])) / float(y_real[i]) * 100, 2)
        for i in range(len(y_real))
    ]

    return {
        "test_year":           test_year,
        "train_years":         train_years_str,
        "out_of_sample_mape":  round(mape, 2),
        "out_of_sample_mae":   round(mae, 0),
        "months_short":        months_short,
        "actual":              [round(float(v), 0) for v in y_real],
        "predicted":           [round(float(v), 0) for v in y_pred],
        "errors_pct":          errors_pct,
    }


# ─── MAIN SERVICE FUNCTION ────────────────────────────────────────────────────

def run_forecast(file_bytes: bytes) -> dict:
    """
    Полный pipeline Level 1.

    Принимает байты CSV файла, возвращает JSON-совместимый словарь
    со всеми данными для фронтенда.

    Parameters:
        file_bytes — содержимое загруженного CSV файла

    Returns:
        {
            "model_error": float,           MAPE модели (%)
            "model_quality": str,           "Excellent" / "Good" / "Satisfactory"
            "forecast_months": list[str],   ["January 2026", ...]
            "forecast_months_short": list[str], ["Jan 2026", ...]
            "forecast_base": list[float],   точечный прогноз регрессии
            "scenarios": {
                "pessimistic": list[float],
                "base":        list[float],
                "optimistic":  list[float],
            },
            "annual_totals": {
                "pessimistic": float,
                "base":        float,
                "optimistic":  float,
            },
            "historical": {
                "periods":  list[str],      метки месяцев истории
                "revenue":  list[float],    фактическая выручка
                "fitted":   list[float],    предсказания регрессии на истории
            },
            "monte_carlo": {
                "p10": list[float],         P10 по месяцам
                "p25": list[float],         P25 по месяцам
                "p75": list[float],         P75 по месяцам
                "p90": list[float],         P90 по месяцам
                "first_month_distribution": list[float],  1000 симуляций для 1-го мес.
            },
        }
    """
    # 1. Загрузка данных
    df = load_data(file_bytes)

    # 2. Обучение регрессии
    reg = train_regression(df)

    # 3. Точечный прогноз
    last_row = df.iloc[-1]
    forecast = predict_future(
        reg,
        last_t     = int(last_row["t"]),
        last_month = int(last_row["month_num"]),
        last_year  = int(last_row["year"]),
    )

    # 4. Monte Carlo
    sims = monte_carlo(forecast["values"], reg["residual_std"])

    # 5. Сценарии
    scenarios = extract_scenarios(sims)

    # 6. Качество модели
    mape    = round(reg["mape"], 2)
    quality = "Excellent" if mape < 10 else "Good" if mape < 20 else "Satisfactory"

    # 7. Исторические данные для графика (period метки из CSV)
    historical_periods = df["period"].tolist()
    historical_revenue = [round(v, 0) for v in df["revenue"].tolist()]
    historical_fitted  = [round(v, 0) for v in reg["y_pred"].tolist()]

    # 8. Monte Carlo bands (для ribbon на графике)
    def pct_list(p):
        return [round(v, 0) for v in np.percentile(sims, p, axis=0).tolist()]

    return {
        "model_error":   mape,
        "model_quality": quality,

        "forecast_months":       forecast["months"],
        "forecast_months_short": forecast["months_short"],
        "forecast_base":         forecast["values"],

        "scenarios": {
            "pessimistic": scenarios["pessimistic"],
            "base":        scenarios["base"],
            "optimistic":  scenarios["optimistic"],
        },

        "annual_totals": {
            "pessimistic": round(sum(scenarios["pessimistic"]), 0),
            "base":        round(sum(scenarios["base"]),        0),
            "optimistic":  round(sum(scenarios["optimistic"]),  0),
        },

        "historical": {
            "periods": historical_periods,
            "revenue": historical_revenue,
            "fitted":  historical_fitted,
        },

        "monte_carlo": {
            "p10": pct_list(10),
            "p25": pct_list(25),
            "p75": pct_list(75),
            "p90": pct_list(90),
            # Распределение первого прогнозного месяца (для гистограммы)
            "first_month_distribution": [
                round(v, 0) for v in sims[:, 0].tolist()
            ],
        },

        "validation": compute_validation(df),
    }
