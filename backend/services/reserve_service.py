"""
Reserve Service — Level 3
Адаптация level3_reserve.py под backend.
Matplotlib убран; симуляции возвращаются в виде гистограмм для фронтенда.
"""

import io
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

SCENARIOS = ["pessimistic", "base", "optimistic"]
N_SIMULATIONS   = 1000
RANDOM_SEED     = 42
CVAR_PERCENTILE = 90
SEASONAL_THRESHOLD_PCT = 0.30

DAMAGE_RANGES = {
    "Low":      (0.05, 0.15),
    "Medium":   (0.15, 0.35),
    "High":     (0.35, 0.60),
    "Critical": (0.60, 1.00),
}

RISK_KEYS = ["cancellation", "seasonal", "currency", "force_majeure"]


# ─── STEP 2A: CANCELLATION RISK ──────────────────────────────────────────────

def assess_cancellation_risk(csv_bytes: bytes) -> dict:
    """
    Оценивает риск отмены туров из исторических данных.

    Ожидаемые колонки CSV:
        year, month_num, total_bookings, total_cancellations, cancellation_losses
    """
    df = pd.read_csv(io.BytesIO(csv_bytes), encoding="utf-8-sig")

    required = {"total_bookings", "total_cancellations", "cancellation_losses"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"cancellations CSV missing columns: {missing}")

    df = df[df["total_bookings"] > 0].copy()
    df["cancel_rate"]      = df["total_cancellations"] / df["total_bookings"]
    df["loss_per_booking"] = df["cancellation_losses"]  / df["total_bookings"]

    mean_cancel_rate      = float(df["cancel_rate"].mean())
    std_cancel_rate       = float(df["cancel_rate"].std())
    mean_loss_per_booking = float(df["loss_per_booking"].mean())

    q25, q50, q75 = df["loss_per_booking"].quantile([0.25, 0.50, 0.75])
    if mean_loss_per_booking <= q25:
        damage_level = "Low"
    elif mean_loss_per_booking <= q50:
        damage_level = "Medium"
    elif mean_loss_per_booking <= q75:
        damage_level = "High"
    else:
        damage_level = "Critical"

    return {
        "probability":  round(mean_cancel_rate, 4),
        "damage_level": damage_level,
        "damage_range": list(DAMAGE_RANGES[damage_level]),
        "details": {
            "mean_cancel_rate":      round(mean_cancel_rate, 4),
            "std_cancel_rate":       round(std_cancel_rate, 4),
            "mean_loss_per_booking": round(mean_loss_per_booking, 2),
        },
    }


# ─── STEP 2B: SEASONAL RISK ───────────────────────────────────────────────────

def assess_seasonal_risk(level1_bytes: bytes, fixed_monthly: float = 0.0) -> dict:
    """
    Оценивает сезонный риск из исторических данных Level 1.

    Месяц — «мёртвый сезон», если revenue < 30% от среднегодовой выручки.

    Ожидаемые колонки CSV:
        year, month_num, revenue (обязательные)
    """
    df = pd.read_csv(io.BytesIO(level1_bytes), encoding="utf-8-sig")

    if "revenue" not in df.columns or "year" not in df.columns:
        raise ValueError("Level 1 CSV missing required columns: 'year', 'revenue'")

    df["annual_avg"] = df.groupby("year")["revenue"].transform("mean")
    df["threshold"]  = df["annual_avg"] * SEASONAL_THRESHOLD_PCT
    df["is_dead"]    = df["revenue"] < df["threshold"]

    probability   = float(df["is_dead"].mean())
    dead_df       = df[df["is_dead"]]
    dead_months   = (sorted(dead_df["month_num"].unique().tolist())
                     if "month_num" in df.columns else [])
    mean_rev_dead = float(dead_df["revenue"].mean()) if len(dead_df) > 0 else 0.0
    threshold_avg = float(df["threshold"].mean())

    if fixed_monthly > 0:
        uncovered_pct = max(0.0, (fixed_monthly - mean_rev_dead) / fixed_monthly)
    else:
        uncovered_pct = max(0.0, (threshold_avg - mean_rev_dead) / threshold_avg)

    if uncovered_pct <= 0.15:
        damage_level = "Low"
    elif uncovered_pct <= 0.35:
        damage_level = "Medium"
    elif uncovered_pct <= 0.60:
        damage_level = "High"
    else:
        damage_level = "Critical"

    return {
        "probability":  round(probability, 4),
        "damage_level": damage_level,
        "damage_range": list(DAMAGE_RANGES[damage_level]),
        "details": {
            "dead_months":       dead_months,
            "mean_revenue_dead": round(mean_rev_dead, 0),
            "threshold":         round(threshold_avg, 0),
            "uncovered_pct":     round(uncovered_pct, 4),
        },
    }


# ─── STEP 2C: CURRENCY RISK (hardcoded) ──────────────────────────────────────

def assess_currency_risk() -> dict:
    """
    Параметры валютного риска KZT/USD (hardcoded).
    Источник: исторические данные Национального банка Казахстана.
    """
    return {
        "probability":  0.35,
        "damage_level": "Medium",
        "damage_range": list(DAMAGE_RANGES["Medium"]),
        "details": {
            "source": "Hardcoded — NBK KZT/USD historical volatility",
            "annual_shock_probability": 0.60,
            "typical_shock_magnitude":  "15–35% cost increase on USD-denominated expenses",
        },
    }


# ─── STEP 2D: FORCE MAJEURE (hardcoded) ──────────────────────────────────────

def assess_force_majeure_risk() -> dict:
    """
    Параметры форс-мажорного риска (hardcoded).
    Источник: UNWTO + статистика ЧС Казахстана.
    """
    return {
        "probability":  0.05,
        "damage_level": "Critical",
        "damage_range": list(DAMAGE_RANGES["Critical"]),
        "details": {
            "source": "Hardcoded — UNWTO + Kazakhstan emergency statistics",
            "historical_events": [
                "COVID-19 pandemic 2020 — full border closure",
                "January 2022 civil unrest — regional disruptions",
                "Periodic flight cancellations due to weather/technical",
            ],
        },
    }


# ─── STEP 3: MONTE CARLO PER RISK ────────────────────────────────────────────

def run_monte_carlo_risk(risk_params: dict, mean_monthly_revenue: float,
                         n_sim: int = N_SIMULATIONS, seed_offset: int = 0) -> np.ndarray:
    """
    Симуляция потерь по одному риску (1000 сценариев × 12 месяцев).

    Каждый месяц: Bernoulli(prob) → если событие произошло, потеря = Uniform(lo, hi) × revenue.
    """
    np.random.seed(RANDOM_SEED + seed_offset)
    prob   = risk_params["probability"]
    lo, hi = risk_params["damage_range"]

    annual_losses = np.zeros(n_sim)
    for _ in range(12):
        events     = np.random.binomial(1, prob, size=n_sim)
        magnitudes = np.random.uniform(lo, hi, size=n_sim) * mean_monthly_revenue
        annual_losses += events * magnitudes

    return annual_losses


# ─── STEP 4: CVaR₉₀ ──────────────────────────────────────────────────────────

def compute_cvar(losses: np.ndarray, percentile: int = CVAR_PERCENTILE) -> float:
    """CVaR₉₀ — средние потери в худших 10% симуляций."""
    threshold = np.percentile(losses, percentile)
    tail      = losses[losses >= threshold]
    return float(np.mean(tail)) if len(tail) > 0 else float(threshold)


# ─── SIMULATION SUMMARY (для графиков фронтенда) ─────────────────────────────

def _simulation_summary(losses: np.ndarray) -> dict:
    """Квантили + гистограмма из 30 бинов для отрисовки распределения."""
    hist, edges = np.histogram(losses, bins=30)
    centers     = [float((edges[i] + edges[i + 1]) / 2) for i in range(len(edges) - 1)]
    return {
        "p10":  float(np.percentile(losses, 10)),
        "p25":  float(np.percentile(losses, 25)),
        "p50":  float(np.percentile(losses, 50)),
        "p75":  float(np.percentile(losses, 75)),
        "p90":  float(np.percentile(losses, 90)),
        "mean": float(np.mean(losses)),
        "histogram_bins":   centers,
        "histogram_counts": hist.tolist(),
    }


# ─── STEP 5: ALLOCATE RESERVE ────────────────────────────────────────────────

def _allocate_reserve(total_reserve: float, cvars: dict) -> dict:
    """
    Распределяет резерв пропорционально CVaR₉₀ по каждому риску.
    Weight_i = CVaR_i / sum(CVaR_all)
    """
    total_cvar = sum(cvars.values())
    if total_cvar == 0:
        n       = len(RISK_KEYS)
        weights = {k: 1.0 / n for k in RISK_KEYS}
    else:
        weights = {k: cvars[k] / total_cvar for k in RISK_KEYS}

    allocation            = {k: round(total_reserve * weights[k], 0) for k in RISK_KEYS}
    allocation["weights"] = {k: round(weights[k], 4) for k in RISK_KEYS}
    return allocation


# ─── MAIN SERVICE FUNCTION ────────────────────────────────────────────────────

def run_reserve(
    cancellations_bytes: bytes,
    level1_bytes: bytes,
    level2_scenarios: dict,
    reserve_pct: dict,
    rent_annual: float,
    salaries_annual: float,
    forecast_months: list,
) -> dict:
    """
    Полный pipeline Level 3: распределение резервного бюджета по категориям риска.

    Parameters:
        cancellations_bytes -- байты cancellations_data.csv
        level1_bytes        -- байты level1_data.csv (для сезонного риска)
        level2_scenarios    -- {"pessimistic": [12 float], "base": [...], "optimistic": [...]}
        reserve_pct         -- {"pessimistic": float, "base": float, "optimistic": float}
        rent_annual         -- годовая аренда из Level 2 (тенге)
        salaries_annual     -- годовой ФОТ из Level 2 (тенге)
        forecast_months     -- метки месяцев из Level 1

    Returns:
        {
            "pessimistic": { total_reserve, cancellation, seasonal, currency,
                             force_majeure, cvar, cvar_weights },
            "base":        { ... },
            "optimistic":  { ... },
            "risk_params": { cancellation, seasonal, currency, force_majeure },
            "simulation_summaries": { risk_key: { scenario: summary } },
            "forecast_months": [...],
            "params": { rent_annual, salaries_annual, reserve_pct },
        }
    """
    fixed_monthly = (rent_annual + salaries_annual) / 12

    # Step 1: Reserve budgets per scenario
    reserve_budgets = {}
    for sc in SCENARIOS:
        pct = reserve_pct[sc] / 100
        reserve_budgets[sc] = round(sum(rev * pct for rev in level2_scenarios[sc]), 0)

    # Step 2: Risk assessment
    risk_params = {
        "cancellation":  assess_cancellation_risk(cancellations_bytes),
        "seasonal":      assess_seasonal_risk(level1_bytes, fixed_monthly),
        "currency":      assess_currency_risk(),
        "force_majeure": assess_force_majeure_risk(),
    }

    # Steps 3–5: Monte Carlo → CVaR → Allocation
    results       = {}
    sim_summaries = {k: {} for k in RISK_KEYS}

    for sc in SCENARIOS:
        mean_monthly_rev = float(np.mean(level2_scenarios[sc]))
        total_reserve    = reserve_budgets[sc]

        cvars       = {}
        seed_offset = 0
        for risk_key in RISK_KEYS:
            losses = run_monte_carlo_risk(
                risk_params[risk_key], mean_monthly_rev,
                n_sim=N_SIMULATIONS, seed_offset=seed_offset,
            )
            sim_summaries[risk_key][sc] = _simulation_summary(losses)
            cvars[risk_key]             = compute_cvar(losses)
            seed_offset += 10

        allocation = _allocate_reserve(total_reserve, cvars)
        results[sc] = {
            "total_reserve": total_reserve,
            "cancellation":  allocation["cancellation"],
            "seasonal":      allocation["seasonal"],
            "currency":      allocation["currency"],
            "force_majeure": allocation["force_majeure"],
            "cvar":          {k: round(cvars[k], 0) for k in RISK_KEYS},
            "cvar_weights":  allocation["weights"],
        }

    return {
        "pessimistic":          results["pessimistic"],
        "base":                 results["base"],
        "optimistic":           results["optimistic"],
        "risk_params":          risk_params,
        "simulation_summaries": sim_summaries,
        "forecast_months":      forecast_months,
        "params": {
            "rent_annual":     rent_annual,
            "salaries_annual": salaries_annual,
            "reserve_pct":     reserve_pct,
        },
    }
