"""
Marketing Service — Level 3B
Полная реализация level3_marketing_pso.py под backend.
Адаптивные границы PSO вместо хардкоденных, анализ активных ограничений.
Matplotlib убран. Возвращает JSON-совместимый словарь.
"""

import io
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import warnings

warnings.filterwarnings("ignore")


# ─── CHANNELS ─────────────────────────────────────────────────────────────────

CHANNELS = [
    "Instagram Ads",
    "TikTok",
    "Google Ads",
    "YouTube",
    "Outdoor Advertising",
    "Partnership Programs",
]
CH_KEYS = ["instagram", "tiktok", "google", "youtube", "outdoor", "partnerships"]
N_CH    = len(CHANNELS)

SCENARIOS = ["pessimistic", "base", "optimistic"]

# ─── SCENARIO ROI ADJUSTMENTS ─────────────────────────────────────────────────
#               Inst   TikTok  Google  YouTube  Outdoor  Partner
ROI_SCENARIO_ADJ = {
    "pessimistic": np.array([0.82,  0.80,   0.88,   0.78,    0.92,    1.02]),
    "base":        np.array([1.00,  1.00,   1.00,   1.00,    1.00,    1.00]),
    "optimistic":  np.array([1.20,  1.25,   1.12,   1.28,    1.08,    1.10]),
}

# ─── ADAPTIVE BOUNDS PARAMETERS ───────────────────────────────────────────────

GLOBAL_MIN_FLOOR = 0.03   # absolute operational minimum for any channel
LOSS_MAKING_MIN  = 0.02   # reduced floor for channels with ROI < 1
GLOBAL_MAX_CAP   = 0.55   # absolute concentration ceiling

# Scenario ceiling adjustment multipliers per channel.
# Pessimistic: concentrate on performance channels (Google↑), reduce brand channels.
# Optimistic: expand brand channels (TikTok↑, YouTube↑), reduce Google slightly.
#               Inst   TikTok  Google  YouTube  Outdoor  Partner
SCENARIO_CEILING_ADJ = {
    "pessimistic": np.array([1.00,  0.70,   1.25,   0.80,    0.85,    1.00]),
    "base":        np.array([1.00,  1.00,   1.00,   1.00,    1.00,    1.00]),
    "optimistic":  np.array([1.05,  1.30,   0.88,   1.25,    1.00,    1.00]),
}

# ─── PSO PARAMETERS ───────────────────────────────────────────────────────────

PSO_SWARMSIZE   = 100
PSO_MAXITER     = 200
PSO_W           = 0.729    # inertia weight (Clerc & Kennedy 2002)
PSO_C1          = 1.494    # cognitive coefficient
PSO_C2          = 1.494    # social coefficient
RANDOM_SEED     = 42

MAX_SYNERGY     = 0.30
SYNERGY_WEIGHT  = 0.5
BOUND_TOLERANCE = 0.005    # tolerance for detecting active constraints


# ─── STEP 1: LOAD DATA ────────────────────────────────────────────────────────

def load_marketing_data(file_bytes: bytes) -> pd.DataFrame:
    """
    Загружает данные маркетинговых каналов из байтов CSV файла.

    Ожидаемые колонки: channel, spend, attributed_revenue, month_num, year
    """
    df = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig")
    df = df.sort_values(["year", "month_num"]).reset_index(drop=True)

    required = {"channel", "spend", "attributed_revenue", "month_num", "year"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in marketing CSV: {missing}")

    if df["spend"].isnull().any() or df["attributed_revenue"].isnull().any():
        raise ValueError("Missing values in spend or attributed_revenue columns")

    if (df["spend"] <= 0).any():
        raise ValueError("Spend values must be positive")

    return df


# ─── STEP 2: CALIBRATE BASE ROI ───────────────────────────────────────────────

def calibrate_base_roi(df: pd.DataFrame) -> np.ndarray:
    """
    Вычисляет BASE_ROI для каждого канала из исторических данных.
    ROI = attributed_revenue / spend. Только месяцы с attributed_revenue > 0.
    """
    base_roi = np.zeros(N_CH)
    for i, ch in enumerate(CHANNELS):
        sub      = df[(df["channel"] == ch) & (df["attributed_revenue"] > 0)]
        roi_vals = sub["attributed_revenue"] / sub["spend"]
        base_roi[i] = roi_vals.mean() if len(roi_vals) > 0 else 1.0
    return base_roi


# ─── STEP 3: CALIBRATE SATURATION POINTS ─────────────────────────────────────

def calibrate_saturation(df: pd.DataFrame, base_roi: np.ndarray,
                          annual_scale: bool = True) -> np.ndarray:
    """
    Оценивает параметр насыщения S для каждого канала.
    Модель: roi(x) = R0 × (1 − exp(−S/x))  →  S = −x × ln(1 − roi/R0)
    Использует медиану оценок для робастности к выбросам.
    annual_scale=True: умножает месячный S × 12 для годовых бюджетов Level 2.
    """
    saturation = np.zeros(N_CH)
    for i, ch in enumerate(CHANNELS):
        sub = df[(df["channel"] == ch) & (df["attributed_revenue"] > 0)].copy()
        sub["roi"] = sub["attributed_revenue"] / sub["spend"]

        R0 = base_roi[i]
        sub["roi_clipped"] = sub["roi"].clip(upper=R0 * 0.98)

        s_estimates = -sub["spend"] * np.log(1 - sub["roi_clipped"] / R0)
        s_estimates = s_estimates[s_estimates > 0]

        s_monthly = s_estimates.median() if len(s_estimates) > 0 else sub["spend"].median()
        saturation[i] = s_monthly * 12 if annual_scale else s_monthly

    return saturation


# ─── STEP 4: CALIBRATE SYNERGY MATRIX ────────────────────────────────────────

def calibrate_synergy(df: pd.DataFrame) -> np.ndarray:
    """
    Выводит матрицу синергии каналов из исторических данных.
    Метод: частичная корреляция остатков ROI (после удаления эффекта собственных расходов).
    Положительная корреляция → синергия, отрицательная → каннибализм.
    """
    pivot_roi   = df.pivot_table(index=["year", "month_num"],
                                  columns="channel", values="attributed_revenue",
                                  aggfunc="sum")
    pivot_spend = df.pivot_table(index=["year", "month_num"],
                                  columns="channel", values="spend",
                                  aggfunc="sum")

    residuals = pd.DataFrame(index=pivot_roi.index)
    for ch in CHANNELS:
        rev   = pivot_roi[ch].values.astype(float)
        spend = pivot_spend[ch].values.astype(float)
        roi   = np.where(spend > 0, rev / spend, 0.0)

        X     = spend.reshape(-1, 1)
        model = LinearRegression().fit(X, roi)
        residuals[ch] = roi - model.predict(X)

    corr_matrix = residuals.corr().values

    synergy = np.zeros((N_CH, N_CH))
    for i in range(N_CH):
        for j in range(N_CH):
            if i == j:
                synergy[i][j] = 1.0
            else:
                synergy[i][j] = max(0.0, corr_matrix[i][j]) * MAX_SYNERGY

    return synergy


# ─── STEP 5: COMPUTE ADAPTIVE BOUNDS ─────────────────────────────────────────

def compute_adaptive_bounds(base_roi: np.ndarray,
                             scenario: str = "base") -> tuple[np.ndarray, np.ndarray]:
    """
    Выводит MIN_SHARE и MAX_SHARE эндогенно из калиброванного BASE_ROI.

    Логика верхней границы:
        1. Ранжирует каналы по BASE_ROI (0 = худший, N_CH-1 = лучший).
        2. Линейно интерполирует потолок по рангу: [11%, 55%].
        3. Каналы с ROI < 1 жёстко ограничены 12% независимо от ранга.
        4. Применяет SCENARIO_CEILING_ADJ по каналам.

    Логика нижней границы:
        - Все каналы: GLOBAL_MIN_FLOOR (3%).
        - Убыточные каналы (ROI < 1): LOSS_MAKING_MIN (2%).
    """
    n = len(base_roi)

    ranks = np.argsort(np.argsort(base_roi))  # double argsort = rank array

    lower_ceiling = GLOBAL_MIN_FLOOR + 0.08
    upper_ceiling = GLOBAL_MAX_CAP
    base_max = lower_ceiling + (upper_ceiling - lower_ceiling) * ranks / (n - 1)

    loss_making_mask = base_roi < 1.0
    base_max[loss_making_mask] = np.minimum(base_max[loss_making_mask], 0.12)

    adj = SCENARIO_CEILING_ADJ[scenario]
    max_share = np.clip(base_max * adj, GLOBAL_MIN_FLOOR + 0.02, GLOBAL_MAX_CAP)

    min_share = np.full(n, GLOBAL_MIN_FLOOR)
    min_share[loss_making_mask] = LOSS_MAKING_MIN

    # Safety: lower bound must always be strictly below upper bound
    min_share = np.minimum(min_share, max_share - 0.02)

    return min_share, max_share


# ─── STEP 6: OBJECTIVE FUNCTION ──────────────────────────────────────────────

def make_objective(base_roi: np.ndarray, saturation: np.ndarray,
                   synergy: np.ndarray, budget: float,
                   scenario_adj: np.ndarray, min_share: np.ndarray):
    """
    Возвращает функцию цели PSO (минимизация → отрицательный ROI).

    Модель дохода канала i:
        base_return_i  = x_i × adj_roi_i × (1 − exp(−S_i / x_i))
        synergy_bonus_i = Σ_j [ (x_j/B) × syn[i,j] × base_return_i × w ]
        total          = Σ channel_return_i

    Мягкий штраф за нарушение бюджетного ограничения (95%–100% бюджета).
    """
    adj_roi = base_roi * scenario_adj
    min_inv = min_share * budget

    def objective(x: np.ndarray) -> float:
        total_spend = x.sum()

        overspend  = max(0.0, total_spend - budget)
        underspend = max(0.0, budget * 0.95 - total_spend)
        penalty    = (overspend + underspend) * 20.0

        total_roi = 0.0
        for i in range(N_CH):
            xi  = max(x[i], 1.0)
            sat = 1.0 - np.exp(-saturation[i] / xi)
            ch_return = xi * adj_roi[i] * sat

            for j in range(N_CH):
                if i != j and x[j] > min_inv[j]:
                    bonus = (x[j] / budget) * synergy[i][j] * ch_return * SYNERGY_WEIGHT
                    ch_return += bonus

            total_roi += ch_return

        return -(total_roi - penalty)

    return objective


# ─── STEP 7: CUSTOM PSO ──────────────────────────────────────────────────────

def run_pso(objective, lb: np.ndarray, ub: np.ndarray,
            swarmsize: int = PSO_SWARMSIZE, maxiter: int = PSO_MAXITER,
            seed: int = RANDOM_SEED) -> tuple[np.ndarray, float]:
    """
    Минимизирует функцию цели методом роя частиц (PSO).
    Параметры Clerc & Kennedy 2002: w=0.729, c1=c2=1.494.
    """
    np.random.seed(seed)
    n  = len(lb)
    lb = np.array(lb, float)
    ub = np.array(ub, float)

    pos = lb + np.random.rand(swarmsize, n) * (ub - lb)
    vel = np.zeros_like(pos)

    pbest     = pos.copy()
    pbest_val = np.array([objective(p) for p in pos])

    best_idx  = np.argmin(pbest_val)
    gbest     = pbest[best_idx].copy()
    gbest_val = pbest_val[best_idx]

    for _ in range(maxiter):
        r1 = np.random.rand(swarmsize, n)
        r2 = np.random.rand(swarmsize, n)

        vel = (PSO_W * vel
               + PSO_C1 * r1 * (pbest - pos)
               + PSO_C2 * r2 * (gbest - pos))
        pos = np.clip(pos + vel, lb, ub)

        vals     = np.array([objective(p) for p in pos])
        improved = vals < pbest_val
        pbest[improved]     = pos[improved]
        pbest_val[improved] = vals[improved]

        best_idx = np.argmin(pbest_val)
        if pbest_val[best_idx] < gbest_val:
            gbest     = pbest[best_idx].copy()
            gbest_val = pbest_val[best_idx]

    return gbest, gbest_val


# ─── STEP 8: CONSTRAINT ACTIVITY ANALYSIS ────────────────────────────────────

def check_active_constraints(xopt: np.ndarray, budget: float,
                              min_share: np.ndarray,
                              max_share: np.ndarray) -> dict:
    """
    Определяет, какие каналы упёрлись в границы (активные ограничения).

    Статусы:
        FREE          — канал оптимизирован свободно PSO
        AT_LOWER_BOUND — канал на нижней границе (PSO хотел урезать сильнее)
        AT_UPPER_BOUND — канал на верхней границе (PSO хотел вложить больше)

    _summary.pso_effective = True, если ≥ N_CH/2 каналов свободны.
    """
    shares = xopt / budget
    status = {}
    for i, key in enumerate(CH_KEYS):
        s  = shares[i]
        lb = min_share[i]
        ub = max_share[i]
        if abs(s - lb) <= BOUND_TOLERANCE:
            flag = "AT_LOWER_BOUND"
        elif abs(s - ub) <= BOUND_TOLERANCE:
            flag = "AT_UPPER_BOUND"
        else:
            flag = "FREE"
        status[key] = {
            "share":     round(float(s), 4),
            "min_share": round(float(lb), 4),
            "max_share": round(float(ub), 4),
            "status":    flag,
        }
    n_free  = sum(1 for v in status.values() if v["status"] == "FREE")
    n_bound = N_CH - n_free
    status["_summary"] = {
        "freely_optimised": n_free,
        "bound_active":     n_bound,
        "pso_effective":    n_free >= N_CH // 2,
    }
    return status


# ─── STEP 9: SOLVE ONE SCENARIO ──────────────────────────────────────────────

def solve_scenario(scenario: str, budget: float, calib: dict) -> dict:
    """
    Запускает PSO для одного сценария и возвращает оптимальное распределение.
    Использует адаптивные границы, выведенные из BASE_ROI для данного сценария.
    """
    base_roi   = calib["base_roi"]
    saturation = calib["saturation"]
    synergy    = calib["synergy_matrix"]
    adj        = ROI_SCENARIO_ADJ[scenario]

    min_share, max_share = compute_adaptive_bounds(base_roi, scenario)

    lb = min_share * budget
    ub = max_share * budget

    obj = make_objective(base_roi, saturation, synergy, budget, adj, min_share)

    xopt, _ = run_pso(obj, lb, ub)

    # Normalise to exactly sum to budget
    xopt = xopt * (budget / xopt.sum())

    adj_roi   = base_roi * adj
    total_roi = 0.0
    ch_rois   = {}
    for i in range(N_CH):
        xi  = max(xopt[i], 1.0)
        sat = 1.0 - np.exp(-saturation[i] / xi)
        ch_rois[CH_KEYS[i]] = round(float(adj_roi[i] * sat), 3)
        total_roi += xi * adj_roi[i] * sat

    constraint_status = check_active_constraints(xopt, budget, min_share, max_share)

    result = {CH_KEYS[i]: round(float(xopt[i]), 0) for i in range(N_CH)}
    result.update({
        "total_budget":      budget,
        "total_roi":         round(float(total_roi), 0),
        "roi_multiplier":    round(float(total_roi / budget), 2),
        "channel_roi":       ch_rois,
        "constraint_status": constraint_status,
        "min_share":         {CH_KEYS[i]: round(float(min_share[i]), 4) for i in range(N_CH)},
        "max_share":         {CH_KEYS[i]: round(float(max_share[i]), 4) for i in range(N_CH)},
    })
    return result


# ─── STEP 10: ALLOCATION STRUCTURE (%) ───────────────────────────────────────

def compute_allocation_pct(scenarios: dict) -> dict:
    """Вычисляет долю каждого канала в маркетинговом бюджете (%) по всем сценариям."""
    pct = {}
    for key in CH_KEYS:
        pct[key] = {}
        for s in SCENARIOS:
            budget = scenarios[s]["total_budget"]
            pct[key][s] = round(scenarios[s][key] / budget * 100, 1)
    return pct


# ─── MAIN SERVICE FUNCTION ────────────────────────────────────────────────────

def run_marketing_allocation(file_bytes: bytes, marketing_budgets: dict) -> dict:
    """
    Полный pipeline Level 3B.

    Parameters:
        file_bytes        — байты CSV файла с историческими данными маркетинга
        marketing_budgets — бюджеты маркетинга по сценариям из Level 2:
            {"pessimistic": float, "base": float, "optimistic": float}

    Returns:
        {
            "marketing_budgets": {"pessimistic": float, "base": float, "optimistic": float},
            "scenarios": {
                "pessimistic": {
                    "instagram": float, ...,            // channel allocations
                    "total_budget": float,
                    "total_roi": float,
                    "roi_multiplier": float,
                    "channel_roi": {"instagram": float, ...},
                    "constraint_status": {              // per-channel PSO analysis
                        "instagram": {"share", "min_share", "max_share", "status"},
                        ...,
                        "_summary": {"freely_optimised", "bound_active", "pso_effective"},
                    },
                    "min_share": {"instagram": float, ...},  // adaptive lower bounds
                    "max_share": {"instagram": float, ...},  // adaptive upper bounds
                },
                "base": {...},
                "optimistic": {...},
            },
            "allocation_pct": {
                "instagram": {"pessimistic": float, "base": float, "optimistic": float},
                ...
            },
            "calibration": {
                "base_roi":       {"instagram": float, ...},
                "saturation":     {"instagram": float, ...},
                "synergy_matrix": [[float, ...], ...],   // N_CH × N_CH
                "adaptive_bounds": {                     // bounds per scenario
                    "pessimistic": {"min_share": {...}, "max_share": {...}},
                    "base":        {...},
                    "optimistic":  {...},
                },
            },
            "channels": [...],
            "ch_keys":  [...],
            "roi_scenario_adjustments": {...},
        }
    """
    # 1. Load data
    df = load_marketing_data(file_bytes)

    # 2. Calibrate parameters from historical data
    base_roi   = calibrate_base_roi(df)
    saturation = calibrate_saturation(df, base_roi, annual_scale=True)
    synergy    = calibrate_synergy(df)

    calib = {
        "base_roi":       base_roi,
        "saturation":     saturation,
        "synergy_matrix": synergy,
    }

    # 3. PSO for all scenarios
    scenarios = {
        s: solve_scenario(s, marketing_budgets[s], calib)
        for s in SCENARIOS
    }

    # 4. Allocation structure (%)
    allocation_pct = compute_allocation_pct(scenarios)

    # 5. Collect adaptive bounds per scenario for calibration output
    adaptive_bounds = {
        s: {
            "min_share": scenarios[s]["min_share"],
            "max_share": scenarios[s]["max_share"],
        }
        for s in SCENARIOS
    }

    return {
        "marketing_budgets": marketing_budgets,
        "scenarios":         scenarios,
        "allocation_pct":    allocation_pct,
        "calibration": {
            "base_roi":        {CH_KEYS[i]: round(float(base_roi[i]), 4) for i in range(N_CH)},
            "saturation":      {CH_KEYS[i]: round(float(saturation[i]), 0) for i in range(N_CH)},
            "synergy_matrix":  synergy.tolist(),
            "adaptive_bounds": adaptive_bounds,
        },
        "channels": CHANNELS,
        "ch_keys":  CH_KEYS,
        "roi_scenario_adjustments": {
            s: {CH_KEYS[i]: round(float(ROI_SCENARIO_ADJ[s][i]), 2) for i in range(N_CH)}
            for s in SCENARIOS
        },
    }
