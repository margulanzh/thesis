"""
Payroll Service — Level 3C
Genetic Algorithm bonus allocation.
Адаптация level3_payroll_ga.py под backend: matplotlib убран, файлы читаются из байтов.
"""

import io
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SCENARIOS = ["pessimistic", "base", "optimistic"]

POSITION_WEIGHT = {
    "Sales Manager":  1.20,
    "Senior Manager": 1.30,
    "Marketer":       1.10,
    "Accountant":     0.80,
    "Director":       1.15,
}

POS_INFLUENCE = 0.35

SCENARIO_PARAMS = {
    "pessimistic": dict(k_min=0.40, max_gap=2.0, gamma=0.6),
    "base":        dict(k_min=0.25, max_gap=3.0, gamma=1.0),
    "optimistic":  dict(k_min=0.10, max_gap=4.0, gamma=1.8),
}

LAMBDA     = 2.0
RET_STEEP  = 8.0
RET_THRESH = 0.60

W_PERF  = 1.00
W_FAIR  = 0.50
W_RET   = 0.40
PEN_GAP = 1.00

POP_SIZE    = 200
N_GEN       = 150
ALPHA_BLX   = 0.3
MUT_SIGMA   = 0.08
MUT_PROB    = 0.25
TOURN_SIZE  = 3
ELITE_N     = 2
RANDOM_SEED = 42


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


# ─── STEP 1: LOAD DATA ────────────────────────────────────────────────────────

def load_employee_data(emp_bytes: bytes, kpi_bytes: bytes) -> dict:
    emp_df = pd.read_csv(io.BytesIO(emp_bytes), encoding="utf-8-sig")
    kpi_df = pd.read_csv(io.BytesIO(kpi_bytes), encoding="utf-8-sig")
    emp_df.columns = emp_df.columns.str.strip()
    kpi_df.columns = kpi_df.columns.str.strip()

    required_emp = {"employee_id", "name", "position", "base_salary", "bonus_weight"}
    missing_emp = required_emp - set(emp_df.columns)
    if missing_emp:
        raise ValueError(f"employees CSV missing columns: {missing_emp}")

    required_kpi = {"employee_id", "kpi_score"}
    missing_kpi = required_kpi - set(kpi_df.columns)
    if missing_kpi:
        raise ValueError(f"kpi CSV missing columns: {missing_kpi}")

    unknown_positions = set(emp_df["position"]) - set(POSITION_WEIGHT.keys())
    if unknown_positions:
        raise ValueError(
            f"Unknown positions: {unknown_positions}. "
            f"Allowed: {list(POSITION_WEIGHT.keys())}"
        )

    annual_kpi = (
        kpi_df.groupby("employee_id")["kpi_score"]
        .mean()
        .reindex(emp_df["employee_id"])
        .values
    )

    if np.isnan(annual_kpi).any():
        missing_ids = emp_df["employee_id"][np.isnan(annual_kpi)].tolist()
        raise ValueError(f"KPI data missing for employees: {missing_ids}")

    annual_base = emp_df["base_salary"].values * 12
    max_bonus   = annual_base * emp_df["bonus_weight"].values
    pos_weights = np.array([POSITION_WEIGHT[p] for p in emp_df["position"]])
    pos_factor  = 1.0 + POS_INFLUENCE * (pos_weights - 1.0)
    merit       = annual_kpi * pos_factor
    merit_share = merit / merit.sum()

    return {
        "employees":   emp_df,
        "annual_kpi":  annual_kpi,
        "annual_base": annual_base,
        "max_bonus":   max_bonus,
        "pos_weights": pos_weights,
        "pos_factor":  pos_factor,
        "merit":       merit,
        "merit_share": merit_share,
        "names":       emp_df["name"].tolist(),
        "positions":   emp_df["position"].tolist(),
        "ids":         emp_df["employee_id"].tolist(),
    }


# ─── STEP 2: ALLOCATION + FITNESS ────────────────────────────────────────────

def allocate(chromosome: np.ndarray, data: dict, bonus_fund: float,
             k_min: float, gamma: float) -> tuple:
    emerit = data["merit"] ** gamma
    target = emerit / emerit.sum()
    k      = np.clip(chromosome, k_min, 1.0)
    alloc  = emerit * k
    s      = alloc.sum()
    share  = alloc / s if s > 0 else np.full(len(k), 1.0 / len(k))
    bonuses = bonus_fund * share
    return k, share, bonuses, target


def make_fitness(data: dict, bonus_fund: float, k_min: float,
                 max_gap: float, gamma: float):
    emerit     = data["merit"] ** gamma
    emerit_sum = emerit.sum()
    kpi        = data["annual_kpi"]
    kpi_sum    = kpi.sum()
    n          = len(emerit)
    eq_share   = 1.0 / n

    def fitness(chromosome: np.ndarray) -> float:
        k, share, bonuses, target = allocate(chromosome, data, bonus_fund, k_min, gamma)

        perf = np.sum(emerit * (1.0 - np.exp(-LAMBDA * n * share))) / emerit_sum
        fair = 1.0 - 0.5 * np.sum(np.abs(share - target))
        risk = kpi * _sigmoid(RET_STEEP * (RET_THRESH * eq_share - share))
        ret  = 1.0 - risk.sum() / kpi_sum

        objective = W_PERF * perf + W_FAIR * fair + W_RET * ret

        gap_pen = 0.0
        b_pos = bonuses[bonuses > 0]
        if b_pos.size > 1:
            gap = b_pos.max() / b_pos.min()
            if gap > max_gap:
                gap_pen = PEN_GAP * (gap - max_gap) / max_gap

        return objective - gap_pen

    return fitness


def objective_components(chromosome: np.ndarray, data: dict, bonus_fund: float,
                         k_min: float, gamma: float) -> dict:
    emerit   = data["merit"] ** gamma
    kpi      = data["annual_kpi"]
    n        = len(emerit)
    eq_share = 1.0 / n

    _, share, _, target = allocate(chromosome, data, bonus_fund, k_min, gamma)

    perf = np.sum(emerit * (1.0 - np.exp(-LAMBDA * n * share))) / emerit.sum()
    fair = 1.0 - 0.5 * np.sum(np.abs(share - target))
    risk = kpi * _sigmoid(RET_STEEP * (RET_THRESH * eq_share - share))
    ret  = 1.0 - risk.sum() / kpi.sum()

    return {
        "perf":      round(float(perf), 4),
        "fairness":  round(float(fair), 4),
        "retention": round(float(ret), 4),
    }


# ─── STEP 3: GENETIC ALGORITHM ────────────────────────────────────────────────

def run_ga(fitness_fn, n_vars: int, k_min: float, seed: int = RANDOM_SEED) -> tuple:
    rng = np.random.default_rng(seed)

    pop = rng.uniform(k_min, 1.0, size=(POP_SIZE, n_vars))
    fit = np.array([fitness_fn(ind) for ind in pop])

    best_idx = int(np.argmax(fit))
    best_ind = pop[best_idx].copy()
    best_val = fit[best_idx]

    history = {"best": [], "avg": []}

    for _ in range(N_GEN):
        elite_idx = np.argsort(fit)[-ELITE_N:]
        new_pop   = list(pop[elite_idx].copy())

        while len(new_pop) < POP_SIZE:
            def tournament() -> np.ndarray:
                idx = rng.choice(POP_SIZE, TOURN_SIZE, replace=False)
                return pop[idx[np.argmax(fit[idx])]].copy()

            p1, p2 = tournament(), tournament()
            lo     = np.minimum(p1, p2) - ALPHA_BLX * np.abs(p1 - p2)
            hi     = np.maximum(p1, p2) + ALPHA_BLX * np.abs(p1 - p2)
            child  = rng.uniform(lo, hi)

            mask = rng.random(n_vars) < MUT_PROB
            child[mask] += rng.normal(0, MUT_SIGMA, mask.sum())
            child = np.clip(child, k_min, 1.0)
            new_pop.append(child)

        pop = np.array(new_pop)
        fit = np.array([fitness_fn(ind) for ind in pop])

        gen_best = int(np.argmax(fit))
        if fit[gen_best] > best_val:
            best_val = fit[gen_best]
            best_ind = pop[gen_best].copy()

        history["best"].append(float(best_val))
        history["avg"].append(float(np.mean(fit)))

    return best_ind, history


# ─── STEP 4: DECODE ───────────────────────────────────────────────────────────

def decode(chromosome: np.ndarray, data: dict, bonus_fund: float,
           k_min: float, gamma: float) -> dict:
    k, share, bonuses, _ = allocate(chromosome, data, bonus_fund, k_min, gamma)

    annual_base  = data["annual_base"]
    total_annual = annual_base + bonuses
    n            = len(data["ids"])

    employees_out = {}
    for i in range(n):
        employees_out[data["ids"][i]] = {
            "name":          data["names"][i],
            "position":      data["positions"][i],
            "annual_base":   round(float(annual_base[i]), 0),
            "annual_kpi":    round(float(data["annual_kpi"][i]), 3),
            "merit":         round(float(data["merit"][i]), 3),
            "bonus_coeff":   round(float(k[i]), 3),
            "bonus_share":   round(float(share[i]), 3),
            "actual_bonus":  round(float(bonuses[i]), 0),
            "total_annual":  round(float(total_annual[i]), 0),
            "monthly_total": round(float(total_annual[i] / 12), 0),
        }

    b_vals = bonuses[bonuses > 0]
    gap    = float(b_vals.max() / b_vals.min()) if len(b_vals) > 1 else 1.0

    kpi_rank   = pd.Series(data["annual_kpi"]).rank().values
    bonus_rank = pd.Series(bonuses).rank().values
    corr = float(np.corrcoef(kpi_rank, bonus_rank)[0, 1]) if n > 1 else 1.0

    return {
        "employees":         employees_out,
        "total_bonus_paid":  round(float(bonuses.sum()), 0),
        "bonus_fund":        round(bonus_fund, 0),
        "bonus_utilisation": round(float(bonuses.sum() / bonus_fund * 100)
                                   if bonus_fund > 0 else 0.0, 1),
        "total_payroll":     round(float(total_annual.sum()), 0),
        "bonus_gap_ratio":   round(gap, 2),
        "kpi_bonus_corr":    round(corr, 3),
        "components":        objective_components(chromosome, data, bonus_fund, k_min, gamma),
    }


# ─── STEP 5: RUN ALL SCENARIOS ────────────────────────────────────────────────

def run_all_scenarios(bonus_budgets: dict, data: dict) -> dict:
    results = {}
    n_vars  = len(data["ids"])

    for scenario in SCENARIOS:
        budget     = float(bonus_budgets[scenario])
        bonus_fund = max(0.0, budget)
        p          = SCENARIO_PARAMS[scenario]

        if bonus_fund <= 0:
            result = decode(np.full(n_vars, 1.0), data, 0.0, p["k_min"], p["gamma"])
            result["history"] = {"best": [], "avg": []}
        else:
            fit_fn = make_fitness(data, bonus_fund, p["k_min"], p["max_gap"], p["gamma"])
            best_chrom, history = run_ga(fit_fn, n_vars, p["k_min"], RANDOM_SEED)
            result = decode(best_chrom, data, bonus_fund, p["k_min"], p["gamma"])
            result["history"] = history

        result["bonus_budget"]    = budget
        result["scenario_params"] = p
        results[scenario]         = result

    return results


# ─── MAIN SERVICE FUNCTION ────────────────────────────────────────────────────

def run_payroll(employees_bytes: bytes, kpi_bytes: bytes, bonus_budgets: dict) -> dict:
    """
    Полный pipeline Level 3C.

    Parameters:
        employees_bytes -- байты employees.csv
        kpi_bytes       -- байты kpi_monthly.csv
        bonus_budgets   -- {"pessimistic": float, "base": float, "optimistic": float}
                           (из поля bonus_budgets ответа /api/budget)

    Returns:
        {
            "scenarios": {
                "pessimistic": {
                    "employees":         { emp_id: { name, position, annual_base,
                                           annual_kpi, merit, bonus_coeff,
                                           bonus_share, actual_bonus,
                                           total_annual, monthly_total } },
                    "total_bonus_paid":  float,
                    "bonus_fund":        float,
                    "bonus_utilisation": float (%),
                    "total_payroll":     float,
                    "bonus_gap_ratio":   float,
                    "kpi_bonus_corr":    float,
                    "components":        { perf, fairness, retention },
                    "history":           { best: [...], avg: [...] },
                    "bonus_budget":      float,
                    "scenario_params":   { k_min, max_gap, gamma },
                },
                "base":        { ... },
                "optimistic":  { ... },
            },
            "bonus_budgets":     { pessimistic, base, optimistic },
            "annual_base_total": float,
            "employee_summary":  [{ id, name, position, annual_base, annual_kpi, merit }],
        }
    """
    missing_sc = [s for s in SCENARIOS if s not in bonus_budgets]
    if missing_sc:
        raise ValueError(f"bonus_budgets missing scenarios: {missing_sc}")

    data = load_employee_data(employees_bytes, kpi_bytes)

    scenarios = run_all_scenarios(bonus_budgets, data)

    employee_summary = [
        {
            "id":          data["ids"][i],
            "name":        data["names"][i],
            "position":    data["positions"][i],
            "annual_base": round(float(data["annual_base"][i]), 0),
            "annual_kpi":  round(float(data["annual_kpi"][i]), 3),
            "merit":       round(float(data["merit"][i]), 3),
        }
        for i in range(len(data["ids"]))
    ]

    return {
        "scenarios":         scenarios,
        "bonus_budgets":     {s: float(bonus_budgets[s]) for s in SCENARIOS},
        "annual_base_total": round(float(data["annual_base"].sum()), 0),
        "employee_summary":  employee_summary,
    }
