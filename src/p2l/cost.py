"""Cost per invoice (Rs), NPV/payback and build-vs-buy break-even. Assumptions live in configs/cost.json."""
import json
from p2l.paths import CONFIGS

def load():
    return json.load(open(CONFIGS / "cost.json"))

def rs_per_minute(a):
    return a["clerk_monthly_salary"] * a["overhead_multiplier"] / (a["working_days_per_month"] * a["productive_hours_per_day"] * 60)

def compute_costs(a):
    """Variable machine cost per invoice for each option (Rs)."""
    g = (a["gemini_in_tokens"] * a["gemini_usd_per_m_in"] + a["gemini_out_tokens"] * a["gemini_usd_per_m_out"]) / 1e6
    return {"own": a["own_vm_rupees_per_hour"] * a["own_seconds_per_invoice"] / 3600,
            "textract": a["textract_usd_per_page"] * a["usd_inr"], "azure": a["azure_usd_per_page"] * a["usd_inr"],
            "gemini": g * a["usd_inr"]}

def per_invoice(a, touchless, err_posted, acc_reviewed, compute, fixed_monthly=0.0, one_time=0.0):
    """Breakdown of Rs per invoice. Reviewed invoices: verify if extraction right, rekey if wrong."""
    m, N = rs_per_minute(a), a["invoices_per_month"]
    out = {"compute / API": compute,
           "human verify or rekey": (1 - touchless) * (acc_reviewed * a["review_minutes"] + (1 - acc_reviewed) * a["manual_minutes"]) * m,
           "human keying errors": (1 - touchless) * a["human_error_rate"] * a["cost_per_error"],
           "auto-post errors": touchless * err_posted * a["cost_per_error"],
           "run costs (fixed)": fixed_monthly / N,
           "build / integration (amortised)": one_time / (a["horizon_months"] * N)}
    out["total"] = sum(out.values())
    return out

def npv_vs_manual(a, cost_option, cost_manual, one_time):
    """3-year NPV of switching from manual (monthly savings discounted) and payback month."""
    r, N = (1 + a["discount_rate_annual"]) ** (1 / 12) - 1, a["invoices_per_month"]
    amort = one_time / (a["horizon_months"] * N)
    monthly = (cost_manual - (cost_option - amort)) * N          # running savings (excl. amortised build)
    npv, cum, payback = -one_time, -one_time, None
    for t in range(1, a["horizon_months"] + 1):
        npv += monthly / (1 + r) ** t; cum += monthly
        if payback is None and cum >= 0: payback = t
    return {"monthly saving (Rs)": monthly, "NPV 3y (Rs)": npv, "payback (months)": payback}
