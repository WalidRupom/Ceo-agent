"""Data loading + predefined analyses (no Streamlit, no OpenAI)."""
import numpy as np
import pandas as pd

MIN_N = 30
EDU_RANK = {"High School": 0, "Associate Degree": 1, "Bachelor's": 2, "Graduate": 3}

SEGMENTS = {
    "target_age_group": "inside HW#1 target ages (men 31-39 AND women 28-36) vs outside",
    "husband_age_band": "husband age band",
    "wife_age_band": "wife age band",
    "education_pairing": "same education / husband more educated / wife more educated",
    "religion_match": "Same / Mixed / None (no affiliation)",
    "who_earns_more": "which spouse has the higher income",
    "dating_months_band": "months dated before marriage (may be reverse causation)",
    "EduM": "husband education",
    "EduF": "wife education",
    "JobM": "husband occupation",
    "JobF": "wife occupation",
}
NUMERIC = {
    "AgeM": "husband age", "AgeF": "wife age", "DateMth": "months dated",
    "IncomeM": "husband income (KRW)", "IncomeF": "wife income (KRW)",
    "HeightM": "husband height cm", "HeightF": "wife height cm",
}

DATA_LIMITS = (
    "Every row is a couple that already married, so people who never matched or quit are not in the data. "
    "'Success' has no stated definition or time frame. File notes say the data is synthetic classroom data, "
    "so results are not real-world estimates. Age strongly drives success and is mixed up with other variables "
    "(education, income, dating months), so other differences may just reflect age. "
    "No money data (fees, acquisition cost), no personality, location or children data."
)

# SIMULATED table: made-up numbers. NOT real company data.
CHANNEL_SIM = pd.DataFrame({
    "channel": ["Referral", "Instagram ads", "Search ads", "Offline events"],
    "signups_per_month": [40, 120, 70, 25],
    "cost_per_signup_krw": [30000, 85000, 110000, 150000],
})


def prepare(d):
    d = d.copy()
    d["_success"] = d["Success"].astype(float)
    d["target_age_group"] = np.where(d.AgeM.between(31, 39) & d.AgeF.between(28, 36),
                                     "Inside target ages", "Outside target ages")
    d["husband_age_band"] = pd.cut(d.AgeM, [0, 34, 39, 99], labels=["<=34", "35-39", "40+"]).astype(str)
    d["wife_age_band"] = pd.cut(d.AgeF, [0, 31, 36, 99], labels=["<=31", "32-36", "37+"]).astype(str)
    rm, rf = d.EduM.map(EDU_RANK), d.EduF.map(EDU_RANK)
    d["education_pairing"] = np.select([rm == rf, rm > rf], ["Same education", "Husband more educated"],
                                       "Wife more educated")
    d["religion_match"] = d["Religion"].fillna("None").astype(str)
    d["who_earns_more"] = np.where(d.IncomeM >= d.IncomeF, "Husband earns more", "Wife earns more")
    d["dating_months_band"] = pd.cut(d.DateMth, [0, 6, 12, 18, 99],
                                     labels=["<=6", "6-12", "12-18", "18+"]).astype(str)
    return d


def load_couples(src):
    # keep_default_na=False: the word "None" in Religion is a real category, not a missing value.
    d = pd.read_excel(src, sheet_name="Data", keep_default_na=False, na_values=[""])
    return prepare(d)


def _agg(d, keys):
    g = d.groupby(keys, dropna=False)["_success"].agg(n="count", successes="sum").reset_index()
    g["success_rate"] = (g["successes"] / g["n"]).round(3)
    g["small_sample"] = g["n"] < MIN_N
    return g


def run_analysis(d, name, p):
    if name == "count_by_segment":
        t = d.groupby(p["segment"]).size().reset_index(name="n")
        t["group"] = t[p["segment"]].astype(str)
        t["share"] = (t["n"] / t["n"].sum()).round(3)
        return t[["group", "n", "share"]].sort_values("n", ascending=False), \
            f"Counted couples in each '{p['segment']}' category."
    if name == "rate_by_segment":
        t = _agg(d, [p["segment"]])
        t["group"] = t[p["segment"]].astype(str)
        return t[["group", "n", "successes", "success_rate", "small_sample"]].sort_values("success_rate"), \
            f"Success rate = couples with Success=1 divided by all couples, per '{p['segment']}' category."
    if name == "rate_by_two_segments":
        t = _agg(d, [p["segment"], p["segment2"]])
        t["group"] = t[p["segment"]].astype(str) + " | " + t[p["segment2"]].astype(str)
        return t[["group", "n", "successes", "success_rate", "small_sample"]].sort_values("success_rate"), \
            f"Success rate for every combination of '{p['segment']}' and '{p['segment2']}'."
    if name == "rate_by_numeric_bins":
        x = d.copy()
        x["_bin"] = pd.qcut(x[p["column"]], q=5, duplicates="drop").astype(str)
        t = _agg(x, ["_bin"]).rename(columns={"_bin": "group"})
        return t[["group", "n", "successes", "success_rate", "small_sample"]], \
            f"Split '{p['column']}' into up to 5 equal-sized bins and computed the success rate per bin."
    if name == "channel_cost_simulated":
        t = CHANNEL_SIM.copy()
        t["monthly_cost_krw"] = t.signups_per_month * t.cost_per_signup_krw
        t["group"] = t["channel"]
        return t[["group", "signups_per_month", "cost_per_signup_krw", "monthly_cost_krw"]], \
            "SIMULATED table (made-up numbers, not company data): monthly cost = signups x cost per signup."
    raise ValueError("unknown analysis")


def hw1_check(d):
    core = d[d.target_age_group == "Inside target ages"]
    wb = core[core.EduF == "Bachelor's"]
    return pd.DataFrame([
        ["Couples inside target ages (M31-39 & F28-36)", len(core), "HW#1 reported 2,300"],
        ["Success rate inside target ages", f"{core._success.mean():.1%}", "HW#1 reported 89%"],
        ["Success rate outside target ages", f"{d[d.target_age_group != 'Inside target ages']._success.mean():.1%}", "-"],
        ["Wife Bachelor's, inside target ages", f"{wb._success.mean():.1%} (n={len(wb)})", "HW#1: every couple succeeded"],
        ["Same religion vs None, inside target ages",
         f"{core[core.religion_match=='Same']._success.mean():.1%} vs {core[core.religion_match=='None']._success.mean():.1%}",
         "HW#1: prefer shared religion"],
    ], columns=["Check", "Recomputed from data", "HW#1 claim"]).astype(str)
