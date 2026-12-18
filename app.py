"""CEO Decision-Support Agent (Marriage_Data.xlsx)."""
import json
import os

import pandas as pd
import streamlit as st
from openai import OpenAI

from analysis import (CHANNEL_SIM, DATA_LIMITS, MIN_N, NUMERIC, SEGMENTS, hw1_check, load_couples,
                      run_analysis)

MODEL = "gpt-4o-mini"
HERE = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="CEO Decision Support", layout="wide")
if "tokens" not in st.session_state:
    st.session_state.tokens = 0

# ---------------------------------------------------------------- data + sidebar
st.sidebar.title("Controls")
up = st.sidebar.file_uploader("Use a different file (optional, same columns)", type=["xlsx"])
try:
    raw = load_couples(up if up else os.path.join(HERE, "Marriage_Data.xlsx"))
except Exception as e:
    st.error(f"Could not load data: {e}")
    st.stop()
DATA_LABEL = "ACTUAL provided dataset (Marriage_Data.xlsx; its Notes sheet says it is synthetic classroom data)"

st.sidebar.subheader("Filters (apply to dashboard and agent)")
df = raw
age_grp = st.sidebar.multiselect("Target-age group", sorted(raw.target_age_group.unique()),
                                 default=sorted(raw.target_age_group.unique()))
df = df[df.target_age_group.isin(age_grp)]
eduf = st.sidebar.multiselect("Wife education", sorted(raw.EduF.unique()), default=sorted(raw.EduF.unique()))
df = df[df.EduF.isin(eduf)]
rel = st.sidebar.multiselect("Religion match", sorted(raw.religion_match.unique()),
                             default=sorted(raw.religion_match.unique()))
df = df[df.religion_match.isin(rel)]
if df.empty:
    st.warning("No couples match these filters.")
    st.stop()

st.sidebar.subheader("OpenAI")
api_key = ""
try:
    api_key = st.secrets.get("OPENAI_API_KEY", "")
except Exception:
    pass
api_key = api_key or os.getenv("OPENAI_API_KEY", "") or st.sidebar.text_input("API key", type="password")
st.sidebar.caption(f"Tokens used: {st.session_state.tokens:,} (~${st.session_state.tokens * 0.6 / 1e6:.4f} max)")

# ---------------------------------------------------------------- dashboard
st.title("CEO Decision-Support Dashboard: Matchmaking")
st.success(f"Data in use: {DATA_LABEL}")
st.warning("Key limitation: every couple in this file is already married, so we cannot see members who were "
           "never matched or who quit. 'Success' has no stated definition or time frame.")

inside = df[df.target_age_group == "Inside target ages"]
outside = df[df.target_age_group != "Inside target ages"]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Couples (filtered)", f"{len(df):,}")
m2.metric("Overall success rate", f"{df._success.mean():.1%}")
m3.metric("Success: inside target ages", f"{inside._success.mean():.1%}" if len(inside) else "n/a",
          help="Men 31-39 AND women 28-36 (HW#1 recommendation)")
m4.metric("Success: outside target ages", f"{outside._success.mean():.1%}" if len(outside) else "n/a")

a, b = st.columns(2)
with a:
    st.subheader("Success rate by wife's age")
    t = df.groupby("AgeF")["_success"].mean().round(3)
    st.bar_chart(t)
    st.caption("Shows how sharply success changes with age (very clean cutoffs are a sign of synthetic data).")
with b:
    seg = st.selectbox("Compare success rate by:", list(SEGMENTS), index=list(SEGMENTS).index("education_pairing"),
                       format_func=lambda k: f"{k}: {SEGMENTS[k]}")
    t, _ = run_analysis(df, "rate_by_segment", {"segment": seg})
    st.bar_chart(t.set_index("group")["success_rate"])
    st.dataframe(t, width="stretch", hide_index=True)
    if t.small_sample.any():
        st.warning(f"Groups with fewer than {MIN_N} couples are unreliable.")

with st.expander("SIMULATED acquisition-channel table (made-up numbers, NOT company data)"):
    st.error("SIMULATED: illustrates the PBL#1 AcquisitionChannels table. Cannot be linked to success rates.")
    st.dataframe(run_analysis(df, "channel_cost_simulated", {})[0], width="stretch", hide_index=True)

with st.expander("Check: do the HW#1 numbers hold up in the data?"):
    st.dataframe(hw1_check(raw), width="stretch", hide_index=True)
    st.caption("Computed live from the full dataset (ignores filters).")

with st.expander("Data limitations"):
    st.write(DATA_LIMITS)


# ---------------------------------------------------------------- agent
def llm(client, system, user, json_mode=False, max_tokens=450):
    kw = {"response_format": {"type": "json_object"}} if json_mode else {}
    r = client.chat.completions.create(model=MODEL, temperature=0, max_tokens=max_tokens, **kw,
                                       messages=[{"role": "system", "content": system},
                                                 {"role": "user", "content": user}])
    st.session_state.tokens += r.usage.total_tokens
    return r.choices[0].message.content


MENU = f"""Choose exactly ONE analysis:
- rate_by_segment {{segment}}: success rate per category
- count_by_segment {{segment}}: number of couples per category
- rate_by_two_segments {{segment, segment2}}: success rate per combination of two categories (use this to control for age)
- rate_by_numeric_bins {{column}}: success rate across 5 quantile bins of a numeric column
- channel_cost_simulated {{}}: SIMULATED acquisition channel costs (not real data)
segment/segment2 must be one of: {json.dumps(SEGMENTS)}
column must be one of: {json.dumps(NUMERIC)}
If the data cannot answer the question (e.g. churn, profit, who never matched, personality), use "unsupported"."""


def plan(client, q):
    raw_json = llm(client, "You route CEO questions to predefined analyses. Use column names exactly as given.",
                   f"Question: {q}\n\n{MENU}\n\nReply JSON: "
                   '{"analysis": "...", "params": {...}, "why": "one sentence"}', json_mode=True, max_tokens=200)
    spec = json.loads(raw_json)
    name, p = spec.get("analysis"), spec.get("params", {}) or {}
    if name == "unsupported":
        return spec, None
    valid = {"rate_by_segment": ["segment"], "count_by_segment": ["segment"],
             "rate_by_two_segments": ["segment", "segment2"], "rate_by_numeric_bins": ["column"],
             "channel_cost_simulated": []}
    if name not in valid or sorted(p) != sorted(valid[name]):
        return spec, "The planner returned an analysis or parameters this app does not support."
    for k, v in p.items():
        if v not in (NUMERIC if k == "column" else SEGMENTS):
            return spec, f"The planner picked a column that does not exist: {v}"
    return spec, None


def explain(client, q, table, how, notes, simulated):
    system = ("You advise a matchmaking-company CEO. Use ONLY the table and notes provided; never invent numbers, "
              "columns or causes. Plain English. Warn about small samples (small_sample=True), never claim "
              "causation, and mention when a difference may just reflect age. If the data is SIMULATED say so "
              "clearly. Markdown with three short sections: **Answer**, **Recommendation**, "
              "**Missing information / caveats**. Max 180 words.")
    user = (f"CEO question: {q}\nData: {'SIMULATED' if simulated else DATA_LABEL}\nHow calculated: {how}\n"
            f"Data limitations: {DATA_LIMITS}\nNotes: {notes}\nResult table (CSV):\n{table.head(25).to_csv(index=False)}")
    return llm(client, system, user, max_tokens=450)


st.divider()
st.header("Ask the data")
c1, c2, c3 = st.columns(3)
if c1.button("Matching: does education pairing matter once age is controlled?"):
    st.session_state.q = ("Does the education pairing of a couple change the success rate once we separate "
                          "couples inside and outside the target ages?")
if c2.button("Targeting: which husband and wife age bands succeed most?"):
    st.session_state.q = ("Which combinations of husband age band and wife age band have the highest and "
                          "lowest success rates, so we know which members to recruit?")
if c3.button("Money (simulated): which channel costs most per month?"):
    st.session_state.q = "Which acquisition channel costs the most per month?"
question = st.text_input("Ask in plain language", key="q")


if st.button("Analyze", type="primary") and question.strip():
    q_lower = question.lower()

    unsupported_terms = [
        "cancel",
        "cancellation",
        "churn",
        "quit",
        "drop out",
        "never matched",
        "why members leave"
    ]

    if any(term in q_lower for term in unsupported_terms):
        st.warning(
            "This dataset cannot answer that question. "
            "It contains only already-married couples and "
            "has no cancellation or membership-status data."
        )
        st.stop()

    if not api_key:
        st.error("Enter your OpenAI API key in the sidebar (or set OPENAI_API_KEY).")
        st.stop()

    client = OpenAI(api_key=api_key)
    try:
        with st.spinner("Planning analysis..."):
            spec, err = plan(client, question)

        if spec.get("analysis") == "unsupported":
            st.warning(
                f"This dataset cannot answer that question. "
                f"{spec.get('why', '')} See 'Data limitations' above."
            )
            st.stop()

        if err:
            st.warning(err)
            st.stop()

        name, p = spec["analysis"], spec.get("params", {}) or {}
        table, how = run_analysis(df, name, p)
        simulated = name == "channel_cost_simulated"

        notes = ["Observational data: association, not causation."]
        if "small_sample" in table and table.small_sample.any():
            notes.append(f"Groups with n<{MIN_N} are unreliable.")

        with st.spinner("Writing explanation..."):
            answer = explain(client, question, table, how, notes, simulated)

    except Exception as e:
        st.error(f"Something went wrong: {e}")
        st.stop()

    st.subheader("Result")
    (st.error if simulated else st.info)(
        "SIMULATED data" if simulated else f"Data: {DATA_LABEL}"
    )

    value_col = "success_rate" if "success_rate" in table else (
        "monthly_cost_krw" if simulated else "n"
    )

    st.bar_chart(table.set_index("group")[value_col])
    st.dataframe(table, width="stretch", hide_index=True)
    st.markdown(answer)

    with st.expander("How this was calculated"):
        st.write(how)
        st.write(f"Planner chose **{name}** with {p}. Reason: {spec.get('why', '')}")
        for n_ in notes:
            st.write("- " + n_)
