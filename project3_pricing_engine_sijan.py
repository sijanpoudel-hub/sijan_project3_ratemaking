
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Project 3 Pricing Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 1.2rem;}
.kpi-card {
    padding: 1rem 1.1rem;
    border-radius: 18px;
    background: linear-gradient(135deg, rgba(37,99,235,0.12), rgba(99,102,241,0.08));
    border: 1px solid rgba(148,163,184,0.25);
    box-shadow: 0 8px 24px rgba(15,23,42,0.08);
}
.kpi-label {font-size: 0.9rem; opacity: 0.78; margin-bottom: 0.25rem;}
.kpi-value {font-size: 1.7rem; font-weight: 700;}
.small-note {font-size: 0.88rem; opacity: 0.82;}
.section-card {
    padding: 1rem 1.1rem;
    border-radius: 18px;
    border: 1px solid rgba(148,163,184,0.25);
    background: rgba(255,255,255,0.5);
}
</style>
""", unsafe_allow_html=True)

AGES = [12, 24, 36, 48, 60]
TAIL_OPTIONS = {
    "Conservative tail (1.010)": 1.010,
    "Base tail (1.005)": 1.005,
    "Minimal tail (1.002)": 1.002,
}
FULL_CREDIBILITY_STANDARD_DEFAULT = 1081

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


def locate_csv() -> Path:
    candidates = [
        Path("classification_ratemaking_project_data.csv"),
        Path(__file__).with_name("classification_ratemaking_project_data.csv"),
        Path("/mnt/data/classification_ratemaking_project_data.csv"),
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("classification_ratemaking_project_data.csv not found in the app folder.")

@st.cache_data
def load_data(path_str: str) -> pd.DataFrame:
    raw = pd.read_csv(path_str)
    raw["proposed_policy_year_start"] = pd.to_datetime(raw["proposed_policy_year_start"])
    raw["proposed_policy_year_end"] = pd.to_datetime(raw["proposed_policy_year_end"])
    return raw

def arithmetic_average_link_ratios(df: pd.DataFrame, prefix: str):
    rows = []
    factors = {}
    detail_rows = []
    for age_1, age_2 in zip(AGES[:-1], AGES[1:]):
        c1 = f"{prefix}_loss_{age_1}"
        c2 = f"{prefix}_loss_{age_2}"
        valid = df[(df[c1].notna()) & (df[c2].notna()) & (df[c1] > 0) & (df[c2] > 0)].copy()
        valid["link_ratio"] = valid[c2] / valid[c1]
        selected = valid["link_ratio"].mean()
        factors[(age_1, age_2)] = selected
        rows.append({
            "from_age": age_1,
            "to_age": age_2,
            "observations": len(valid),
            "selected_arithmetic_average": selected,
            "simple_description": f"All rows with both {age_1} and {age_2} months available",
        })
        d = valid[["class_id", "class_description", "accident_year"]].copy()
        d["from_age"] = age_1
        d["to_age"] = age_2
        d["link_ratio"] = valid["link_ratio"].values
        detail_rows.append(d)
    return pd.DataFrame(rows), factors, pd.concat(detail_rows, ignore_index=True)

def age_to_ultimate_factors(link_ratio_dict, tail_factor: float):
    age_to_ult = {}
    running = tail_factor
    age_to_ult[60] = running
    for age in [48, 36, 24, 12]:
        next_age = {48: 60, 36: 48, 24: 36, 12: 24}[age]
        running = running * link_ratio_dict[(age, next_age)]
        age_to_ult[age] = running
    return age_to_ult

def midpoint(start_date, end_date):
    return start_date + (end_date - start_date) / 2

def build_engine(raw: pd.DataFrame, basis: str, tail: float, full_cred_std: int):
    link_table, link_ratios, link_detail = arithmetic_average_link_ratios(raw, basis)
    age_to_ult = age_to_ultimate_factors(link_ratios, tail)

    future_policy_midpoint = midpoint(
        raw["proposed_policy_year_start"].iloc[0],
        raw["proposed_policy_year_end"].iloc[0],
    )

    detail_rows = []
    for _, row in raw.iterrows():
        latest_age = int(row[f"{basis}_age_available_months"])
        latest_loss = row[f"{basis}_loss_{latest_age}"]
        atu = age_to_ult[latest_age]
        ultimate = latest_loss * atu

        ay_mid = pd.Timestamp(f"{int(row['accident_year'])}-07-01")
        years_to_future = (future_policy_midpoint - ay_mid).days / 365.25
        combined_trend_factor = (
            (1 + row["selected_annual_frequency_trend"])
            * (1 + row["selected_annual_severity_trend"])
        ) ** years_to_future
        trended_ultimate = ultimate * combined_trend_factor

        detail_rows.append({
            "class_id": row["class_id"],
            "class_description": row["class_description"],
            "accident_year": int(row["accident_year"]),
            "earned_exposures": row["earned_exposures"],
            "earned_premium": row["earned_premium"],
            "reported_claim_count": row["reported_claim_count"],
            "current_avg_premium_per_exposure": row["current_avg_premium_per_exposure"],
            "selected_basis": basis,
            "latest_age": latest_age,
            "latest_loss": latest_loss,
            "age_to_ultimate_factor": atu,
            "estimated_ultimate_loss": ultimate,
            "frequency_trend": row["selected_annual_frequency_trend"],
            "severity_trend": row["selected_annual_severity_trend"],
            "combined_trend_factor": combined_trend_factor,
            "trended_ultimate_loss": trended_ultimate,
            "variable_expense_ratio": row["variable_expense_ratio"],
            "profit_and_contingency_ratio": row["profit_and_contingency_ratio"],
            "fixed_expense_per_exposure": row["fixed_expense_per_exposure"],
            "lae_provision_ratio_to_losses": row["lae_provision_ratio_to_losses"],
        })

    detail = pd.DataFrame(detail_rows)

    class_summary = (
        detail.groupby(["class_id", "class_description"], as_index=False)
        .agg(
            earned_exposures=("earned_exposures", "sum"),
            earned_premium=("earned_premium", "sum"),
            reported_claim_count=("reported_claim_count", "sum"),
            current_avg_premium_per_exposure=("current_avg_premium_per_exposure", "mean"),
            estimated_ultimate_loss=("estimated_ultimate_loss", "sum"),
            trended_ultimate_loss=("trended_ultimate_loss", "sum"),
            variable_expense_ratio=("variable_expense_ratio", "mean"),
            profit_and_contingency_ratio=("profit_and_contingency_ratio", "mean"),
            fixed_expense_per_exposure=("fixed_expense_per_exposure", "mean"),
            lae_provision_ratio_to_losses=("lae_provision_ratio_to_losses", "mean"),
        )
    )

    class_summary["trended_loss_per_exposure"] = (
        class_summary["trended_ultimate_loss"] / class_summary["earned_exposures"]
    )

    all_class_loss_per_exposure = (
        detail["trended_ultimate_loss"].sum() / detail["earned_exposures"].sum()
    )

    class_summary["credibility"] = np.minimum(
        1.0, np.sqrt(class_summary["reported_claim_count"] / full_cred_std)
    )

    class_summary["selected_loss_per_exposure"] = (
        class_summary["credibility"] * class_summary["trended_loss_per_exposure"]
        + (1 - class_summary["credibility"]) * all_class_loss_per_exposure
    )

    class_summary["selected_loss_and_lae_per_exposure"] = (
        class_summary["selected_loss_per_exposure"]
        * (1 + class_summary["lae_provision_ratio_to_losses"])
    )

    class_summary["indicated_premium_per_exposure"] = (
        class_summary["selected_loss_and_lae_per_exposure"]
        + class_summary["fixed_expense_per_exposure"]
    ) / (
        1
        - class_summary["variable_expense_ratio"]
        - class_summary["profit_and_contingency_ratio"]
    )

    class_summary["indicated_change_vs_current"] = (
        class_summary["indicated_premium_per_exposure"]
        / class_summary["current_avg_premium_per_exposure"]
        - 1
    )

    age_to_ult_table = pd.DataFrame({
        "age_months": list(age_to_ult.keys()),
        "age_to_ultimate_factor": list(age_to_ult.values()),
    }).sort_values("age_months")

    return {
        "detail": detail,
        "class_summary": class_summary.sort_values("class_id").reset_index(drop=True),
        "link_table": link_table,
        "link_detail": link_detail,
        "age_to_ult_table": age_to_ult_table,
        "all_class_loss_per_exposure": all_class_loss_per_exposure,
        "future_policy_midpoint": future_policy_midpoint,
    }

def fmt_money(x):
    return f"${x:,.2f}"

def fmt_pct(x):
    return f"{x:.1%}"

csv_path = locate_csv()
raw = load_data(str(csv_path))

st.title("📈 Project 3 Pricing Engine")
st.caption("Advanced, traceable classification ratemaking engine built directly from the assignment CSV.")

with st.sidebar:
    st.header("Engine controls")
    selected_class = st.selectbox("Risk class", sorted(raw["class_id"].unique()))
    basis = st.radio("Development basis", ["incurred", "paid"], index=0, horizontal=True)
    tail_label = st.selectbox("Tail factor selection", list(TAIL_OPTIONS.keys()), index=1)
    tail_factor = TAIL_OPTIONS[tail_label]
    full_cred_std = st.slider("Full credibility standard (claims)", 600, 1500, FULL_CREDIBILITY_STANDARD_DEFAULT, 1)

    st.markdown("---")
    st.markdown("**Method summary**")
    st.write(
        "- Arithmetic-average age-to-age factors\n"
        "- Chain ladder to ultimate\n"
        "- Frequency × severity trend to future policy year\n"
        "- Class credibility with all-class complement\n"
        "- LAE + fixed expense + variable expense + profit load"
    )

engine = build_engine(raw, basis=basis, tail=tail_factor, full_cred_std=full_cred_std)
detail = engine["detail"]
class_summary = engine["class_summary"]
link_table = engine["link_table"]
link_detail = engine["link_detail"]
age_to_ult_table = engine["age_to_ult_table"]
all_class_loss_per_exposure = engine["all_class_loss_per_exposure"]

selected_row = class_summary[class_summary["class_id"] == selected_class].iloc[0]
selected_detail = detail[detail["class_id"] == selected_class].sort_values("accident_year")
selected_raw = raw[raw["class_id"] == selected_class].sort_values("accident_year")

c1, c2, c3, c4 = st.columns(4)
for col, label, value, note in [
    (c1, "Indicated premium / exposure", fmt_money(selected_row["indicated_premium_per_exposure"]), f"Current: {fmt_money(selected_row['current_avg_premium_per_exposure'])}"),
    (c2, "Selected loss + LAE / exposure", fmt_money(selected_row["selected_loss_and_lae_per_exposure"]), f"Credibility: {fmt_pct(selected_row['credibility'])}"),
    (c3, "Indicated rate change", fmt_pct(selected_row["indicated_change_vs_current"]), f"All-class complement: {fmt_money(all_class_loss_per_exposure)} / exposure"),
    (c4, "Reported claims", f"{int(selected_row['reported_claim_count']):,}", f"Basis: {basis.title()}, Tail: {tail_factor:.3f}"),
]:
    with col:
        st.markdown(
            f"""
            <div class='kpi-card'>
                <div class='kpi-label'>{label}</div>
                <div class='kpi-value'>{value}</div>
                <div class='small-note'>{note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Executive view",
    "Development & LDFs",
    "Selected class detail",
    "Credibility & premium build",
    "Audit trail & download",
])

with tab1:
    left, right = st.columns([1.1, 1.2])
    with left:
        overview = class_summary.copy()
        fig = px.bar(
            overview,
            x="class_id",
            y=["current_avg_premium_per_exposure", "indicated_premium_per_exposure"],
            barmode="group",
            title="Current vs indicated premium per exposure by class",
            labels={"value": "Premium per exposure", "class_id": "Class", "variable": "Metric"},
        )
        fig.update_layout(height=430, legend_title_text="")
        st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)

    with right:
        heat = detail.pivot(index="class_id", columns="accident_year", values="trended_ultimate_loss")
        fig2 = px.imshow(
            heat,
            aspect="auto",
            text_auto=".0f",
            title="Trended ultimate loss heatmap",
            labels=dict(x="Accident year", y="Class", color="Trended ultimate loss"),
        )
        fig2.update_layout(height=430)
        st.plotly_chart(fig2, use_container_width=True, config=PLOTLY_CONFIG)

    st.markdown("### Portfolio summary")
    portfolio = class_summary[[
        "class_id", "class_description", "earned_exposures", "reported_claim_count",
        "credibility", "current_avg_premium_per_exposure",
        "indicated_premium_per_exposure", "indicated_change_vs_current"
    ]].copy()
    st.dataframe(
        portfolio.style.format({
            "earned_exposures": "{:,.0f}",
            "reported_claim_count": "{:,.0f}",
            "credibility": "{:.1%}",
            "current_avg_premium_per_exposure": "${:,.2f}",
            "indicated_premium_per_exposure": "${:,.2f}",
            "indicated_change_vs_current": "{:.1%}",
        }),
        use_container_width=True,
        hide_index=True,
    )

with tab2:
    col_a, col_b = st.columns([1.1, 0.9])
    with col_a:
        st.markdown("### Selected age-to-age factors")
        st.dataframe(
            link_table.style.format({
                "selected_arithmetic_average": "{:.6f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

        fig3 = px.line(
            link_table,
            x="to_age",
            y="selected_arithmetic_average",
            markers=True,
            title=f"{basis.title()} selected link ratios",
            labels={"to_age": "Ending development age", "selected_arithmetic_average": "Selected LDF"},
        )
        fig3.update_layout(height=360)
        st.plotly_chart(fig3, use_container_width=True, config=PLOTLY_CONFIG)

    with col_b:
        st.markdown("### Age-to-ultimate factors")
        st.dataframe(
            age_to_ult_table.style.format({"age_to_ultimate_factor": "{:.6f}"}),
            use_container_width=True,
            hide_index=True,
        )

        fig4 = px.bar(
            age_to_ult_table,
            x="age_months",
            y="age_to_ultimate_factor",
            text_auto=".4f",
            title="Age-to-ultimate factors",
            labels={"age_months": "Age (months)", "age_to_ultimate_factor": "Factor"},
        )
        fig4.update_layout(height=360)
        st.plotly_chart(fig4, use_container_width=True, config=PLOTLY_CONFIG)

    st.markdown("### Experience used for selected LDFs")
    st.caption("This table shows the individual class-year observations included in each arithmetic-average age-to-age factor.")
    st.dataframe(
        link_detail.sort_values(["from_age", "class_id", "accident_year"]).style.format({"link_ratio": "{:.6f}"}),
        use_container_width=True,
        hide_index=True,
    )

with tab3:
    left, right = st.columns([1.05, 0.95])
    with left:
        st.markdown(f"### Selected class: {selected_class} — {selected_row['class_description']}")
        st.dataframe(
            selected_detail[[
                "accident_year", "earned_exposures", "reported_claim_count", "latest_age",
                "latest_loss", "age_to_ultimate_factor", "estimated_ultimate_loss",
                "combined_trend_factor", "trended_ultimate_loss"
            ]].style.format({
                "earned_exposures": "{:,.0f}",
                "reported_claim_count": "{:,.0f}",
                "latest_loss": "${:,.0f}",
                "age_to_ultimate_factor": "{:.6f}",
                "estimated_ultimate_loss": "${:,.0f}",
                "combined_trend_factor": "{:.4f}",
                "trended_ultimate_loss": "${:,.0f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

    with right:
        trend_fig = px.bar(
            selected_detail,
            x="accident_year",
            y=["estimated_ultimate_loss", "trended_ultimate_loss"],
            barmode="group",
            title="Ultimate vs trended ultimate by accident year",
            labels={"value": "Loss amount", "variable": "Metric"},
        )
        trend_fig.update_layout(height=450, legend_title_text="")
        st.plotly_chart(trend_fig, use_container_width=True, config=PLOTLY_CONFIG)

    st.markdown("### Development pattern view")
    plot_df = selected_raw[["accident_year"] + [f"{basis}_loss_{a}" for a in AGES]].copy()
    plot_df = plot_df.melt(id_vars="accident_year", var_name="age", value_name="cumulative_loss")
    plot_df["age"] = plot_df["age"].str.extract(r"(\d+)").astype(float)
    dev_fig = px.line(
        plot_df,
        x="age",
        y="cumulative_loss",
        color="accident_year",
        markers=True,
        title=f"{basis.title()} cumulative development by accident year — class {selected_class}",
        labels={"age": "Development age (months)", "cumulative_loss": "Cumulative loss"},
    )
    dev_fig.update_layout(height=420)
    st.plotly_chart(dev_fig, use_container_width=True, config=PLOTLY_CONFIG)

with tab4:
    a, b = st.columns([1.0, 1.0])
    with a:
        build = pd.DataFrame({
            "component": ["Selected loss", "LAE", "Fixed expense", "Variable exp. + profit load"],
            "amount": [
                selected_row["selected_loss_per_exposure"],
                selected_row["selected_loss_and_lae_per_exposure"] - selected_row["selected_loss_per_exposure"],
                selected_row["fixed_expense_per_exposure"],
                selected_row["indicated_premium_per_exposure"]
                - selected_row["selected_loss_and_lae_per_exposure"]
                - selected_row["fixed_expense_per_exposure"],
            ],
        })
        fig_build = px.bar(
            build,
            x="component",
            y="amount",
            title="Premium build per exposure",
            text_auto=".2f",
            labels={"amount": "Amount per exposure", "component": ""},
        )
        fig_build.update_layout(height=420, showlegend=False)
        st.plotly_chart(fig_build, use_container_width=True, config=PLOTLY_CONFIG)

    with b:
        cred_table = class_summary[[
            "class_id", "reported_claim_count", "credibility",
            "trended_loss_per_exposure", "selected_loss_per_exposure"
        ]].copy()
        scatter = px.scatter(
            cred_table,
            x="reported_claim_count",
            y="credibility",
            color="class_id",
            text="class_id",
            size="trended_loss_per_exposure",
            title="Class credibility by claim count",
            labels={"reported_claim_count": "Reported claim count", "credibility": "Credibility"},
        )
        scatter.update_traces(textposition="top center")
        scatter.update_layout(height=420, showlegend=False)
        st.plotly_chart(scatter, use_container_width=True, config=PLOTLY_CONFIG)

    st.markdown("### Selected class pricing formula")
    formula_box = st.container(border=True)
    with formula_box:
        st.markdown("#### 1) Credibility-adjusted loss cost")
        st.latex(r"""
        \text{Selected\ Loss\ per\ Exposure}
        =
        Z \times \text{Class\ Trended\ Loss\ Cost}
        +
        (1-Z) \times \text{All-Class\ Loss\ Cost}
        """)
        st.caption(
            f"For class {selected_class}, this produces a selected loss per exposure of "
            f"{fmt_money(selected_row['selected_loss_per_exposure'])}."
        )

        st.markdown("#### 2) Add LAE")
        st.latex(
            rf"""
            \text{{Selected\ Loss\ +\ LAE\ per\ Exposure}}
            =
            {selected_row['selected_loss_per_exposure']:.2f}
            \times
            (1 + {selected_row['lae_provision_ratio_to_losses']:.4f})
            =
            {selected_row['selected_loss_and_lae_per_exposure']:.2f}
            """
        )

        st.markdown("#### 3) Premium indication")
        st.latex(r"""
        \text{Indicated\ Premium\ per\ Exposure}
        =
        \frac{\text{Selected\ Loss\ +\ LAE} + \text{Fixed\ Expense}}
        {1 - \text{Variable\ Expense\ Ratio} - \text{Profit\ Provision}}
        """)
        st.latex(
            rf"""
            =
            \frac{{{selected_row['selected_loss_and_lae_per_exposure']:.2f} + {selected_row['fixed_expense_per_exposure']:.2f}}}
            {{1 - {selected_row['variable_expense_ratio']:.2f} - {selected_row['profit_and_contingency_ratio']:.2f}}}
            =
            {selected_row['indicated_premium_per_exposure']:.2f}
            """
        )
with tab5:
    st.markdown("### Full class summary")
    download_df = class_summary.copy()
    st.dataframe(
        download_df.style.format({
            "earned_exposures": "{:,.0f}",
            "earned_premium": "${:,.0f}",
            "reported_claim_count": "{:,.0f}",
            "current_avg_premium_per_exposure": "${:,.2f}",
            "estimated_ultimate_loss": "${:,.0f}",
            "trended_ultimate_loss": "${:,.0f}",
            "variable_expense_ratio": "{:.1%}",
            "profit_and_contingency_ratio": "{:.1%}",
            "fixed_expense_per_exposure": "${:,.2f}",
            "lae_provision_ratio_to_losses": "{:.1%}",
            "trended_loss_per_exposure": "${:,.2f}",
            "credibility": "{:.1%}",
            "selected_loss_per_exposure": "${:,.2f}",
            "selected_loss_and_lae_per_exposure": "${:,.2f}",
            "indicated_premium_per_exposure": "${:,.2f}",
            "indicated_change_vs_current": "{:.1%}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        label="Download class summary as CSV",
        data=download_df.to_csv(index=False).encode("utf-8"),
        file_name="project3_class_summary.csv",
        mime="text/csv",
    )

    st.markdown("### Row-level audit trail")
    st.dataframe(
        detail.sort_values(["class_id", "accident_year"]).style.format({
            "earned_exposures": "{:,.0f}",
            "earned_premium": "${:,.0f}",
            "reported_claim_count": "{:,.0f}",
            "current_avg_premium_per_exposure": "${:,.2f}",
            "latest_loss": "${:,.0f}",
            "age_to_ultimate_factor": "{:.6f}",
            "estimated_ultimate_loss": "${:,.0f}",
            "frequency_trend": "{:.1%}",
            "severity_trend": "{:.1%}",
            "combined_trend_factor": "{:.4f}",
            "trended_ultimate_loss": "${:,.0f}",
            "variable_expense_ratio": "{:.1%}",
            "profit_and_contingency_ratio": "{:.1%}",
            "fixed_expense_per_exposure": "${:,.2f}",
            "lae_provision_ratio_to_losses": "{:.1%}",
        }),
        use_container_width=True,
        hide_index=True,
    )
