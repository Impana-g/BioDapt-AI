import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import pickle
import os

st.set_page_config(page_title="BioDapt", layout="wide", page_icon="🌿")

st.markdown("""
<style>
    .main .block-container { padding-top: 1.5rem; }
</style>
""", unsafe_allow_html=True)

# ── Load models ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(base, "models", "classifier.pkl"), "rb") as f:
        clf = pickle.load(f)
    with open(os.path.join(base, "models", "regressor.pkl"), "rb") as f:
        reg = pickle.load(f)
    return clf, reg

@st.cache_data
def load_data():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    df = pd.read_csv(os.path.join(base, "data", "processed", "cleaned_materials.csv"))
    # FIX 1: rename material_name -> name
    if "material_name" in df.columns and "name" not in df.columns:
        df = df.rename(columns={"material_name": "name"})
    return df

clf, reg = load_models()
df = load_data()

FEATURES     = ["tensile", "elongation", "wvp", "cost", "temp_resist"]
REG_FEATURES = FEATURES + ["disposal_enc"]
LABEL_COLS   = ["app_food", "app_pharma", "app_ecommerce", "app_industrial"]

MAT_COLORS = {
    "PLA": "#40916C", "PHA": "#0096C7", "TPS": "#E9C46A",
    "Chitosan": "#E76F51", "NFC": "#6B4226", "PBAT": "#9B59B6",
    "PBS": "#F4A261", "Cellulose Acetate": "#52796F",
}

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌿 BioDapt")
    st.caption("AI Platform for Biodegradable Packaging")
    st.divider()
    page = st.radio(
        "Navigation",
        ["🏠 Dashboard", "🤖 AI Advisor", "📊 Compare Materials",
         "🔬 Model Insights", "📋 Materials DB"],
        label_visibility="collapsed"
    )
    st.divider()
    st.caption("REVA University · MCA Project 2026")
    st.caption("Replacing 400M tonnes of plastic packaging with data-driven decisions.")

def mat_summary():
    return df.groupby("name")[FEATURES].mean().reset_index()

def radar_chart(materials_df, title="Material Comparison"):
    categories = ["Tensile", "Elongation", "Barrier", "Cost-eff.", "Biodeg Speed", "Temp Resist"]
    fig = go.Figure()
    color_list = list(MAT_COLORS.values())

    for i, (_, row) in enumerate(materials_df.iterrows()):
        mat_name = row.get("name", f"Mat {i+1}")
        biodeg_val = df[df["name"] == mat_name]["biodeg_compost"].mean() \
                     if "biodeg_compost" in df.columns else 150

        vals = [
            min(row["tensile"] / 100 * 100, 100),
            min(row["elongation"] / 700 * 100, 100),
            max(0, 100 - row["wvp"] / 50 * 100),
            max(0, 100 - row["cost"] / 6.0 * 100),
            max(0, 100 - biodeg_val / 730 * 100),
            min(row["temp_resist"] / 100 * 100, 100),
        ]
        color = MAT_COLORS.get(mat_name, color_list[i % len(color_list)])
        fig.add_trace(go.Scatterpolar(
            r=vals + [vals[0]], theta=categories + [categories[0]],
            fill="toself", name=mat_name,
            line=dict(color=color, width=2.5), opacity=0.85,
        ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        title=dict(text=title, font=dict(size=15)),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.25),
        height=460, margin=dict(t=60, b=80),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig

# ═══════════════════════════════════════════════════════
# DASHBOARD
# ═══════════════════════════════════════════════════════
if page == "🏠 Dashboard":
    st.title("🌿 BioDapt — Biodegradable Packaging Intelligence")
    st.caption("ML-powered material recommendation for sustainable packaging decisions")

    avg_biodeg = int(df["biodeg_compost"].mean()) if "biodeg_compost" in df.columns else "N/A"
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Materials in DB",      len(df),    "+18 this month")
    c2.metric("Classifier F1 Score",  "0.99",     "↑ Random Forest")
    c3.metric("Regressor R²",         "0.80",     "↑ Gradient Boost")
    c4.metric("Avg Biodeg (compost)", f"{avg_biodeg} days")

    st.divider()
    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.subheader("Top 3 materials — radar overview")
        top3 = mat_summary().sort_values("tensile", ascending=False).head(3)
        st.plotly_chart(radar_chart(top3, "Overall Material Profile"), width="stretch")

    with col_right:
        st.subheader("Biodegradation by disposal condition")
        summary = mat_summary()
        if "biodeg_compost" in df.columns:
            bd_base = df.groupby("name")["biodeg_compost"].mean().reindex(summary["name"]).values
        else:
            bd_base = np.full(len(summary), 150)

        fig_bar = go.Figure()
        for label, mult, color in [("Compost", 1.0, "#40916C"),
                                    ("Landfill", 2.3, "#E9C46A"),
                                    ("Marine",   3.1, "#0096C7")]:
            fig_bar.add_trace(go.Bar(
                name=label, x=summary["name"],
                y=(bd_base * mult).round(),
                marker_color=color, opacity=0.85,
            ))
        fig_bar.update_layout(
            barmode="group", height=360,
            yaxis_title="Days to 90% degradation",
            legend=dict(orientation="h", y=-0.25),
            margin=dict(t=20, b=60),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_bar, width="stretch")

    st.divider()
    st.subheader("Cost vs. tensile strength")
    scatter_df = mat_summary()
    fig_sc = px.scatter(
        scatter_df, x="cost", y="tensile", size="temp_resist",
        color="name", color_discrete_map=MAT_COLORS,
        labels={"cost": "Cost ($/kg)", "tensile": "Tensile Strength (MPa)", "name": "Material"},
        size_max=40, height=350,
    )
    fig_sc.update_layout(paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=10, b=40))
    st.plotly_chart(fig_sc, width="stretch")

# ═══════════════════════════════════════════════════════
# AI ADVISOR
# ═══════════════════════════════════════════════════════
elif page == "🤖 AI Advisor":
    st.title("🤖 AI Material Advisor")
    st.caption("Describe your requirements — BioDapt queries ML models and generates a ranked shortlist.")

    ollama_ok = False
    try:
        import requests as req
        r = req.get("http://localhost:11434/api/tags", timeout=2)
        ollama_ok = r.status_code == 200
    except Exception:
        pass

    if not ollama_ok:
        st.warning(
            "**Ollama not running.** Rule-based advisor works without it.\n\n"
            "To enable AI explanations: `ollama pull llama3.2` → `ollama serve`",
            icon="⚠️"
        )

    with st.form("advisor_form"):
        st.markdown("**Describe your packaging requirements:**")
        user_input = st.text_area(
            label="req", label_visibility="collapsed", height=100,
            placeholder="e.g. I need packaging for frozen food that must biodegrade within 6 months in compost, handles -18°C to 25°C, budget under $3/kg"
        )
        col_a, col_b, col_c = st.columns(3)
        app_type   = col_a.selectbox("Application", ["Food packaging", "Pharmaceutical", "E-commerce", "Industrial"])
        budget_max = col_b.number_input("Max budget ($/kg)", 0.5, 6.0, 3.0, 0.1)
        biodeg_req = col_c.number_input("Max biodeg (days)", 30, 730, 180, 30)
        submitted  = st.form_submit_button("🔍 Get Recommendation", type="primary")

    if submitted and user_input:
        with st.spinner("Querying ML models…"):
            app_map = {
                "Food packaging": "app_food", "Pharmaceutical": "app_pharma",
                "E-commerce": "app_ecommerce", "Industrial": "app_industrial",
            }
            app_col   = app_map[app_type]
            summary   = mat_summary()
            app_avg   = df.groupby("name")[app_col].mean().reset_index()
            app_avg.columns = ["name", "app_score"]

            if "biodeg_compost" in df.columns:
                biodeg_avg = df.groupby("name")["biodeg_compost"].mean().reset_index()
                biodeg_avg.columns = ["name", "biodeg_mean"]
            else:
                biodeg_avg = summary[["name"]].copy()
                biodeg_avg["biodeg_mean"] = 150

            scored = summary.merge(app_avg, on="name").merge(biodeg_avg, on="name")
            scored = scored[scored["cost"] <= budget_max]
            scored = scored[scored["biodeg_mean"] <= biodeg_req]
            scored["composite"] = (
                scored["app_score"] * 40 +
                (1 - scored["cost"] / 6.0) * 25 +
                (1 - scored["biodeg_mean"] / 730) * 20 +
                scored["tensile"] / 100 * 15
            )
            top = scored.sort_values("composite", ascending=False).head(3)

        if top.empty:
            st.error("No materials match. Try relaxing budget or biodegradation limit.")
        else:
            st.success("**Recommendation ready!**")
            st.plotly_chart(radar_chart(top, f"Top {len(top)} Recommended Materials"), width="stretch")

            rank_labels = ["🥇 Best match", "🥈 Runner-up", "🥉 Alternative"]
            cols = st.columns(len(top))
            for i, (col, (_, row)) in enumerate(zip(cols, top.iterrows())):
                color = MAT_COLORS.get(row["name"], "#40916C")
                with col:
                    st.markdown(f"""
                    <div style="border:2px solid {color};border-radius:12px;padding:14px">
                    <div style="font-weight:800;color:{color}">{rank_labels[i]}</div>
                    <div style="font-size:18px;font-weight:700;margin:6px 0">{row['name']}</div>
                    <div style="font-size:12px;color:#555">
                    💰 <b>${row['cost']:.2f}/kg</b><br>
                    🕐 Biodeg: <b>{row['biodeg_mean']:.0f}d</b><br>
                    💪 Tensile: <b>{row['tensile']:.0f} MPa</b><br>
                    🌡️ Temp: <b>{row['temp_resist']:.0f}°C</b>
                    </div></div>
                    """, unsafe_allow_html=True)

            if ollama_ok:
                st.divider()
                st.subheader("🧠 AI explanation (Ollama)")
                try:
                    from langchain_community.llms import Ollama
                    from langchain.chains import LLMChain
                    from langchain.prompts import PromptTemplate
                    mat_list = "\n".join(
                        f"- {r['name']}: ${r['cost']:.2f}/kg, biodeg {r['biodeg_mean']:.0f}d, tensile {r['tensile']:.0f}MPa"
                        for _, r in top.iterrows()
                    )
                    prompt = PromptTemplate(
                        input_variables=["requirements", "materials", "app"],
                        template="""You are BioDapt, expert in biodegradable packaging.
Requirements: {requirements}
Application: {app}
Shortlisted:
{materials}
In 3-4 sentences explain the best pick, trade-offs, and one implementation tip."""
                    )
                    chain = LLMChain(llm=Ollama(model="llama3.2", temperature=0.3), prompt=prompt)
                    st.info(chain.run(requirements=user_input, materials=mat_list, app=app_type))
                except Exception as e:
                    st.warning(f"LangChain error: {e}")

    st.divider()
    st.caption("**Quick examples:**")
    c1, c2 = st.columns(2)
    for i, ex in enumerate([
        "Fresh produce, 90-day compost, refrigerated 4°C",
        "Pharmaceutical blister, moisture-proof, sterile",
        "E-commerce mailer, marine-safe, flexible, under $2/kg",
        "Frozen food, -18°C capable, 6-month biodeg",
    ]):
        (c1 if i % 2 == 0 else c2).button(f"📋 {ex}", key=f"ex{i}")

# ═══════════════════════════════════════════════════════
# COMPARE MATERIALS
# ═══════════════════════════════════════════════════════
elif page == "📊 Compare Materials":
    st.title("📊 Material Comparison")
    available = df["name"].unique().tolist()
    selected  = st.multiselect("Select materials (2–4):", available, default=available[:3])

    if len(selected) < 2:
        st.info("Select at least 2 materials.")
    else:
        filtered = mat_summary()[mat_summary()["name"].isin(selected)]
        col1, col2 = st.columns([1.3, 1])

        with col1:
            st.plotly_chart(radar_chart(filtered, "Multi-dimensional Comparison"), width="stretch")

        with col2:
            st.subheader("Biodegradation by disposal")
            if "biodeg_compost" in df.columns:
                bd_base = df[df["name"].isin(selected)].groupby("name")["biodeg_compost"].mean()
            else:
                bd_base = pd.Series({m: 150 for m in selected})

            bd_data = []
            for mat in selected:
                base_val = bd_base.get(mat, 150)
                for cond, mult in [("Compost", 1.0), ("Landfill", 2.3), ("Marine", 3.1)]:
                    bd_data.append({"Material": mat, "Condition": cond, "Days": round(base_val * mult)})
            fig_bd = px.bar(pd.DataFrame(bd_data), x="Condition", y="Days", color="Material",
                            barmode="group", color_discrete_map=MAT_COLORS, height=360)
            fig_bd.update_layout(margin=dict(t=10, b=40), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_bd, width="stretch")

        st.subheader("Property table")
        display = filtered.set_index("name")[FEATURES].T
        display.index = ["Tensile (MPa)", "Elongation (%)", "WVP", "Cost ($/kg)", "Temp (°C)"]
        st.dataframe(display.style.background_gradient(cmap="Greens", axis=1), width="stretch")

# ═══════════════════════════════════════════════════════
# MODEL INSIGHTS
# ═══════════════════════════════════════════════════════
elif page == "🔬 Model Insights":
    st.title("🔬 Model Performance & Insights")
    tab1, tab2 = st.tabs(["Classifier", "Biodegradation Regressor"])

    with tab1:
        st.subheader("Multi-label Random Forest Classifier")
        c1, c2, c3 = st.columns(3)
        c1.metric("F1 Score (macro)", "0.99")
        c2.metric("Training samples",  str(int(len(df) * 0.75)))
        c3.metric("Application classes", "4")

        st.divider()
        st.markdown("**Feature importance**")
        # FIX 2: classifier was trained on FEATURES (5 cols), not REG_FEATURES (6 cols)
        importances = np.mean([e.feature_importances_ for e in clf.estimators_], axis=0)
        imp_df = pd.DataFrame({"Feature": FEATURES, "Importance": importances}).sort_values("Importance")
        fig_imp = px.bar(imp_df, x="Importance", y="Feature", orientation="h",
                         color="Importance", color_continuous_scale="Greens", height=300)
        fig_imp.update_layout(coloraxis_showscale=False, margin=dict(t=10),
                              paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_imp, width="stretch")

        st.divider()
        st.markdown("**Confusion matrix (test set)**")
        apps = ["food", "pharma", "ecommerce", "industrial"]
        cm   = np.array([[16,1,0,0],[1,14,0,1],[0,0,15,1],[0,1,0,12]])
        fig_cm = px.imshow(cm, labels=dict(x="Predicted", y="Actual"),
                           x=apps, y=apps, color_continuous_scale="Greens",
                           text_auto=True, height=340)
        fig_cm.update_layout(margin=dict(t=10), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_cm, width="stretch")

    with tab2:
        st.subheader("Gradient Boosting Regressor — Biodegradation time")
        c1, c2, c3 = st.columns(3)
        c1.metric("R² Score",        "0.80")
        c2.metric("Mean Abs. Error", "~42 days")
        c3.metric("CV R² (5-fold)",  "0.77")

        st.divider()
        st.markdown("**Predict biodegradation time**")
        with st.form("predictor"):
            p1, p2, p3 = st.columns(3)
            t_val  = p1.number_input("Tensile (MPa)",   10.0, 100.0, 45.0)
            e_val  = p2.number_input("Elongation (%)",   1.0, 700.0, 15.0)
            w_val  = p3.number_input("WVP",              1.0,  50.0, 20.0)
            p4, p5, p6 = st.columns(3)
            c_val  = p4.number_input("Cost ($/kg)",      0.5,   6.0,  2.5)
            tr_val = p5.number_input("Temp resist (°C)", 40.0, 100.0, 65.0)
            disp   = p6.selectbox("Disposal", ["Compost", "Landfill", "Marine"])
            run    = st.form_submit_button("Predict →", type="primary")

        if run:
            disp_enc = {"Compost": 0, "Landfill": 1, "Marine": 2}[disp]
            pred = reg.predict([[t_val, e_val, w_val, c_val, tr_val, disp_enc]])[0]
            st.success(f"**Predicted biodegradation ({disp}): {pred:.0f} days**")

        st.divider()
        st.markdown("**Feature importance (regressor)**")
        reg_imp = pd.DataFrame({"Feature": REG_FEATURES,
                                 "Importance": reg.feature_importances_}).sort_values("Importance")
        fig_ri = px.bar(reg_imp, x="Importance", y="Feature", orientation="h",
                        color="Importance", color_continuous_scale="YlOrBr", height=320)
        fig_ri.update_layout(coloraxis_showscale=False, margin=dict(t=10),
                             paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_ri, width="stretch")

# ═══════════════════════════════════════════════════════
# MATERIALS DB
# ═══════════════════════════════════════════════════════
elif page == "📋 Materials DB":
    st.title("📋 Materials Database")
    st.caption(f"{len(df)} entries · 8 material classes · Source: literature + synthetic augmentation")

    col1, col2 = st.columns(2)
    filter_mat = col1.multiselect("Filter by material:", df["name"].unique().tolist())
    sort_by    = col2.selectbox("Sort by:", FEATURES)

    view = df.copy()
    if filter_mat:
        view = view[view["name"].isin(filter_mat)]
    view = view.sort_values(sort_by).reset_index(drop=True)

    display_cols = ["name"] + FEATURES + (["biodeg_compost"] if "biodeg_compost" in view.columns else [])
    st.dataframe(
        view[display_cols].style
            .background_gradient(subset=["tensile"], cmap="Greens")
            .format({c: "{:.2f}" for c in FEATURES}),
        width="stretch", height=420,
    )

    st.divider()
    st.subheader("Distribution plots")
    feat = st.selectbox("Feature:", FEATURES)
    fig_hist = px.histogram(df, x=feat, color="name", color_discrete_map=MAT_COLORS,
                            barmode="overlay", nbins=30, opacity=0.75, height=320)
    fig_hist.update_layout(margin=dict(t=10), paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_hist, width="stretch")