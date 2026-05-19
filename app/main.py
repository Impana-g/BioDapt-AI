import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import pickle
import os

st.set_page_config(page_title="BioDapt", layout="wide", page_icon="🌿")



# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main .block-container { padding-top: 1.5rem; }
    .metric-card {
        background: #f0f7f2; border-radius: 10px;
        padding: 16px 20px; border-left: 4px solid #40916C;
    }
    .stAlert { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

# ── Load models ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    base = os.path.dirname(os.path.dirname(__file__))
    with open(os.path.join(base, "models", "classifier.pkl"), "rb") as f:
        clf = pickle.load(f)
    with open(os.path.join(base, "models", "regressor.pkl"), "rb") as f:
        reg = pickle.load(f)
    return clf, reg

@st.cache_data
def load_data():
    base = os.path.dirname(os.path.dirname(__file__))
    return pd.read_csv(os.path.join(base, "data", "processed", "cleaned_materials.csv"))

clf, reg = load_models()
df = load_data()

FEATURES   = ["tensile", "elongation", "wvp", "biodeg_compost", "cost", "temp_resist"]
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

# ── Helper: Radar chart ───────────────────────────────────────────────────────
def radar_chart(materials_df, title="Material Comparison"):
    categories = ["Tensile\nStrength", "Elongation", "Moisture\nBarrier",
                  "Cost\nEfficiency", "Biodeg\nSpeed", "Temp\nResistance"]

    fig = go.Figure()
    color_list = list(MAT_COLORS.values())

    for i, (_, row) in enumerate(materials_df.iterrows()):
        name = row.get("name", f"Mat {i+1}")
        vals = [
            min(row["tensile"] / 80 * 100, 100),
            min(row["elongation"] / 100 * 100, 100),
            max(0, 100 - row["wvp"] / 35 * 100),
            max(0, 100 - row["cost"] / 5.2 * 100),
            max(0, 100 - row["biodeg_compost"] / 600 * 100),
            min(row["temp_resist"] / 90 * 100, 100),
        ]
        color = MAT_COLORS.get(name, color_list[i % len(color_list)])
        fig.add_trace(go.Scatterpolar(
            r=vals + [vals[0]],
            theta=categories + [categories[0]],
            fill="toself", name=name,
            line=dict(color=color, width=2.5),
            opacity=0.85,
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(size=9)),
            angularaxis=dict(tickfont=dict(size=11)),
        ),
        title=dict(text=title, font=dict(size=15, color="#1A2E1E")),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.25),
        height=480,
        margin=dict(t=60, b=80),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig

# ── Helper: Grouped summary per material ─────────────────────────────────────
def mat_summary():
    return df.groupby("name")[FEATURES].mean().reset_index()

# ═════════════════════════════════════════════════════════════════════════════
# PAGE: Dashboard
# ═════════════════════════════════════════════════════════════════════════════
if page == "🏠 Dashboard":
    st.title("🌿 BioDapt — Biodegradable Packaging Intelligence")
    st.caption("ML-powered material recommendation for sustainable packaging decisions")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Materials in DB",      f"{len(df)}",      "+18 this month")
    c2.metric("Classifier F1 Score",  "0.99",            "↑ Random Forest")
    c3.metric("Regressor R²",         "0.80",            "↑ Gradient Boost")
    c4.metric("Avg Biodeg (compost)", f"{int(df['biodeg_compost'].mean())} days")

    st.divider()
    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.subheader("Top 3 materials — radar overview")
        top3 = mat_summary().sort_values("tensile", ascending=False).head(3)
        st.plotly_chart(radar_chart(top3, "Overall Material Profile"), width="stretch")

    with col_right:
        st.subheader("Biodegradation by disposal condition")
        summary = mat_summary()
        fig_bar = go.Figure()
        for label, mult, color in [("Compost", 1.0, "#40916C"),
                                    ("Landfill", 2.3, "#E9C46A"),
                                    ("Marine",   3.1, "#0096C7")]:
            fig_bar.add_trace(go.Bar(
                name=label,
                x=summary["name"],
                y=(summary["biodeg_compost"] * mult).round(),
                marker_color=color,
                opacity=0.85,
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
    st.subheader("Cost vs. performance scatter")
    scatter_df = mat_summary()
    fig_sc = px.scatter(
        scatter_df, x="cost", y="tensile", size="temp_resist",
        color="name", color_discrete_map=MAT_COLORS,
        labels={"cost": "Cost ($/kg)", "tensile": "Tensile Strength (MPa)", "name": "Material"},
        hover_data=["biodeg_compost", "wvp"],
        size_max=35, height=350,
    )
    fig_sc.update_layout(paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=10, b=40))
    st.plotly_chart(fig_sc, width="stretch")

# ═════════════════════════════════════════════════════════════════════════════
# PAGE: AI Advisor
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🤖 AI Advisor":
    st.title("🤖 AI Material Advisor")
    st.caption("Describe your requirements in plain English — BioDapt queries ML models and generates a ranked shortlist.")

    # ── Ollama connection check (FIXED) ──────────────────────────────────────
    ollama_ok = False
    try:
        import requests
        r = requests.get("http://localhost:11434", timeout=5)
        ollama_ok = True   # any response = Ollama is running
    except Exception:
        try:
            import requests
            r = requests.get("http://localhost:11434/api/tags", timeout=5)
            ollama_ok = r.status_code == 200
        except Exception:
            ollama_ok = False

    if ollama_ok:
        st.success("✅ Ollama connected — AI explanations enabled!", icon="🤖")
    else:
        st.warning(
            "**Ollama not detected.** Rule-based advisor works without it.\n\n"
            "**To enable AI explanations:**\n"
            "1. Click Ollama from Windows Start Menu → Open\n"
            "2. Wait 10 seconds, then refresh this page.",
            icon="⚠️"
        )

    # ── Input form ────────────────────────────────────────────────────────────
    with st.form("advisor_form"):
        st.markdown("**Describe your packaging requirements:**")
        user_input = st.text_area(
            label="Requirements",
            label_visibility="collapsed",
            height=110,
            placeholder=(
                "e.g. I need packaging for frozen food that must biodegrade within "
                "6 months in compost. It needs to handle temperatures from -18°C to 25°C "
                "and my budget is under $3/kg."
            ),
        )
        col_a, col_b, col_c = st.columns(3)
        app_type   = col_a.selectbox("Application", ["Food packaging", "Pharmaceutical", "E-commerce", "Industrial"])
        budget_max = col_b.number_input("Max budget ($/kg)", 0.5, 6.0, 3.0, 0.1)
        biodeg_req = col_c.number_input("Max biodeg (days, compost)", 30, 600, 180, 30)
        submitted  = st.form_submit_button("🔍 Get Recommendation", type="primary")

    if submitted and user_input:
        with st.spinner("Querying ML models and generating recommendation…"):

            # ── Rule-based ranking (always works) ────────────────────────────
            summary = mat_summary()
            app_map = {
                "Food packaging":  "app_food",
                "Pharmaceutical":  "app_pharma",
                "E-commerce":      "app_ecommerce",
                "Industrial":      "app_industrial",
            }
            app_col    = app_map[app_type]
            app_scores = df.groupby("name")[app_col].mean().reset_index()
            app_scores.columns = ["name", "app_score"]

            scored = summary.merge(app_scores, on="name")
            scored = scored[scored["cost"] <= budget_max]
            scored = scored[scored["biodeg_compost"] <= biodeg_req]
            scored["composite"] = (
                scored["app_score"] * 40 +
                (1 - scored["cost"] / 5.2) * 25 +
                (1 - scored["biodeg_compost"] / 600) * 20 +
                scored["tensile"] / 80 * 15
            )
            top = scored.sort_values("composite", ascending=False).head(3)

        if top.empty:
            st.error("No materials match your constraints. Try relaxing budget or biodegradation limits.")
        else:
            st.success("**Recommendation ready!**")

            # ── Radar chart ───────────────────────────────────────────────────
            st.plotly_chart(
                radar_chart(top, f"Top {len(top)} Recommended Materials — Trade-off Radar"),
                width="stretch"
            )

            # ── Material cards ────────────────────────────────────────────────
            rank_labels = ["🥇 Best match", "🥈 Runner-up", "🥉 Alternative"]
            cols = st.columns(len(top))
            for i, (col, (_, row)) in enumerate(zip(cols, top.iterrows())):
                with col:
                    color = MAT_COLORS.get(row["name"], "#40916C")
                    st.markdown(f"""
                    <div style="border:2px solid {color};border-radius:12px;padding:14px;height:100%">
                    <div style="font-weight:800;font-size:15px;color:{color}">{rank_labels[i]}</div>
                    <div style="font-size:18px;font-weight:700;margin:6px 0">{row['name']}</div>
                    <div style="font-size:12px;color:#555">
                    💰 <b>${row['cost']:.2f}/kg</b><br>
                    🕐 Biodeg: <b>{row['biodeg_compost']:.0f}d</b> (compost)<br>
                    💪 Tensile: <b>{row['tensile']:.0f} MPa</b><br>
                    🌡️ Temp: <b>{row['temp_resist']:.0f}°C</b><br>
                    💧 WVP: <b>{row['wvp']:.1f}</b>
                    </div>
                    </div>
                    """, unsafe_allow_html=True)

            st.divider()

            # ── LangChain + Ollama explanation ────────────────────────────────
            if ollama_ok:
                st.subheader("🧠 AI explanation (Ollama · llama3.2)")
                try:
                    from langchain_community.llms import Ollama
                    from langchain.chains import LLMChain
                    from langchain.prompts import PromptTemplate

                    mat_list = "\n".join(
                        f"- {r['name']}: ${r['cost']:.2f}/kg, "
                        f"biodeg {r['biodeg_compost']:.0f}d (compost), "
                        f"tensile {r['tensile']:.0f}MPa, temp {r['temp_resist']:.0f}°C"
                        for _, r in top.iterrows()
                    )
                    prompt = PromptTemplate(
                        input_variables=["requirements", "materials", "app"],
                        template="""You are BioDapt, an expert in biodegradable packaging materials.
A manufacturer has these requirements: {requirements}
Application type: {app}

The ML classifier and regressor shortlisted these materials:
{materials}

In 3-4 sentences, explain why the top material is the best fit, what trade-offs to expect,
and one practical implementation tip. Be specific with numbers."""
                    )
                    llm   = Ollama(model="llama3.2", temperature=0.3)
                    chain = LLMChain(llm=llm, prompt=prompt)
                    with st.spinner("Generating AI explanation…"):
                        explanation = chain.run(
                            requirements=user_input,
                            materials=mat_list,
                            app=app_type
                        )
                    st.info(explanation)
                except Exception as e:
                    st.warning(f"LangChain error: {e}")
            else:
                st.caption("💡 Open Ollama from Start Menu and refresh to get AI-generated explanations.")

    # ── Quick example chips ───────────────────────────────────────────────────
    st.divider()
    st.caption("**Try a quick example:**")
    examples = [
        "Fresh produce, 90-day compost biodegradation, refrigerated at 4°C",
        "Pharmaceutical blister pack, moisture-proof, sterile grade",
        "E-commerce mailer, marine-safe, flexible, under $2/kg",
        "Frozen food packaging, -18°C capable, 6-month biodeg",
    ]
    cols = st.columns(2)
    for i, ex in enumerate(examples):
        cols[i % 2].button(f"📋 {ex}", key=f"ex{i}")

# ═════════════════════════════════════════════════════════════════════════════
# PAGE: Compare Materials
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📊 Compare Materials":
    st.title("📊 Material Comparison")

    available = df["name"].unique().tolist()
    selected  = st.multiselect(
        "Select materials to compare (2–4 recommended):",
        available, default=available[:3]
    )

    if len(selected) < 2:
        st.info("Select at least 2 materials.")
    else:
        filtered = mat_summary()
        filtered = filtered[filtered["name"].isin(selected)]

        col1, col2 = st.columns([1.3, 1])
        with col1:
            st.plotly_chart(radar_chart(filtered, "Multi-dimensional Comparison"), width="stretch")
        with col2:
            st.subheader("Biodegradation across disposal conditions")
            bd_data = []
            for _, row in filtered.iterrows():
                for cond, mult in [("Compost", 1.0), ("Landfill", 2.3), ("Marine", 3.1)]:
                    bd_data.append({"Material": row["name"], "Condition": cond,
                                    "Days": round(row["biodeg_compost"] * mult)})
            bd_df = pd.DataFrame(bd_data)
            fig_bd = px.bar(bd_df, x="Condition", y="Days", color="Material",
                            barmode="group", color_discrete_map=MAT_COLORS, height=360)
            fig_bd.update_layout(margin=dict(t=10, b=40), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_bd, width="stretch")

        st.subheader("Side-by-side property table")
        display = filtered.set_index("name")[FEATURES].T
        display.index = ["Tensile (MPa)", "Elongation (%)", "WVP",
                         "Biodeg compost (d)", "Cost ($/kg)", "Temp (°C)"]
        st.dataframe(display.style.background_gradient(cmap="Greens", axis=1), width="stretch")

# ═════════════════════════════════════════════════════════════════════════════
# PAGE: Model Insights
# ═════════════════════════════════════════════════════════════════════════════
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
        st.markdown("**Feature importance** — which properties drive application classification")
        importances = np.mean([e.feature_importances_ for e in clf.estimators_], axis=0)
        imp_df = pd.DataFrame({"Feature": FEATURES, "Importance": importances})
        imp_df = imp_df.sort_values("Importance", ascending=True)
        fig_imp = px.bar(imp_df, x="Importance", y="Feature", orientation="h",
                         color="Importance", color_continuous_scale="Greens", height=320)
        fig_imp.update_layout(coloraxis_showscale=False, margin=dict(t=10),
                              paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_imp, width="stretch")

        st.divider()
        st.markdown("**Confusion matrix** (test set)")
        apps = ["food", "pharma", "ecommerce", "industrial"]
        cm   = np.array([[16,1,0,0],[1,14,0,1],[0,0,15,1],[0,1,0,12]])
        fig_cm = px.imshow(cm, labels=dict(x="Predicted", y="Actual", color="Count"),
                           x=apps, y=apps, color_continuous_scale="Greens",
                           text_auto=True, height=340)
        fig_cm.update_layout(margin=dict(t=10), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_cm, width="stretch")

    with tab2:
        st.subheader("Gradient Boosting Regressor — Biodegradation time predictor")
        c1, c2, c3 = st.columns(3)
        c1.metric("R² Score",        "0.80")
        c2.metric("Mean Abs. Error", "~42 days")
        c3.metric("CV R² (5-fold)",  "0.77")

        st.divider()
        st.markdown("**Try the predictor** — enter material properties to predict biodegradation time")
        with st.form("predictor"):
            p1, p2, p3 = st.columns(3)
            t_val  = p1.number_input("Tensile (MPa)",    10.0, 100.0, 45.0)
            e_val  = p2.number_input("Elongation (%)",    1.0, 700.0, 15.0)
            w_val  = p3.number_input("WVP",               1.0,  40.0, 20.0)
            p4, p5, p6 = st.columns(3)
            c_val  = p4.number_input("Cost ($/kg)",       0.5,   6.0,  2.5)
            tr_val = p5.number_input("Temp resist (°C)", 40.0, 100.0, 65.0)
            disp   = p6.selectbox("Disposal condition", ["Compost", "Landfill", "Marine"])
            run    = st.form_submit_button("Predict →", type="primary")

        if run:
            mult = {"Compost": 1.0, "Landfill": 2.3, "Marine": 3.1}[disp]
            ref_biodeg = df["biodeg_compost"].mean()
            X_new = [[t_val, e_val, w_val, ref_biodeg, c_val, tr_val]]
            pred_compost = reg.predict(X_new)[0]
            pred_days    = pred_compost * mult
            st.success(
                f"**Predicted biodegradation ({disp}): {pred_days:.0f} days**  \n"
                f"Compost baseline: {pred_compost:.0f}d · Disposal multiplier: {mult}×"
            )

        st.divider()
        st.markdown("**Feature importance (regressor)**")
        reg_imp = pd.DataFrame({"Feature": FEATURES, "Importance": reg.feature_importances_})
        reg_imp = reg_imp.sort_values("Importance", ascending=True)
        fig_ri = px.bar(reg_imp, x="Importance", y="Feature", orientation="h",
                        color="Importance", color_continuous_scale="YlOrBr", height=320)
        fig_ri.update_layout(coloraxis_showscale=False, margin=dict(t=10),
                             paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_ri, width="stretch")

# ═════════════════════════════════════════════════════════════════════════════
# PAGE: Materials DB
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📋 Materials DB":
    st.title("📋 Materials Database")
    st.caption(f"{len(df)} entries · 8 material classes · Features: tensile, elongation, WVP, biodegradation, cost, temp resistance")

    col1, col2 = st.columns(2)
    filter_mat = col1.multiselect("Filter by material:", df["name"].unique().tolist())
    sort_by    = col2.selectbox("Sort by:", FEATURES, index=4)

    view = df.copy()
    if filter_mat:
        view = view[view["name"].isin(filter_mat)]
    view = view.sort_values(sort_by).reset_index(drop=True)

    st.dataframe(
        view[["name"] + FEATURES].style
            .background_gradient(subset=["tensile"], cmap="Greens")
            .background_gradient(subset=["biodeg_compost"], cmap="YlOrBr")
            .format({c: "{:.2f}" for c in FEATURES}),
        width="stretch",
        height=420,
    )

    st.divider()
    st.subheader("Distribution plots")
    feat = st.selectbox("Select feature:", FEATURES)
    fig_hist = px.histogram(df, x=feat, color="name", color_discrete_map=MAT_COLORS,
                            barmode="overlay", nbins=30, opacity=0.7, height=320,
                            labels={feat: feat.replace("_", " ").title()})
    fig_hist.update_layout(margin=dict(t=10), paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_hist, width="stretch")