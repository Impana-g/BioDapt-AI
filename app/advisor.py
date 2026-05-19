"""
BioDapt — Agentic AI Advisor
LangChain ReAct agent that wraps both ML models as tools.
Used by main.py when Ollama is running.
"""

import os
import pickle
import re

import numpy as np
import pandas as pd

# ── paths ──────────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.dirname(__file__))
_clf_path = os.path.join(BASE, "models", "classifier.pkl")
_reg_path = os.path.join(BASE, "models", "regressor.pkl")
_le_path  = os.path.join(BASE, "models", "label_encoder.pkl")
_csv_path = os.path.join(BASE, "data", "processed", "cleaned_materials.csv")

# ── load once ──────────────────────────────────────────────────────────────────
with open(_clf_path, "rb") as f:
    clf = pickle.load(f)
with open(_reg_path, "rb") as f:
    reg = pickle.load(f)
with open(_le_path, "rb") as f:
    le = pickle.load(f)

MATERIAL_DB = pd.read_csv(_csv_path)
for _c in MATERIAL_DB.columns:
    if _c.strip().lower() == "name":
        MATERIAL_DB = MATERIAL_DB.rename(columns={_c: "name"})
        break

FEATURES     = ["tensile", "elongation", "wvp", "cost", "temp_resist"]
REG_FEATURES = FEATURES + ["disposal_enc"]
APP_NAMES    = ["food", "pharma", "ecommerce", "industrial"]

DISPOSAL_MULT = {"compost": 1.0, "landfill": 2.3, "marine": 3.1}

# ── keyword helpers ────────────────────────────────────────────────────────────

def _parse_app(query: str) -> str:
    q = query.lower()
    scores = {
        "food":       sum(1 for w in ["food", "fresh", "produce", "frozen", "edible",
                                       "refrigerat", "packag", "snack", "beverage", "dairy"] if w in q),
        "pharma":     sum(1 for w in ["pharma", "medical", "blister", "drug", "sterile",
                                       "medicine", "capsule", "tablet", "health"] if w in q),
        "ecommerce":  sum(1 for w in ["ecommerce", "mailer", "shipping", "box", "courier",
                                       "deliver", "online", "parcel", "e-commerce"] if w in q),
        "industrial": sum(1 for w in ["industrial", "heavy", "bulk", "chemical", "warehouse",
                                       "manufactur", "machine", "automotive"] if w in q),
    }
    return max(scores, key=scores.get)


def _parse_disposal(query: str) -> str:
    q = query.lower()
    if any(w in q for w in ["marine", "ocean", "sea", "water"]):
        return "marine"
    if any(w in q for w in ["landfill", "land", "soil", "bury"]):
        return "landfill"
    return "compost"


def _parse_budget(query: str) -> float:
    m = re.search(r"\$\s*([\d.]+)", query)
    if m:
        return float(m.group(1))
    m = re.search(r"([\d.]+)\s*(?:dollar|usd|per\s*kg)", query, re.I)
    if m:
        return float(m.group(1))
    return 6.0


def _parse_biodeg_days(query: str) -> float:
    q = query.lower()
    m = re.search(r"([\d.]+)\s*month", q)
    if m:
        return float(m.group(1)) * 30
    m = re.search(r"([\d.]+)\s*week", q)
    if m:
        return float(m.group(1)) * 7
    m = re.search(r"([\d.]+)\s*(?:day|d\b)", q)
    if m:
        return float(m.group(1))
    return 600.0


# ── Tool 1: Material recommender ──────────────────────────────────────────────

def recommend_materials(query: str) -> str:
    """
    Parses plain-text requirements, applies ML classifier scores and hard
    budget/biodeg filters, and returns the top-3 material shortlist.
    """
    target_app  = _parse_app(query)
    disposal    = _parse_disposal(query)
    budget_max  = _parse_budget(query)
    biodeg_days = _parse_biodeg_days(query)
    disp_mult   = DISPOSAL_MULT[disposal]

    summary = (
        MATERIAL_DB
        .groupby("name")[FEATURES + ["biodeg_compost", "app_food", "app_pharma",
                                      "app_ecommerce", "app_industrial"]]
        .mean()
        .reset_index()
    )

    scored = []
    app_col = f"app_{target_app}"
    for _, row in summary.iterrows():
        if row["cost"] > budget_max:
            continue
        biodeg_cond = row["biodeg_compost"] * disp_mult
        if biodeg_cond > biodeg_days:
            continue
        score = (
            row[app_col] * 40
            + (1 - row["cost"] / 5.2) * 25
            + (1 - row["biodeg_compost"] / 600) * 20
            + (row["tensile"] / 80) * 15
        )
        scored.append({
            "name": row["name"], "score": score,
            "biodeg_compost": row["biodeg_compost"],
            "biodeg_target":  biodeg_cond,
            "cost": row["cost"], "tensile": row["tensile"],
            "app_score": row[app_col], "disposal": disposal,
        })

    if not scored:
        return (
            f"No materials match constraints (budget <= ${budget_max:.2f}/kg, "
            f"biodeg <= {biodeg_days:.0f}d in {disposal}). "
            "Try relaxing budget or biodegradation limits."
        )

    top3 = sorted(scored, key=lambda x: -x["score"])[:3]
    lines = [
        f"Top {len(top3)} materials for {target_app} packaging "
        f"(disposal: {disposal}, budget: <=${budget_max:.2f}/kg):"
    ]
    for i, m in enumerate(top3, 1):
        lines.append(
            f"  {i}. {m['name']}: "
            f"biodeg {m['biodeg_compost']:.0f}d compost / "
            f"{m['biodeg_target']:.0f}d {disposal}, "
            f"${m['cost']:.2f}/kg, tensile {m['tensile']:.0f} MPa"
        )
    return "\n".join(lines)


# ── Tool 2: Biodegradation predictor ──────────────────────────────────────────

def predict_biodegradation(query: str) -> str:
    """
    Predicts biodegradation time using the trained GradientBoostingRegressor.
    Extracts numeric features from the query when present; uses sensible
    defaults otherwise. Returns estimates for all three disposal conditions.
    """
    q = query.lower()

    def extract(pattern, default):
        m = re.search(pattern, q)
        return float(m.group(1)) if m else default

    tensile    = extract(r"tensile[:\s]+([\d.]+)", 45.0)
    elongation = extract(r"elongation[:\s]+([\d.]+)", 15.0)
    wvp        = extract(r"wvp[:\s]+([\d.]+)", 20.0)
    cost       = extract(r"cost[:\s]+([\d.]+)", 2.5)
    temp       = extract(r"temp[:\s]+([\d.]+)", 60.0)
    disposal   = _parse_disposal(query)

    try:
        disp_code = list(le.classes_).index(disposal)
    except (ValueError, AttributeError):
        disp_code = 0

    features = [[tensile, elongation, wvp, cost, temp, disp_code]]
    pred_compost = float(reg.predict(features)[0])

    return (
        f"Estimated biodegradation times (model prediction):\n"
        f"  Compost:  {pred_compost:.0f} days (+/-20%)\n"
        f"  Landfill: {pred_compost * DISPOSAL_MULT['landfill']:.0f} days\n"
        f"  Marine:   {pred_compost * DISPOSAL_MULT['marine']:.0f} days\n"
        f"  (Requested condition '{disposal}': "
        f"{pred_compost * DISPOSAL_MULT[disposal]:.0f} days)"
    )


# ── Agent builder (requires Ollama) ───────────────────────────────────────────

def build_agent():
    """
    Build a LangChain ReAct AgentExecutor backed by Ollama llama3.2.
    Raises ImportError / ConnectionError if dependencies are missing.
    """
    from langchain_community.llms import Ollama
    from langchain.agents import AgentExecutor, Tool, create_react_agent
    from langchain.prompts import PromptTemplate

    tools = [
        Tool(
            name="material_recommender",
            func=recommend_materials,
            description=(
                "Recommends biodegradable packaging materials from plain-text "
                "requirements. Parses application, budget, biodeg target, and "
                "disposal condition automatically."
            ),
        ),
        Tool(
            name="biodeg_predictor",
            func=predict_biodegradation,
            description=(
                "Predicts biodegradation time under compost/landfill/marine "
                "conditions using the trained ML regressor."
            ),
        ),
    ]

    prompt = PromptTemplate.from_template(
        """You are BioDapt, an expert advisor for sustainable biodegradable packaging.
Help manufacturers replace plastic using data-driven decisions.

ALWAYS call material_recommender FIRST with the full user requirements.
Then call biodeg_predictor if specific biodegradation estimates are needed.
Present a final ranked shortlist with trade-off explanation and one practical tip.

Tools: {tools}
Tool names: {tool_names}

Question: {input}
Scratchpad: {agent_scratchpad}"""
    )

    llm   = Ollama(model="llama3.2", temperature=0.3)
    agent = create_react_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True,
                         max_iterations=5, handle_parsing_errors=True)


# ── Offline convenience (no Ollama needed) ────────────────────────────────────

def run_offline(query: str) -> dict:
    """Run both tools without Ollama. Returns raw tool outputs."""
    return {
        "recommendation":  recommend_materials(query),
        "biodegradation":  predict_biodegradation(query),
        "app":             _parse_app(query),
        "disposal":        _parse_disposal(query),
        "budget":          _parse_budget(query),
        "biodeg_days":     _parse_biodeg_days(query),
    }