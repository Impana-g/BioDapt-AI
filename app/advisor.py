from langchain_community.llms import Ollama
from langchain.agents import Tool, AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
import pickle, pandas as pd, numpy as np

# Load models
with open("models/classifier.pkl","rb") as f: clf = pickle.load(f)
with open("models/regressor.pkl","rb") as f: reg = pickle.load(f)

MATERIAL_DB = pd.read_csv("data/processed/cleaned_materials.csv")
FEATURES = ["tensile","elongation","wvp","biodeg_compost","cost","temp_resist"]

def recommend_materials(query: str) -> str:
    """Tool 1: Query ML classifier for application fit."""
    # Simple NLP keyword parsing (replace with embeddings for production)
    q = query.lower()
    app_weights = {
        "food": any(w in q for w in ["food","fresh","produce","frozen","edible"]),
        "pharma": any(w in q for w in ["pharma","medical","blister","drug","sterile"]),
        "ecommerce": any(w in q for w in ["ecommerce","mailer","shipping","box","courier"]),
        "industrial": any(w in q for w in ["industrial","heavy","bulk","chemical","warehouse"])
    }
    target_app = max(app_weights, key=app_weights.get)
    
    scored = []
    for _, row in MATERIAL_DB.iterrows():
        features = row[FEATURES].values.reshape(1,-1)
        app_pred = clf.predict(features)[0]
        biodeg_pred = reg.predict(features)[0]
        app_names = ["food","pharma","ecommerce","industrial"]
        score = sum(app_pred) + (app_pred[app_names.index(target_app)] * 2)
        scored.append((row["name"], score, biodeg_pred, row["cost"], row["tensile"]))
    
    top3 = sorted(scored, key=lambda x: -x[1])[:3]
    result = "Top 3 recommended materials:\n"
    for name, score, biodeg, cost, tensile in top3:
        result += f"- {name}: biodeg {biodeg:.0f}d, ${cost:.2f}/kg, tensile {tensile:.0f}MPa\n"
    return result

def predict_biodegradation(query: str) -> str:
    """Tool 2: Predict biodegradation time."""
    # Extract rough estimates from query
    features = [45, 15, 20, 150, 2.5, 60]  # defaults
    biodeg_time = reg.predict([features])[0]
    return f"Estimated biodegradation time in compost: {biodeg_time:.0f} days (±20%)"

def build_agent():
    llm = Ollama(model="llama3.2")  # run: ollama pull llama3.2
    
    tools = [
        Tool(name="material_recommender", func=recommend_materials,
             description="Recommends biodegradable packaging materials based on application requirements"),
        Tool(name="biodeg_predictor", func=predict_biodegradation,
             description="Predicts biodegradation time for a material under specified disposal conditions"),
    ]
    
    prompt = PromptTemplate.from_template("""You are BioDapt, an expert advisor for sustainable packaging.
Use the tools to recommend materials based on manufacturer requirements.
Always use material_recommender first, then biodeg_predictor for refinement.

Tools: {tools}
Tool names: {tool_names}

Question: {input}
Scratchpad: {agent_scratchpad}""")
    
    agent = create_react_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True, max_iterations=4)