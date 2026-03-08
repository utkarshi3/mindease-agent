"""
Mental Health Check-in Agent
Built with LangGraph + Llama (Ollama) + Multi-turn memory
"""

from typing import TypedDict, Annotated, List
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import json

# ── LLM Setup ────────────────────────────────────────────────────────────────
llm = ChatOllama(model="llama3.2", temperature=0.7)

# ── State Definition ──────────────────────────────────────────────────────────
class AgentState(TypedDict):
    messages: Annotated[List, add_messages]   # full conversation memory
    sentiment: str                             # positive | negative | neutral | crisis
    intensity: int                             # 1–10 scale
    recommendation_type: str                   # what kind of help to give
    user_input: str                            # latest user message

# ── Node 1: Sentiment Analyzer ────────────────────────────────────────────────
def sentiment_analyzer(state: AgentState) -> AgentState:
    """Analyzes the emotional state from user's latest message + history."""

    user_input = state["user_input"]
    history_text = ""
    for m in state["messages"][-6:]:  # last 3 turns for context
        role = "User" if isinstance(m, HumanMessage) else "Agent"
        history_text += f"{role}: {m.content}\n"

    prompt = f"""You are an empathetic mental health sentiment analyzer.

Conversation history:
{history_text}
Latest message: "{user_input}"

Analyze the emotional state and respond ONLY with valid JSON (no extra text):
{{
  "sentiment": "positive|negative|neutral|crisis",
  "intensity": <1-10>,
  "emotions": ["list", "of", "detected", "emotions"],
  "reasoning": "brief explanation"
}}

IMPORTANT: If the user mentions self-harm, suicide, or extreme hopelessness → use "crisis"."""

    response = llm.invoke([HumanMessage(content=prompt)])

    try:
        # strip any markdown code fences if present
        raw = response.content.strip().strip("```json").strip("```").strip()
        data = json.loads(raw)
        sentiment = data.get("sentiment", "neutral")
        intensity = int(data.get("intensity", 5))
    except Exception:
        sentiment = "neutral"
        intensity = 5

    return {
        **state,
        "sentiment": sentiment,
        "intensity": intensity,
    }

# ── Node 2: Router ────────────────────────────────────────────────────────────
def router(state: AgentState) -> AgentState:
    """Decides what type of recommendation to give."""

    sentiment = state["sentiment"]
    intensity = state["intensity"]

    if sentiment == "crisis":
        rec_type = "crisis"
    elif sentiment == "negative" and intensity >= 7:
        rec_type = "high_distress"
    elif sentiment == "negative":
        rec_type = "mild_distress"
    elif sentiment == "positive":
        rec_type = "positive_reinforcement"
    else:
        rec_type = "neutral_support"

    return {**state, "recommendation_type": rec_type}

# ── Node 3: Recommendation Engine ─────────────────────────────────────────────
RECOMMENDATION_CONTEXT = {
    "crisis": """
PRIORITY: This person may be in crisis. Lead with empathy, validate feelings, 
then provide professional resources. Do NOT minimize their pain.
Resources to mention:
- iCall (India): 9152987821
- Vandrevala Foundation: 1860-2662-345 (24/7)
- iCall chat: icallhelpline.org
- Encourage them to reach out to a trusted person immediately.
""",
    "high_distress": """
The person is experiencing significant distress. Offer:
1. A short breathing exercise (4-7-8 technique)
2. One grounding journaling prompt
3. Suggest a calming movie/art therapy activity
4. Mention professional support gently
""",
    "mild_distress": """
The person is feeling somewhat low. Offer a mix of:
1. Music mood playlist suggestion (genre + why it helps)
2. A reflective journaling prompt
3. A light physical/creative activity (art, walk, stretching)
4. An uplifting movie or short film recommendation
""",
    "positive_reinforcement": """
The person is doing well! Reinforce this positively:
1. Celebrate their mood warmly
2. Suggest a journaling prompt to document this feeling
3. Recommend music that matches their vibe
4. Suggest a creative activity to channel positive energy
""",
    "neutral_support": """
The person seems okay but could use gentle engagement:
1. Ask a thoughtful check-in question
2. Offer a light journaling prompt for self-reflection
3. Suggest a mood-boosting activity or movie
4. Offer breathing exercise as a mindfulness practice
"""
}

def recommendation_engine(state: AgentState) -> AgentState:
    """Generates empathetic, personalized recommendations."""

    rec_type = state["recommendation_type"]
    user_input = state["user_input"]
    sentiment = state["sentiment"]
    intensity = state["intensity"]
    context = RECOMMENDATION_CONTEXT[rec_type]

    # Build full conversation history for multi-turn memory
    history = state["messages"]

    system_prompt = f"""You are MindEase — a warm, empathetic mental health check-in companion.
You are NOT a therapist, but you are a compassionate, knowledgeable friend.

Current emotional state detected: {sentiment} (intensity: {intensity}/10)

Your response guidelines:
{context}

Rules:
- Always acknowledge feelings FIRST before giving advice
- Be conversational, warm, and human — not clinical
- Keep responses focused and not overwhelming (max 250 words)
- Use gentle formatting: short paragraphs, no harsh lists
- Remember previous conversation context and refer back to it naturally
- End with one gentle open-ended question to keep the conversation going"""

    messages_to_send = [SystemMessage(content=system_prompt)] + history + [HumanMessage(content=user_input)]

    response = llm.invoke(messages_to_send)

    # Add both user message and AI response to memory
    updated_messages = list(state["messages"]) + [
        HumanMessage(content=user_input),
        AIMessage(content=response.content)
    ]

    return {
        **state,
        "messages": updated_messages
    }

# ── Edge Condition ─────────────────────────────────────────────────────────────
def route_to_recommendation(state: AgentState) -> str:
    return "recommendation_engine"  # always goes here after routing

# ── Build the Graph ────────────────────────────────────────────────────────────
def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("sentiment_analyzer", sentiment_analyzer)
    graph.add_node("router", router)
    graph.add_node("recommendation_engine", recommendation_engine)

    graph.set_entry_point("sentiment_analyzer")
    graph.add_edge("sentiment_analyzer", "router")
    graph.add_edge("router", "recommendation_engine")
    graph.add_edge("recommendation_engine", END)

    return graph.compile()

# ── Run the Agent ──────────────────────────────────────────────────────────────
def run_agent():
    print("\n" + "="*60)
    print("🌿  MindEase — Mental Health Check-in Agent")
    print("     Powered by LangGraph + Llama (Ollama)")
    print("="*60)
    print("Type your thoughts freely. Type 'quit' to exit.\n")

    app = build_graph()

    # Initial state with empty memory
    state: AgentState = {
        "messages": [],
        "sentiment": "neutral",
        "intensity": 5,
        "recommendation_type": "neutral_support",
        "user_input": ""
    }

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit", "bye"):
            print("\nMindEase: Take care of yourself. You're not alone. 💚\n")
            break
        if not user_input:
            continue

        state["user_input"] = user_input

        # Run through the graph
        result = app.invoke(state)

        # Update state with results (preserving memory)
        state = result

        # Get last AI message
        last_ai = next(
            (m for m in reversed(state["messages"]) if isinstance(m, AIMessage)),
            None
        )

        print(f"\n[Sentiment: {state['sentiment'].upper()} | Intensity: {state['intensity']}/10]")
        print(f"\nMindEase: {last_ai.content if last_ai else 'I hear you.'}\n")
        print("-"*60)

if __name__ == "__main__":
    run_agent()
