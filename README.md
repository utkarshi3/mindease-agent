# 🌿 MindEase — Mental Health Check-in Agent

> Built with **LangGraph** + **Llama 3.2 (Ollama)** + **Multi-turn Memory**

---

## 🎯 What It Does

MindEase is a compassionate AI agent that:
1. Listens to how you're feeling in natural language
2. Analyzes your emotional state (sentiment + intensity)
3. Routes you to the right type of support
4. Gives personalized recommendations — breathing exercises, journaling prompts, music moods, movies, art therapy, and professional resources
5. **Remembers your conversation** across multiple turns

---

## 🏗️ Architecture (LangGraph Flow)

```
User Input
    │
    ▼
┌─────────────────────┐
│  Sentiment Analyzer  │  ← Detects: positive/negative/neutral/crisis
│       Node           │    + intensity score (1–10)
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│      Router Node     │  ← Decides recommendation type:
│                      │    crisis / high_distress / mild_distress /
│                      │    positive_reinforcement / neutral_support
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Recommendation      │  ← Generates empathetic response with:
│  Engine Node         │    • Breathing exercises
│                      │    • Journaling prompts
│                      │    • Music mood suggestions
│                      │    • Movie / art therapy ideas
│                      │    • Professional resources (crisis)
└─────────┬───────────┘
          │
          ▼
     Response + Memory Update (multi-turn)
```

---

## ⚙️ Setup

### 1. Install Ollama & Pull Llama
```bash
# Install Ollama from https://ollama.ai
ollama pull llama3.2
```

### 2. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Agent
```bash
python agent.py
```

---

## 💬 Example Conversation

```
You: I've been feeling really overwhelmed at work lately, can't sleep

[Sentiment: NEGATIVE | Intensity: 7/10]

MindEase: I hear you — that combination of work stress and disrupted sleep 
is genuinely exhausting, and it makes sense you're feeling overwhelmed...

[Gives breathing exercise + journaling prompt + calming movie suggestion]

---

You: I also had a fight with my best friend today which made it worse

[Sentiment: NEGATIVE | Intensity: 8/10]

MindEase: On top of everything you shared about work and sleep, 
a conflict with someone close to you must feel like a lot right now...

[Remembers previous context, escalates support level]
```

---

## 🗂️ State Schema

```python
AgentState = {
    "messages":            # Full conversation memory (LangGraph managed)
    "sentiment":           # positive | negative | neutral | crisis
    "intensity":           # 1–10 emotional intensity score
    "recommendation_type": # which support mode to use
    "user_input":          # latest message from user
}
```

---

## 🧩 Key LangGraph Concepts Used

| Concept | Where Used |
|---|---|
| `StateGraph` | Core graph that manages all nodes |
| `TypedDict` State | Typed state passed between nodes |
| `add_messages` | Automatic multi-turn memory management |
| `set_entry_point` | Defines first node (sentiment analyzer) |
| `add_edge` | Linear flow between nodes |
| `compile()` | Builds the runnable graph |

---

## 🆘 Crisis Resources (India)
- **iCall**: 9152987821
- **Vandrevala Foundation**: 1860-2662-345 (24/7)
- **iCall Chat**: icallhelpline.org

---

## 🔮 Possible Extensions
- Add a Streamlit/Gradio UI
- Add tool-calling for Spotify playlist search
- Add a daily mood tracking memory (persistent via SQLite)
- Add a voice interface with Whisper
