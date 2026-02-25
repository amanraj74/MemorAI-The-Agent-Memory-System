# 🧠 MemorAI — The Agent Memory System

> **Long-term memory for intelligent conversations.**  
> Remembers preferences, constraints, technical facts, and user identity across 1,000+ turns.

![Status: Verified](https://img.shields.io/badge/Status-Hackathon%20Ready-green.svg) ![Privacy: First](https://img.shields.io/badge/Privacy-First-orange.svg)

## ⚡ Technical Highlights

- **Active Recall**: Rule-based extraction (zero LLM overhead) for preferences like language, availability, and identity.
- **Smart Overwrite**: Solves the "context vs global" problem. New preferences strictly replace old ones.
- **Persistent Storage**: Single-file SQLite database with WAL mode for high concurrency.
- **Privacy First**: Transparent system prompt, "I can remember important preferences...".

## 🚀 Quick Start

### 1. Setup Environment
```bash
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env    # Add your Groq API Key
```

### 2. Run Web Interface (Streamlit)
```bash
streamlit run streamlit_app.py
```
> **Pro Tip**: Use the sidebar to inspect "Active Memory" in real-time.

### 3. Or Run CLI
```bash
python cli.py
```

## 📂 Project Structure

- `streamlit_app.py` — The visual memory inspector & chat UI.
- `cli.py` — Fast, terminal-based chat.
- `memory_system/` — Core logic directory.
  - `extractor.py` — 12 deterministic extraction rules (Regex).
  - `storage.py` — SQLite database manager.
  - `orchestrator.py` — The brain connecting memory to LLM.

## 🛡️ Privacy & Safety
This system uses a **safe, transparent system prompt**:
> *"I can remember important preferences you choose to share, such as availability or language."*

Refusals for real-world actions (email, payments) are strictly enforced at the pre-processing layer to prevent misuse.

---
*Built for the Hackathon.*
