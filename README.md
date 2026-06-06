# Sarvam LangGraph Demo — Multilingual RAG Agent

A small LangGraph agent that answers questions in Indic languages by combining **Sarvam AI's translation + chat APIs** with a tiny local RAG corpus.

Built as a 2-hour reference project to demonstrate the LangGraph + Sarvam stack for the Sarvam AI Forward Deployed Software Engineer role.

## What it does

The graph is a 4-node supervisor pattern:

```
        ┌─────────────────────┐
        │  detect_language    │  ← classifies query (en/hi/ta/te/...)
        └──────────┬──────────┘
                   │
        ┌──────────▼──────────┐
        │  translate_to_en    │  ← Sarvam Translate API (if non-English)
        └──────────┬──────────┘
                   │
        ┌──────────▼──────────┐
        │  retrieve_context   │  ← cosine-sim over local docs
        └──────────┬──────────┘
                   │
        ┌──────────▼──────────┐
        │  answer (Sarvam)    │  ← Sarvam Chat in user's source language
        └─────────────────────┘
```

Pattern is intentional: this is the ARYA team shape (multi-agent + tool calling + RAG) using Sarvam's own APIs.

## Tech stack

- **LangGraph** — state graph + supervisor pattern
- **Sarvam Translate API** — query language normalization
- **Sarvam Chat (Sarvam-M)** — final response generation
- **Pydantic** — typed state and structured outputs
- **Python 3.10+** — async-friendly

## Quick start

```bash
# 1. Get your Sarvam API key from https://dashboard.sarvam.ai
cp .env.example .env
# Edit .env and add SARVAM_API_KEY

# 2. Install
pip install -r requirements.txt

# 3. Run
python app.py "गांधी जी का जन्म कब हुआ था?"
python app.py "What is the capital of Karnataka?"
python app.py "சர்வம் AI என்ன?"
```

## Why this matters for the FDSE role

The Sarvam FDSE JD specifically lists as preferred: **"Prior use of Sarvam models/APIs"** and **"Familiarity with LangChain, LangGraph"**. This demo crosses both signal thresholds before the recruiter screen.

The architecture also mirrors the Walmart Parts Catalog enrichment system I shipped at Genpact: LangGraph supervisor-router orchestrating multiple model calls with structured outputs — same pattern, smaller scale.

## Structure

```
sarvam-langgraph-demo/
├── README.md
├── requirements.txt
├── .env.example
├── app.py                # Main LangGraph workflow
├── sarvam_client.py      # Thin async wrapper for Sarvam APIs
├── retriever.py          # Tiny cosine-sim RAG retriever
└── docs/
    └── india_facts.txt   # Sample corpus
```

## License

MIT — feel free to fork as a starting point for your own Sarvam-stack experiments.

---
Built by [Aamruth Venkatesh](https://linkedin.com/in/aamruth-venkatesh) · 2026-06-06
