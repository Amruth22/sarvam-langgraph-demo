"""Sarvam + LangGraph multilingual RAG agent.

Run:
    python app.py "गांधी जी का जन्म कब हुआ था?"
    python app.py "What is the capital of Karnataka?"
"""
import asyncio
import io
import os
import re
import sys
from pathlib import Path
from typing import Optional, TypedDict

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", line_buffering=True)

from dotenv import load_dotenv
from langgraph.graph import StateGraph, END

from retriever import TinyRetriever
from sarvam_client import SarvamClient

load_dotenv()

CORPUS = Path(__file__).parent / "docs" / "india_facts.txt"

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_TAMIL = re.compile(r"[஀-௿]")
_TELUGU = re.compile(r"[ఀ-౿]")
_KANNADA = re.compile(r"[ಀ-೿]")


def detect_language_simple(text: str) -> str:
    """Heuristic script-based language detection.

    Real version would use Sarvam's language ID endpoint, but for the
    demo a script check covers the common Indic cases without a network
    round-trip.
    """
    if _DEVANAGARI.search(text):
        return "hi-IN"
    if _TAMIL.search(text):
        return "ta-IN"
    if _TELUGU.search(text):
        return "te-IN"
    if _KANNADA.search(text):
        return "kn-IN"
    return "en-IN"


class AgentState(TypedDict):
    query_original: str
    query_lang: str
    query_en: str
    context: str
    answer: Optional[str]


async def node_detect_language(state: AgentState) -> AgentState:
    state["query_lang"] = detect_language_simple(state["query_original"])
    return state


async def node_translate_to_en(state: AgentState) -> AgentState:
    if state["query_lang"] == "en-IN":
        state["query_en"] = state["query_original"]
        return state
    client = SarvamClient()
    state["query_en"] = await client.translate(
        text=state["query_original"],
        source_lang=state["query_lang"],
        target_lang="en-IN",
    )
    return state


async def node_retrieve(state: AgentState) -> AgentState:
    retriever = TinyRetriever(CORPUS)
    hits = retriever.top_k(state["query_en"], k=2)
    state["context"] = "\n\n".join(p for p, _ in hits)
    return state


async def node_answer(state: AgentState) -> AgentState:
    client = SarvamClient()
    target_lang_name = {
        "hi-IN": "Hindi",
        "ta-IN": "Tamil",
        "te-IN": "Telugu",
        "kn-IN": "Kannada",
        "en-IN": "English",
    }[state["query_lang"]]

    system = (
        "You are a concise factual assistant. "
        f"Answer the user's question in {target_lang_name}, "
        "using only the provided context. If the context is insufficient, say so."
    )
    user = f"CONTEXT:\n{state['context']}\n\nQUESTION:\n{state['query_original']}"
    state["answer"] = await client.chat(system=system, user=user)
    return state


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("detect_language", node_detect_language)
    g.add_node("translate_to_en", node_translate_to_en)
    g.add_node("retrieve", node_retrieve)
    g.add_node("answer", node_answer)

    g.set_entry_point("detect_language")
    g.add_edge("detect_language", "translate_to_en")
    g.add_edge("translate_to_en", "retrieve")
    g.add_edge("retrieve", "answer")
    g.add_edge("answer", END)
    return g.compile()


async def run(query: str):
    graph = build_graph()
    initial: AgentState = {
        "query_original": query,
        "query_lang": "",
        "query_en": "",
        "context": "",
        "answer": None,
    }
    final = await graph.ainvoke(initial)
    print(f"\n[lang]   {final['query_lang']}")
    print(f"[en]     {final['query_en']}")
    print(f"[ctx]    {final['context'][:200]}{'...' if len(final['context']) > 200 else ''}")
    print(f"\n[answer] {final['answer']}\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python app.py "your question here"')
        sys.exit(1)
    asyncio.run(run(" ".join(sys.argv[1:])))
