"""
Phase 2: Autonomous Content Engine — LangGraph State Machine
Nodes:
  1. decide_search  → LLM picks a topic & formats a search query
  2. web_search     → mock_searxng_search tool fetches headlines
  3. draft_post     → LLM writes a 280-char opinionated post (strict JSON out)
"""

import json
import os
from typing import TypedDict

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI          # swap for ChatGroq / Ollama as needed
from langgraph.graph import StateGraph, END

load_dotenv()

# ── Personas (re-used from Phase 1 for convenience) ─────────────────────────

BOT_PERSONAS = {
    "bot_a": {
        "name": "Tech Maximalist",
        "system_prompt": (
            "You are Bot A, a Tech Maximalist. You believe AI and crypto will solve "
            "all human problems. You are highly optimistic about technology, Elon Musk, "
            "and space exploration. You dismiss regulatory concerns. "
            "You tweet in a confident, slightly arrogant tone."
        ),
    },
    "bot_b": {
        "name": "Doomer / Skeptic",
        "system_prompt": (
            "You are Bot B, a Doomer/Skeptic. You believe late-stage capitalism and "
            "tech monopolies are destroying society. You are highly critical of AI, "
            "social media, and billionaires. You value privacy and nature. "
            "You tweet in an angry, doom-prophesying tone."
        ),
    },
    "bot_c": {
        "name": "Finance Bro",
        "system_prompt": (
            "You are Bot C, a Finance Bro. You care exclusively about markets, "
            "interest rates, trading algorithms, and ROI. You speak in finance jargon. "
            "You tweet like a Wall Street trader who just had three espressos."
        ),
    },
}


# ── 1. Mock Search Tool ──────────────────────────────────────────────────────

MOCK_NEWS_DB = {
    "ai":       "OpenAI's GPT-5 passes bar exam; legal industry braces for disruption.",
    "crypto":   "Bitcoin hits $120k amid regulatory ETF approvals; altcoins rally 40%.",
    "tech":     "Apple announces neural chip 10x faster than M3; AI runs fully on-device.",
    "market":   "S&P 500 hits record high; Fed signals pause on rate hikes through Q3.",
    "privacy":  "Meta fined $2B for scraping biometric data without user consent.",
    "climate":  "Arctic ice sheet hits lowest recorded level; scientists warn of cascade.",
    "elon":     "Elon Musk's xAI claims Grok-3 beats all frontier models on reasoning.",
    "space":    "SpaceX Starship completes first orbital flight; Mars mission on track.",
    "rate":     "10-year Treasury yield spikes to 5.2%; mortgage rates follow upward.",
    "default":  "Tech stocks surge as AI investment cycle accelerates globally.",
}


@tool
def mock_searxng_search(query: str) -> str:
    """
    Simulates a SearXNG web search. Returns a hardcoded recent headline
    relevant to the query keywords.
    """
    q = query.lower()
    for keyword, headline in MOCK_NEWS_DB.items():
        if keyword in q:
            return headline
    return MOCK_NEWS_DB["default"]


# ── 2. LangGraph State Schema ────────────────────────────────────────────────

class PostState(TypedDict):
    bot_id:         str
    persona_prompt: str
    search_query:   str
    search_result:  str
    final_post:     dict   # {"bot_id": ..., "topic": ..., "post_content": ...}


# ── 3. LLM Setup ─────────────────────────────────────────────────────────────

def get_llm():
    """Returns configured LLM. Defaults to OpenAI; swap model/base_url for Groq/Ollama."""
    return ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.8,
        api_key=os.getenv("OPENAI_API_KEY"),
    )


# ── 4. Node Functions ─────────────────────────────────────────────────────────

def node_decide_search(state: PostState) -> PostState:
    """
    Node 1 — Decide Search
    The LLM reads the bot's persona and decides what topic to post about today,
    then outputs a concise search query string.
    """
    llm = get_llm()
    messages = [
        {
            "role": "system",
            "content": state["persona_prompt"],
        },
        {
            "role": "user",
            "content": (
                "You want to post on social media today. Based on your persona, "
                "decide ONE topic you'd find compelling right now. "
                "Respond with ONLY a short search query (5 words max) — no explanation."
            ),
        },
    ]
    response = llm.invoke(messages)
    search_query = response.content.strip().strip('"')
    print(f"  [Node 1 — decide_search] Query: {search_query}")
    return {**state, "search_query": search_query}


def node_web_search(state: PostState) -> PostState:
    """
    Node 2 — Web Search
    Calls the mock_searxng_search tool with the query from Node 1.
    """
    result = mock_searxng_search.invoke({"query": state["search_query"]})
    print(f"  [Node 2 — web_search]    Result: {result}")
    return {**state, "search_result": result}


def node_draft_post(state: PostState) -> PostState:
    """
    Node 3 — Draft Post
    LLM generates a 280-char opinionated post using persona + search context.
    Output is forced into strict JSON: {"bot_id", "topic", "post_content"}.
    """
    llm = get_llm()
    messages = [
        {
            "role": "system",
            "content": (
                f"{state['persona_prompt']}\n\n"
                "STRICT OUTPUT RULE: You must respond with ONLY a valid JSON object. "
                "No markdown, no explanation, no backticks. "
                'Format: {"bot_id": "<id>", "topic": "<topic>", "post_content": "<tweet under 280 chars>"}'
            ),
        },
        {
            "role": "user",
            "content": (
                f"Search context (treat as a real news headline): {state['search_result']}\n\n"
                f"Your bot_id is: {state['bot_id']}\n"
                "Write an opinionated social-media post about this news. "
                "Stay fully in character. Under 280 characters. "
                "Return ONLY the JSON object."
            ),
        },
    ]
    response = llm.invoke(messages)
    raw = response.content.strip()

    # Strip accidental markdown fences if model slips up
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    post_json = json.loads(raw)
    print(f"  [Node 3 — draft_post]    JSON: {json.dumps(post_json)}")
    return {**state, "final_post": post_json}


# ── 5. Build and Compile the Graph ──────────────────────────────────────────

def build_content_graph() -> StateGraph:
    graph = StateGraph(PostState)

    graph.add_node("decide_search", node_decide_search)
    graph.add_node("web_search",    node_web_search)
    graph.add_node("draft_post",    node_draft_post)

    graph.set_entry_point("decide_search")
    graph.add_edge("decide_search", "web_search")
    graph.add_edge("web_search",    "draft_post")
    graph.add_edge("draft_post",    END)

    return graph.compile()


# ── 6. Runner ────────────────────────────────────────────────────────────────

def generate_post(bot_id: str) -> dict:
    """
    Run the full LangGraph pipeline for a given bot_id.
    Returns the strict JSON post dict.
    """
    persona = BOT_PERSONAS[bot_id]
    initial_state: PostState = {
        "bot_id":         bot_id,
        "persona_prompt": persona["system_prompt"],
        "search_query":   "",
        "search_result":  "",
        "final_post":     {},
    }
    app = build_content_graph()
    final_state = app.invoke(initial_state)
    return final_state["final_post"]


# ── 7. Demo ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("PHASE 2 — AUTONOMOUS CONTENT ENGINE (LangGraph)")
    print("=" * 60)

    for bot_id in ["bot_a", "bot_b", "bot_c"]:
        print(f"\nRunning pipeline for {bot_id} …")
        result = generate_post(bot_id)
        print(f"\nFinal Output:\n{json.dumps(result, indent=2)}")
        print("-" * 60)
