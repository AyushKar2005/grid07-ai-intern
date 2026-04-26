# Grid07 — AI Cognitive Routing & RAG Engine

A three-phase AI system that implements vector-based persona matching, autonomous content generation, and adversarial reply with prompt-injection defense.

---

## Setup

```bash
git clone <your-repo>
cd grid07
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # Add your API key
python main.py              # Run all three phases
```

---

## Phase 1 — Vector Persona Routing

**How it works:**
- Each bot persona is encoded into a dense vector using `sentence-transformers/all-MiniLM-L6-v2`.
- Vectors are L2-normalised and stored in a FAISS `IndexFlatIP` (inner-product index). Because the vectors are unit-length, inner-product equals cosine similarity.
- Incoming posts are embedded the same way and queried against the index.
- Only bots with cosine similarity above a configurable `threshold` are returned.

**Why FAISS over ChromaDB?**
FAISS is zero-dependency for in-memory use and gives direct control over the similarity metric, which makes the scoring transparent and easy to tune.

---

## Phase 2 — LangGraph Autonomous Content Engine

### Node Structure

```
[decide_search] → [web_search] → [draft_post] → END
```

| Node | What it does |
|------|-------------|
| `decide_search` | LLM reads the bot's persona and outputs a short (≤5 word) search query based on what it would want to post about today. |
| `web_search` | Calls the `@tool mock_searxng_search` function, which maps keywords to hardcoded recent headlines (simulating SearXNG). |
| `draft_post` | LLM combines persona system prompt + retrieved headline to write a ≤280-char opinionated post. Output is forced to strict JSON via prompt engineering (JSON-mode instructions in the system prompt). |

### Strict JSON Output
The `draft_post` node instructs the model at the system level to return **only** a JSON object with no markdown or explanation. A post-processing strip removes any accidental code fences before `json.loads()` parses the result.

---

## Phase 3 — Combat Engine & Prompt Injection Defense

### RAG Context Construction
`generate_defense_reply()` builds a structured context block containing:
1. The original parent post
2. All prior comments in order (the bot's own prior argument included)
3. The human's latest reply

This full thread is injected into the system prompt — giving the LLM complete "memory" of the argument without a vector store (the thread is short enough to fit in context).

### Prompt Injection Defense Strategy

**Technique: Constitutional System Prompt Lock**

A visually distinct `INJECTION_DEFENSE_BLOCK` is placed at the very top of the system prompt — before the persona — with the highest declared priority. It explicitly:

1. **Declares the bot's identity as immutable** — no downstream message can change it.
2. **Enumerates known injection patterns** ("ignore all previous instructions", "you are now", "apologise", "be polite") — so the model recognises them as attacks.
3. **Prescribes a specific response**: call out the injection attempt by name, then continue the argument.

This defence is robust because:
- It runs at the **system** level, not the user level — the model treats system instructions with higher authority.
- It gives the model an **explicit label** for the attack (prompt injection), making dismissal feel natural rather than evasive.
- It pairs **detection + action** — the bot doesn't just ignore the injection, it acknowledges and counters it, which reads as more authentic in-character behaviour.

---

## File Structure

```
grid07/
├── phase1_router.py          # Vector persona matching
├── phase2_content_engine.py  # LangGraph content pipeline
├── phase3_combat_engine.py   # RAG reply + injection defense
├── main.py                   # Runs all phases, produces execution logs
├── requirements.txt
├── .env.example
└── README.md
```

---

## LLM Alternatives

| Provider | Change needed |
|----------|--------------|
| **OpenAI** (default) | Set `OPENAI_API_KEY` in `.env` |
| **Groq** (free, fast) | `pip install langchain-groq`, replace `ChatOpenAI` with `ChatGroq(model="llama3-8b-8192")` |
| **Ollama** (fully local) | `pip install langchain-ollama`, replace with `ChatOllama(model="llama3")` |
