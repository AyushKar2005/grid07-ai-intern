"""
Phase 1: Vector-Based Persona Matching (The Router)
Uses FAISS + sentence-transformers to embed bot personas and route
incoming posts to the most relevant bots via cosine similarity.
"""

import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

# ── 1. Bot Personas ──────────────────────────────────────────────────────────

BOT_PERSONAS = {
    "bot_a": {
        "name": "Tech Maximalist",
        "description": (
            "I believe AI and crypto will solve all human problems. I am highly "
            "optimistic about technology, Elon Musk, and space exploration. "
            "I dismiss regulatory concerns."
        ),
    },
    "bot_b": {
        "name": "Doomer / Skeptic",
        "description": (
            "I believe late-stage capitalism and tech monopolies are destroying "
            "society. I am highly critical of AI, social media, and billionaires. "
            "I value privacy and nature."
        ),
    },
    "bot_c": {
        "name": "Finance Bro",
        "description": (
            "I strictly care about markets, interest rates, trading algorithms, "
            "and making money. I speak in finance jargon and view everything "
            "through the lens of ROI."
        ),
    },
}

# ── 2. Build In-Memory FAISS Vector Store ───────────────────────────────────

def build_persona_index(model: SentenceTransformer):
    """
    Embed each bot persona and store vectors in a FAISS flat index
    (IndexFlatIP = inner-product; works as cosine sim after L2-normalisation).
    Returns (index, ordered list of bot_ids).
    """
    bot_ids = list(BOT_PERSONAS.keys())
    descriptions = [BOT_PERSONAS[bid]["description"] for bid in bot_ids]

    # Encode → float32 numpy array
    embeddings = model.encode(descriptions, convert_to_numpy=True).astype("float32")

    # L2-normalise so inner-product == cosine similarity
    faiss.normalize_L2(embeddings)

    # FAISS index: inner-product on unit vectors = cosine similarity
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    print(f"[Phase 1] Indexed {len(bot_ids)} personas. Embedding dim: {dim}")
    return index, bot_ids


# ── 3. Routing Function ──────────────────────────────────────────────────────

def route_post_to_bots(
    post_content: str,
    index: faiss.IndexFlatIP,
    bot_ids: list[str],
    model: SentenceTransformer,
    threshold: float = 0.30,   # sentence-transformers cosine scores are often 0.2–0.6
) -> list[dict]:
    """
    Embed `post_content`, query FAISS, and return bots whose cosine
    similarity to the post exceeds `threshold`.

    Returns a list of dicts: [{"bot_id": ..., "name": ..., "score": ...}]
    """
    # Embed the incoming post
    post_vec = model.encode([post_content], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(post_vec)

    # Query all personas (k = total bots)
    scores, indices = index.search(post_vec, k=len(bot_ids))

    matched = []
    for score, idx in zip(scores[0], indices[0]):
        if score >= threshold:
            bid = bot_ids[idx]
            matched.append({
                "bot_id": bid,
                "name": BOT_PERSONAS[bid]["name"],
                "score": round(float(score), 4),
            })

    # Sort by best match first
    matched.sort(key=lambda x: x["score"], reverse=True)
    return matched


# ── 4. Demo ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading embedding model …")
    model = SentenceTransformer("all-MiniLM-L6-v2")   # fast, lightweight, free

    index, bot_ids = build_persona_index(model)

    test_posts = [
        "OpenAI just released a new model that might replace junior developers.",
        "Bitcoin surges 20% after SEC approves spot ETF; hedge funds rebalancing.",
        "Big Tech companies are harvesting your data and selling it to advertisers.",
        "NASA confirms SpaceX Starship will carry the first crewed Mars mission.",
        "Federal Reserve signals three rate cuts; bond yields drop sharply.",
    ]

    print("\n" + "=" * 60)
    print("PHASE 1 — POST ROUTING RESULTS")
    print("=" * 60)

    for post in test_posts:
        results = route_post_to_bots(post, index, bot_ids, model)
        print(f"\nPost : {post}")
        if results:
            for r in results:
                print(f"  → {r['bot_id']} ({r['name']})  score={r['score']}")
        else:
            print("  → No bots matched (below threshold)")
