import os

from dotenv import load_dotenv

from src.retrieve import retrieve

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "openai_compatible")
API_KEY = os.getenv("LLM_API_KEY")
MODEL = os.getenv("LLM_MODEL")
BASE_URL = os.getenv("LLM_BASE_URL") or None

SYSTEM_PROMPT = """You answer questions about Reserve Bank of India (RBI) regulations.
Rules:
1. Use ONLY the numbered context passages provided. Do not use outside knowledge.
2. Cite every fact with the passage number in square brackets, like [1] or [2][3].
3. If the passages do not contain the answer, reply exactly: "I couldn't find this in the provided RBI documents."
4. Note which document each passage comes from (for example Small Finance Banks vs Regional Rural Banks) and do not mix them up.
5. Be concise. Quote numbers and conditions exactly as given.
6. When the answer depends on which range or bucket a number falls into, check the number against each boundary step by step. "Above X and up to Y" means greater than X and at most Y. State this check in one short line before the answer."""


def build_context(chunks: list[dict]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        if c["page_start"] == c["page_end"]:
            pages = f"p.{c['page_start']}"
        else:
            pages = f"pp.{c['page_start']}-{c['page_end']}"
        blocks.append(f"[{i}] {c['doc_title']} ({pages})\n{c['text']}")
    return "\n\n".join(blocks)


def call_llm(system: str, user: str) -> str:
    if not API_KEY or not MODEL:
        raise RuntimeError("Set LLM_API_KEY and LLM_MODEL in your .env file")

    if PROVIDER == "anthropic":
        import anthropic

        client = anthropic.Anthropic(api_key=API_KEY)
        msg = client.messages.create(
            model=MODEL,
            max_tokens=2000,
            temperature=0,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return msg.content[0].text

    from openai import OpenAI

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        max_tokens=2000,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return resp.choices[0].message.content


def answer(question: str, k: int = 5) -> dict:
    chunks = retrieve(question, k=k)
    user = f"Context passages:\n\n{build_context(chunks)}\n\nQuestion: {question}"
    text = call_llm(SYSTEM_PROMPT, user)
    return {"answer": text, "sources": chunks}


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "What is the maximum dividend as a share of PAT for regional rural banks?"
    out = answer(q)
    print("\nQ:", q)
    print("\nA:", out["answer"])
    print("\nSources:")
    for i, c in enumerate(out["sources"], start=1):
        print(f"[{i}] {c['source']}  p.{c['page_start']}-{c['page_end']}")