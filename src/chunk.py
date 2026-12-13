import json
import re
from bisect import bisect_right
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

PAGES_FILE = Path("data/extracted_pages.jsonl")
OUT_FILE = Path("data/chunks.jsonl")

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200

DOC_TITLES = {
    "agency_banks_commission_2026.pdf": "Conduct of Government Business by Agency Banks - Payment of Agency Commission and Oversight of ABs Directions, 2026",
    "arc_kyc_directions_2025.pdf": "Asset Reconstruction Companies - Know Your Customer Directions, 2025 (Updated as on December 29, 2025)",
    "card_transactions_directions_2026.pdf": "Digital Payments - Card-based transaction Directions, 2026",
    "commercial_banks_internal_ombudsman_2026.pdf": "Commercial Banks - Internal Ombudsman Directions, 2026",
    "cva_framework_2026.pdf": "Commercial Banks - Credit Valuation Adjustment Framework Directions, 2026",
    "fema_debt_instruments_5th_amendment_2026.pdf": "Foreign Exchange Management (Debt Instruments) (Fifth Amendment) Regulations, 2026",
    "model_risk_management_guidance_2026.pdf": "Guidance on Regulatory Principles for Model Risk Management, 2026",
    "nbfc_miscellaneous_directions_2025.pdf": "Non-Banking Financial Companies - Miscellaneous Directions, 2025 (Updated as on February 26, 2026)",
    "payments_banks_dividend_2026.pdf": "Payments Banks - Prudential Norms on Declaration of Dividend Directions, 2026",
    "rrb_dividend_2026.pdf": "Regional Rural Banks - Prudential Norms on Declaration of Dividend Directions, 2026",
    "rural_coop_banks_outsourcing_2025.pdf": "Rural Co-operative Banks - Managing Risks in Outsourcing Directions, 2025",
    "sc_st_credit_master_circular_2026.pdf": "Master Circular - Credit Facilities to Scheduled Castes and Scheduled Tribes, October 1, 2026",
    "sfb_dividend_2026.pdf": "Small Finance Banks - Prudential Norms on Declaration of Dividend Directions, 2026",
    "universal_banks_licensing_amendment_2026.pdf": "Universal Banks - Licensing Amendment Guidelines, 2026",
}

# Hindi header lines (and their garbled characters) are noise
BAD_LINE = re.compile(r"[\u0900-\u097F\ufffd]")
ONLY_NUMBER = re.compile(r"\s*\d{1,3}\s*")


def clean_page(text: str, page_num: int) -> str:
    lines = [l.rstrip() for l in text.split("\n") if not BAD_LINE.search(l)]
    # drop a leading line that is just the page number
    if lines and ONLY_NUMBER.fullmatch(lines[0]):
        lines = lines[1:]
    # drop a trailing line that is just this page's number
    if lines and ONLY_NUMBER.fullmatch(lines[-1]) and int(lines[-1]) == page_num:
        lines = lines[:-1]
    text = "\n".join(lines)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def build_doc_text(pages: list[dict]):
    """Join cleaned pages into one text and remember where each page starts."""
    parts, starts, pos = [], [], 0
    for p in pages:
        t = clean_page(p["text"], p["page"])
        starts.append(pos)
        parts.append(t)
        pos += len(t) + 2  # the "\n\n" separator
    return "\n\n".join(parts), starts


def main():
    pages_by_doc: dict[str, list[dict]] = {}
    with open(PAGES_FILE, encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            pages_by_doc.setdefault(p["source"], []).append(p)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )

    chunks = []
    print(f"{'file':50} {'chunks':>6} {'avg_len':>7}")
    for source, pages in pages_by_doc.items():
        text, starts = build_doc_text(pages)
        title = DOC_TITLES.get(source, source)
        docs = splitter.create_documents([text])

        for i, d in enumerate(docs):
            start = max(d.metadata["start_index"], 0)
            end = start + len(d.page_content) - 1
            page_start = pages[bisect_right(starts, start) - 1]["page"]
            page_end = pages[bisect_right(starts, end) - 1]["page"]
            chunks.append({
                "id": f"{source}::{i}",
                "source": source,
                "doc_title": title,
                "page_start": page_start,
                "page_end": page_end,
                "text": d.page_content,
                "embed_text": f"{title}\n\n{d.page_content}",
            })

        avg = sum(len(d.page_content) for d in docs) // len(docs)
        print(f"{source[:50]:50} {len(docs):>6} {avg:>7}")

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(chunks)} chunks to {OUT_FILE}")


if __name__ == "__main__":
    main()