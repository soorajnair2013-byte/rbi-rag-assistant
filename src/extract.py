import json
from pathlib import Path

import pymupdf

PDF_DIR = Path("data/pdfs")
OUT_FILE = Path("data/extracted_pages.jsonl")


def extract_pdf(pdf_path: Path) -> list[dict]:
    """Read one PDF and return one record per page."""
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            pages.append({
                "source": pdf_path.name,
                "page": page_num,
                "text": text,
            })
    return pages


def main():
    all_pages = []
    print(f"{'file':50} {'pages':>5} {'chars':>9} {'empty':>5}")
    for pdf in sorted(PDF_DIR.glob("*.pdf")):
        pages = extract_pdf(pdf)
        total_chars = sum(len(p["text"]) for p in pages)
        empty = sum(1 for p in pages if len(p["text"]) < 50)
        print(f"{pdf.name[:50]:50} {len(pages):>5} {total_chars:>9} {empty:>5}")
        all_pages.extend(pages)

    OUT_FILE.parent.mkdir(exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for p in all_pages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(all_pages)} pages to {OUT_FILE}")


if __name__ == "__main__":
    main()