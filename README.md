
# RBI Regulations Assistant (RAG)

A retrieval-augmented question-answering assistant over 14 Reserve Bank of India (RBI) Directions and circulars (277 pages). It answers only from the documents, cites the source document and page for every answer, and refuses when the documents do not contain the answer.

> **Not legal or financial advice.** This is a learning project. RBI rules change, so always check the current text on [rbi.org.in](https://www.rbi.org.in).

**Live demo:** [FILL: Hugging Face Spaces link, or remove this line]

![Screenshot of the app](docs/screenshot.png) <!-- [FILL: add a screenshot at docs/screenshot.png, or remove this line] -->

## What it does

- Answers questions such as *"What is the maximum dividend as a share of PAT for regional rural banks?"* with the figure, the exact passage and the page it came from.
- Separates near-identical documents (small finance banks, payments banks and regional rural banks have almost the same dividend directions with different numbers).
- Says *"I couldn't find this in the provided RBI documents."* when the answer is not in the corpus, instead of guessing.

## How it works

```mermaid
flowchart LR
  A["14 RBI PDFs"] --> B["Extract text + page numbers"]
  B --> C["Clean and chunk (1,200 chars, 200 overlap)<br/>document title added to every chunk"]
  C --> D["BGE-small embeddings"]
  D --> E[("Chroma vector store")]
  Q["User question"] --> R{"Dividend question?<br/>Route to one bank type"}
  R --> F["Vector search: top 30"]
  E --> F
  F --> G["Cross-encoder reranker: top 5"]
  G --> H["LLM answers from context only,<br/>cites passages [n]"]
  H --> I["Answer + source pages"]
```

| Stage | Choice |
| :--- | :--- |
| PDF parsing | PyMuPDF, one record per page so every chunk keeps its page range |
| Chunking | LangChain recursive splitter, 1,200 characters, 200 overlap, 573 chunks (567 indexed after dropping 6 tiny ones) |
| Embeddings | `BAAI/bge-small-en-v1.5`, with the document title prepended to each chunk |
| Vector store | Chroma (local, cosine distance) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` over the top 30 candidates |
| Routing | Regex rule: if a question is about dividends and names exactly one bank type, search only that bank type's document |
| LLM | Gemini through its OpenAI-compatible API ([FILL: model id you used]), temperature 0 |
| Interface | Streamlit |

## Data

The PDFs are **not** included in this repository. Download them from [rbi.org.in](https://www.rbi.org.in) (Notifications, Master Directions and Master Circulars) and save them in `data/pdfs/` using the names below. The names matter, because `src/chunk.py` maps each file name to a document title.

| File name | Document |
| :--- | :--- |
| `agency_banks_commission_2026.pdf` | Conduct of Government Business by Agency Banks: Agency Commission and Oversight Directions, 2026 |
| `arc_kyc_directions_2025.pdf` | Asset Reconstruction Companies: Know Your Customer Directions, 2025 (updated) |
| `card_transactions_directions_2026.pdf` | Digital Payments: Card-based Transaction Directions, 2026 |
| `commercial_banks_internal_ombudsman_2026.pdf` | Commercial Banks: Internal Ombudsman Directions, 2026 |
| `cva_framework_2026.pdf` | Commercial Banks: Credit Valuation Adjustment Framework Directions, 2026 |
| `fema_debt_instruments_5th_amendment_2026.pdf` | FEMA (Debt Instruments) Fifth Amendment Regulations, 2026 |
| `model_risk_management_guidance_2026.pdf` | Guidance on Regulatory Principles for Model Risk Management, 2026 |
| `nbfc_miscellaneous_directions_2025.pdf` | NBFCs: Miscellaneous Directions, 2025 (updated) |
| `payments_banks_dividend_2026.pdf` | Payments Banks: Prudential Norms on Declaration of Dividend, 2026 |
| `rrb_dividend_2026.pdf` | Regional Rural Banks: Prudential Norms on Declaration of Dividend, 2026 |
| `rural_coop_banks_outsourcing_2025.pdf` | Rural Co-operative Banks: Managing Risks in Outsourcing Directions, 2025 |
| `sc_st_credit_master_circular_2026.pdf` | Master Circular: Credit Facilities to Scheduled Castes and Scheduled Tribes (Oct 1, 2026) |
| `sfb_dividend_2026.pdf` | Small Finance Banks: Prudential Norms on Declaration of Dividend, 2026 |
| `universal_banks_licensing_amendment_2026.pdf` | Universal Banks: Licensing Amendment Guidelines, 2026 |

I excluded two documents on purpose: a one-page notice repealing the old Local Area Banks dividend directions (it contains no rules), and a 2018 circular on Relief/Savings Bonds (old, unrelated and probably superseded).

## Results

I wrote 46 questions with expected answers and the page where each answer sits. They are split into groups: 6 used while building (`dev`), 23 held-out (`new`), 4 near-duplicate-document checks (`sib`), 5 table-boundary checks (`edge`) and 8 on the six largest documents (`own`).

### Retrieval: is the right passage in the top results?

Routing is enabled in both columns, so the comparison isolates the reranker.

| Question group | Metric | Vector search only | + Reranker |
| :--- | :--- | :---: | :---: |
| All 46 | hit@1 | 0.61 | **0.83** |
| All 46 | hit@5 | 0.93 | **1.00** |
| All 46 | MRR | 0.76 | **0.89** |
| 23 held-out | hit@1 | 0.70 | 0.74 |
| 23 held-out | hit@5 | 0.91 | **1.00** |
| 23 held-out | MRR | 0.79 | 0.84 |
| 8 on the large PDFs | hit@1 | 0.62 | **1.00** |
| 8 on the large PDFs | MRR | 0.77 | **1.00** |

hit@k is the share of questions where the correct page is among the top k chunks. MRR is the average of 1 divided by the rank of the correct chunk. The reranker is used to rescue chunks that vector search ranked low; before reranking, one question had its answer outside the top 10.

### End-to-end: are the final answers correct?

An LLM compared each answer with my expected answer (46 answerable questions), plus 5 questions the documents cannot answer.

| Measure | Result |
| :--- | :---: |
| Judged correct | 45 of 46 |
| Partial | 1 |
| Incorrect | 0 |
| False refusals | 0 |
| Answers with a citation | 46 of 46 |
| Out-of-scope questions refused | 5 of 5 |

The one partial was an answer that named the right department but left out a deadline that my expected answer included and the question did not ask for.

### What the evaluation changed

- **Titles in the embedding.** The three dividend documents are near-identical; putting the document title into every chunk stopped the retriever mixing them up.
- **Reranking.** Added after a question about the regional rural bank dividend cap ranked 17th in vector search.
- **Routing.** Moved a payments-banks question from rank 5 to rank 3.
- **A boundary-checking prompt rule.** The first full run (33 questions) scored 32 correct and 1 incorrect: the model placed a 13.2% capital ratio in a "11% to 13%" bucket. I added an instruction to check numbers against range boundaries step by step. The 5 new boundary questions I wrote afterwards were all answered correctly.

## Limitations

- **The test set is small and written by me.** The 46 questions come from the same documents the system reads, and the wording is close to the source text. Treat the scores as a development signal, not an accuracy guarantee.
- **The grader is an LLM.** It is a model from the same family that writes the answers, so it may be lenient. [FILL: I manually checked N sampled answers against the PDFs and found M disagreements.]
- **Not yet tested:** paraphrased questions, questions that need two separate sections, and "which are not covered" questions. [FILL: add the results of your `hard` question set here, or leave this line as is.]
- **Run-to-run variation.** The same question was graded correct in one run and partial in the next.
- **Reranker errors remain.** The definition of "adjusted PAT" in the small finance bank directions ranks 5th, below annex examples that discuss the same formula.
- **Numeric range lookups rely on the LLM.** The boundary rule fixed the observed failure, but a more robust design would parse the tables into code.
- **Routing is a hand-written rule** that only covers the three dividend documents.
- **Amendments without their parent text.** The universal-bank licensing and FEMA amendments only answer questions about the changes themselves.
- **Documents change.** The corpus is a snapshot. The assistant does not know about circulars issued after these files.

## Run it yourself

Requires [uv](https://docs.astral.sh/uv/) and a Gemini API key (or any provider with an OpenAI-compatible API).

```bash
git clone https://github.com/soorajnair2013-byte/rbi-rag-assistant.git
cd rbi-rag-assistant
uv sync

# 1. Put the 14 PDFs in data/pdfs/ using the names in the Data table
# 2. Copy .env.example to .env and fill in your key, base URL and model id
# 3. Build the index
uv run python -m src.extract
uv run python -m src.chunk
uv run python -m src.index

# 4. Ask a question, or start the app
uv run python -m src.generate "What is the contactless card limit without PIN?"
uv run streamlit run app.py

# 5. Reproduce the evaluation
uv run python run_eval.py          # retrieval metrics, no LLM calls
uv run python eval_answers.py      # end-to-end answers, uses LLM quota
uv run python show_failures.py     # summary and any non-correct answers
```

The first run downloads two small models (about 130 MB and 90 MB) from Hugging Face.

## Project structure

```text
src/
  extract.py      PDF to one record per page
  chunk.py        cleaning, chunking, page ranges, document titles
  index.py        embeddings and Chroma index
  retrieve.py     routing, vector search, reranking
  generate.py     prompt, LLM call, citations
eval/
  questions.json  46 questions with expected answers and pages
  answer_results_final.csv   graded answers from the final run
app.py            Streamlit app
run_eval.py       retrieval evaluation
eval_answers.py   end-to-end evaluation
```

## Author

Sooraj Nair · [GitHub](https://github.com/soorajnair2013-byte) · [LinkedIn](https://www.linkedin.com/in/sooraj-nair-71780a1b4/)