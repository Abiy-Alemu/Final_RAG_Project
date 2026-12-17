# Final_RAG_Project
# Project 7: RAG research assistant over financial filings

AI in Financial Services (AAU, MSc). Hybrid search + reranking + cited answers over SEC filings, with refusal when evidence is missing.

## Data
FinanceBench open sample (PatronusAI/financebench): 40 questions over the 8 filings with the most questions (not a random sample). Two are not 10-Ks (ULTA earnings release, 3M 10-Q).

## Method
- Chunks: 180 words, 40 overlap, page-tagged (5,267 chunks).
- Retrievers: BM25, dense (BAAI/bge-small-en-v1.5), hybrid (RRF); reranker cross-encoder/ms-marco-MiniLM-L-6-v2 on a pool of 30.
- Retrieval is filtered to the filing named in the question (metadata filter).
- Baseline: dense top-5 + plain prompt. Ours: hybrid + rerank top-5 + cited prompt with refusal rule.
- Generator and judge: Gemini gemini-3.5-flash-lite (the model the alias gemini-flash-lite-latest resolved to on 7 Dec 2026), temperature 0. The judge is the same model as the generator (API quota limits); it is validated by manual grading of a sample.

## Results
See final_metrics.csv, retrieval_results.csv, rerank_results.csv and error_analysis.csv (all produced by the notebook). n = 40, so differences of 1-2 questions are noise.

## Run
Open the notebook in Colab and run the cells in order. The Gemini key is requested with getpass and is never stored; leave it blank to reuse gen_cache.json and judge_cache.json. Seed: 42.

## Limitations
Small n; page-level gold evidence; same-model judge; effects of retrieval, prompt and refusal rule are not separated by an ablation.

## AI assistance
Built with help from Claude (Anthropic), Colab's assistant and Gemini. I am responsible for all code and claims.

## Repository contents
- `finrag_project7.ipynb`: the full pipeline (data, retrieval, reranker, generation, judge, metrics, manual validation).
- `gen_cache.json`, `judge_cache.json`: cached model answers and judge labels, so every number reproduces without an API key.
- `final_metrics.csv`, `retrieval_results.csv`, `rerank_results.csv`, `error_analysis.csv`, `manual_check.csv`: result files written by the notebook.
- `requirements.txt`: Python dependencies.

## Reproduce
1. Open the notebook in Google Colab (CPU is enough).
2. Upload the cache and CSV files next to the notebook.
3. Run all cells top to bottom; leave the Gemini key blank when asked.
4. The filings are downloaded from SEC EDGAR by the data cell; the questions come from the FinanceBench open sample on Hugging Face.

## Citations
Islam et al. (2023), FinanceBench; BAAI/bge-small-en-v1.5; cross-encoder/ms-marco-MiniLM-L-6-v2; rank_bm25; sentence-transformers; PyMuPDF; Google Gemini API.
