# AI-Powered Document Intelligence (demo)

A working document search demo. It splits documents into overlapping passages, indexes them with TF-IDF, and returns the passages that best match a question, with the source file and chunk number.

**Status:** demo. It runs on six sample policy documents written for this demo. It is not a RAG system, does not call an LLM, and does not reproduce any results from the original project.

## How it works

1. **Chunk:** each document is split into passages of about 40 words, overlapping by 10.
2. **Index:** the passages are vectorized with TF-IDF (unigrams and bigrams, English stop words removed).
3. **Search:** a query is vectorized the same way, and passages are ranked by cosine similarity.

## Run it

```bash
pip install -r requirements.txt
python src/search.py "how long is research data kept"
pytest -q tests
```

## Limits

- TF-IDF matches words, not meaning. A query that uses different words for the same idea may not find the passage.
- The six sample documents are short and written for this demo. Results on a real document collection will differ.
- Swapping in embeddings and an LLM for answer generation would be the next step for semantic search.

## Live app

Runs as a Streamlit app. To host it on Streamlit Community Cloud: sign in at share.streamlit.io with GitHub, choose **New app**, select this repository, branch `main`, and main file `app.py`.

Live link: [add after deployment]

## Run the app locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
