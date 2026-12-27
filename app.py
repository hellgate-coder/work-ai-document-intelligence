from pathlib import Path

import streamlit as st

import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))
from search import DocumentIndex

st.set_page_config(page_title="Document Search (demo)", layout="wide")
st.title("Document Search (demo)")
st.caption("TF-IDF search over six sample policy documents. Matches words, not meaning.")


@st.cache_resource
def load_index():
    return DocumentIndex(Path(__file__).parent / "data" / "docs")


index = load_index()
query = st.text_input("Ask a question", value="how long is research data kept")
k = st.sidebar.slider("Results", 1, 6, 3)

if query.strip():
    hits = index.search(query, k=k)
    if not hits:
        st.info("No passage matched those words.")
    for h in hits:
        with st.container(border=True):
            st.markdown(f"**{h['source']}** (chunk {h['chunk']}), score {h['score']:.2f}")
            st.write(h["text"])
