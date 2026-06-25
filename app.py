import streamlit as st
from src.embeddings import get_embedding_function
from src.vectorstore import load_vector_store, create_vector_store, PERSIST_DIR
from src.ingest import load_documents, split_text
from src.rag_chain import build_rag_chain
import os
 
st.set_page_config(page_title="Multilingual RAG", page_icon="\U0001F310", layout="wide")
st.title("\U0001F310 Multi-Language RAG Assistant")
 
LANGUAGES = ["English", "Spanish", "Hindi", "French"]
 
with st.sidebar:
    st.header("Settings")
    answer_language = st.selectbox("Answer in:", LANGUAGES)
    top_k = st.slider("Chunks to retrieve (k)", 1, 8, 4)
    if st.button("Rebuild vector database"):
        st.session_state.pop("vector_store", None)
 
@st.cache_resource
def get_store():
    embedding_function = get_embedding_function()
    if not os.path.exists(PERSIST_DIR):
        docs = load_documents("./data")
        chunks = split_text(docs)
        return create_vector_store(chunks, embedding_function)
    return load_vector_store(embedding_function)
 
vector_store = get_store()
 
if "messages" not in st.session_state:
    st.session_state.messages = []
 
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
 
if question := st.chat_input("Ask a question in any language..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
 
    chain = build_rag_chain(vector_store, target_language=answer_language, k=top_k)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating..."):
            answer = chain.invoke(question)
            st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
