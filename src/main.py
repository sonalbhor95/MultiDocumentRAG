import os
from ingest import load_documents, split_text
from embeddings import get_embedding_function
from vectorstore import create_vector_store, load_vector_store, PERSIST_DIR
from rag_chain import build_rag_chain
 
DATA_FOLDER = "./data"
 
def get_or_build_store():
    embedding_function = get_embedding_function()
    if not os.path.exists(PERSIST_DIR):
        print("No vector DB found. Building one...")
        docs = load_documents(DATA_FOLDER)
        chunks = split_text(docs)
        return create_vector_store(chunks, embedding_function)
    print("Loading existing vector DB...")
    return load_vector_store(embedding_function)
 
if __name__ == "__main__":
    vector_store = get_or_build_store()
    chain = build_rag_chain(vector_store, target_language="English")
 
    while True:
        query = input("\nAsk a question (or 'exit'): ")
        if query.lower() == "exit":
            break
        print("Thinking...")
        print("\n" + chain.invoke(query))
