from langchain_chroma import Chroma
 
PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "multilingual_rag"
 
def create_vector_store(chunks, embedding_function):
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_function,
        persist_directory=PERSIST_DIR,
        collection_name=COLLECTION_NAME,
    )
    return vector_store
 
def load_vector_store(embedding_function):
    return Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embedding_function,
        collection_name=COLLECTION_NAME,
    )
