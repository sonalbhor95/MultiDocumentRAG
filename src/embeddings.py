from langchain_huggingface import HuggingFaceEmbeddings
 
def get_embedding_function():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        model_kwargs={"device": "cpu"},      # set to 'cuda' if you have a GPU
        encode_kwargs={"normalize_embeddings": True},
    )


emb = get_embedding_function()
v1 = emb.embed_query("What is the refund policy?")
v2 = emb.embed_query("\u00bfCu\u00e1l es la pol\u00edtica de reembolso?")
 
import numpy as np
cos_sim = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
print(cos_sim)   # expect a high similarity score, e.g. > 0.8
