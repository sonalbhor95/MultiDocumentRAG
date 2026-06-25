TEST_CASES = [
    {"query": "What are the payment terms?", "query_lang": "English", "expected_doc_lang": "Spanish"},
    {"query": "\u0915\u0930\u093f\u092f\u0930 \u0915\u0940 \u0905\u0935\u0927\u0940 \u0915\u093f\u0924\u0928\u0940 \u0939\u0947?", "query_lang": "Hindi", "expected_doc_lang": "English"},
    {"query": "Quelle est la politique de retour?", "query_lang": "French", "expected_doc_lang": "English"},
]
 
def run_eval(vector_store):
    results = []
    for case in TEST_CASES:
        docs = vector_store.similarity_search(case["query"], k=3)
        sources = [d.metadata.get("source") for d in docs]
        results.append({**case, "retrieved_sources": sources})
    return results
