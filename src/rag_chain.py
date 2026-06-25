from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
 
 
def format_docs(docs):
    return "\n\n".join(
        f"[Source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}"
        for d in docs
    )
 
 
def build_rag_chain(vector_store, target_language="English", k=4):
    llm = ChatOllama(model="llama3", temperature=0)
    retriever = vector_store.as_retriever(search_kwargs={"k": k})
 
    prompt = ChatPromptTemplate.from_template(
    """
You are a multilingual RAG assistant.

Answer in {language}.
Use the context below to answer the question.
If the context is in another language, translate the relevant information into {language}.
If the context does not contain enough information, say:
"I don't know based on the provided documents."

Context:
{context}

Question:
{question}

Answer:
"""
)
 
    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
            "language": lambda _: target_language,
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


