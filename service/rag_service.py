from langchain_openai import ChatOpenAI
from service.retriever import get_retriever

def rag_pipeline(query: str, history):
    retriever = get_retriever()
    
    docs = retriever.invoke(query)
    
    # Build context safely
    context = "\n\n".join([
        doc.page_content[:1000] # prevent overflow
        for doc in docs
    ])
    llm = ChatOpenAI(model = 'gpt-4o', temperature = 0)
    
    prompt = f"""
    You are an helpful assistant.
    History: {history}
    Use only the context below
    {context}
    
    Question:
    {query}
    
    If answer not present as I don't know
    """
    response = llm.invoke(prompt)
    sources = [doc.metadata.get('source', 'unknown') for doc in docs]
    return response.content, sources
    