import os
# Core LangChain Expression Language (LCEL) utilities
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Ecosystem-specific integration packages
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma

def format_docs(docs):
    """Format retrieved documents"""
    return "\n\n".join(doc.page_content for doc in docs)

def create_rag_chain(vector_store_path="chroma_db"):
    """Create the complete RAG chain using the latest LCEL standards"""
    
    # Initialize modern embeddings
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    # Instantiate Chroma using the updated package syntax
    vector_store = Chroma(
        persist_directory=vector_store_path,
        embedding_function=embeddings
    )
    
    # Create retriever
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )
    
    # Define prompt template
    template = """You are a helpful assistant. Use the following context to answer the question.
    If you don't know the answer, say you don't know.

Context:
{context}

Question: {question}

Answer: """
    
    prompt = ChatPromptTemplate.from_template(template)
    
    # Initialize modern LLM (Upgraded to standard gpt-4o-mini for better/cheaper performance)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    # Build the LCEL chain
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}

        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain

if __name__ == "__main__":
    # Ensure your OPENAI_API_KEY environment variable is set
    chain = create_rag_chain()
    response = chain.invoke("What is the main topic?")
    print(response)
