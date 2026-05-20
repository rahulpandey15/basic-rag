from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

import os


def load_documents(data_path="data/"):
    """Load documents from directory"""
    loaders = {
        ".txt": TextLoader,
        ".pdf": PyPDFLoader
    }

    documents=[]
    for ext, Loader in loaders.items():
        loader = DirectoryLoader(data_path,glob=f"**/*{ext}", loader_cls= Loader)
        documents.extend(loader.load())

    return documents

def create_vector_store(documents, persist_dir="chroma_db"):
    """Create and persist vector store"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f'The total chunks from 2 docs are : {len(chunks)}')
    print(f"Chunk size: ~{len(chunks[0].page_content)} chars") 
    embeddings = OpenAIEmbeddings()
    
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir
    )
    return vector_store

if __name__ == "__main__":
    docs = load_documents()
    vectordb = create_vector_store(docs)
    print(f"Created vector store with {vectordb._collection.count()} chunks")