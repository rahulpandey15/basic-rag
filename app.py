from src.ingestion import load_documents, create_vector_store
from src.rag_chain import create_rag_chain
import os
from dotenv import load_dotenv

load_dotenv()

def main():
    # Step 1: Ingest documents (run once)
    if not os.path.exists("chroma_db"):
        print("Loading documents...")
        documents = load_documents("data/")
        print(f"Loaded {len(documents)} documents")
        
        print("Creating vector store...")
        vector_store = create_vector_store(documents)
        print("Vector store created!")
    
    # Step 2: Create RAG chain
    print("Initializing RAG system...")
    rag_chain = create_rag_chain()
    
    # Step 3: Interactive query loop
    print("\nRAG System Ready! Ask questions (type 'quit' to exit)\n")
    
    while True:
        query = input("Question: ")
        if query.lower() in ['quit', 'exit', 'q']:
            break
        
        response = rag_chain.invoke(query)
        print(f"\nAnswer: {response}\n")

if __name__ == "__main__":
    main()