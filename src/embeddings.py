import chromadb
from sentence_transformers import SentenceTransformer
import os
from typing import List, Dict


class EmbeddingManager:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        # Use free sentence transformer model
        self.model = SentenceTransformer(model_name)
        self.client = chromadb.PersistentClient(path="./vectorstore")

    def create_collection(self, collection_name: str = "hiv_guidelines"):
        """Create or get collection"""
        try:
            collection = self.client.get_collection(collection_name)
        except:
            collection = self.client.create_collection(collection_name)
        return collection

    def add_documents(self, chunks: List[Dict], collection_name: str = "hiv_guidelines"):
        """Add documents to vector store"""
        collection = self.create_collection(collection_name)

        # Prepare data
        documents = [chunk['content'] for chunk in chunks]
        metadatas = [
            {
                'page': chunk['page'],
                'source': chunk['source'],
                'chunk_id': chunk['chunk_id']
            }
            for chunk in chunks
        ]
        ids = [f"chunk_{chunk['chunk_id']}" for chunk in chunks]

        # Generate embeddings and add to collection
        collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )

        return f"Added {len(documents)} chunks to vector store"

    def search(self, query: str, n_results: int = 5, collection_name: str = "hiv_guidelines"):
        """Search for relevant chunks"""
        collection = self.client.get_collection(collection_name)

        results = collection.query(
            query_texts=[query],
            n_results=n_results,
            include=['documents', 'metadatas', 'distances']
        )

        return results