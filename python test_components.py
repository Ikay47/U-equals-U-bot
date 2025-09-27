#!/usr/bin/env python3
"""
Test individual components to identify the issue
Run this script: python test_components.py
"""

import os
from dotenv import load_dotenv
import json

# Load environment variables
load_dotenv()


def test_environment():
    """Test basic environment setup"""
    print("=" * 50)
    print("ENVIRONMENT TEST")
    print("=" * 50)

    # Check API key
    api_key = os.getenv('OPENAI_API_KEY')
    if api_key:
        print(f"✅ OpenAI API Key: {api_key[:10]}...")
    else:
        print("❌ OpenAI API Key: NOT FOUND")
        print("   Add OPENAI_API_KEY=your_key_here to .env file")

    # Check files
    files_to_check = [
        "data/processed_chunks.json",
        "src/embeddings.py",
        "src/retrieval.py",
        "src/llm_handler.py"
    ]

    for file_path in files_to_check:
        if os.path.exists(file_path):
            print(f"✅ File exists: {file_path}")
        else:
            print(f"❌ File missing: {file_path}")

    print()


def test_json_data():
    """Test JSON data loading"""
    print("=" * 50)
    print("JSON DATA TEST")
    print("=" * 50)

    chunks_path = "data/processed_chunks.json"

    if not os.path.exists(chunks_path):
        print("❌ No processed_chunks.json found")
        print("   Please upload or create this file first")
        return None

    try:
        with open(chunks_path, "r", encoding='utf-8') as f:
            chunks = json.load(f)

        print(f"✅ Loaded {len(chunks)} chunks")

        # Check chunk structure
        if chunks and len(chunks) > 0:
            sample_chunk = chunks[0]
            required_keys = ['content', 'page', 'source', 'chunk_id']

            print("Sample chunk structure:")
            for key in required_keys:
                if key in sample_chunk:
                    print(f"  ✅ {key}: {type(sample_chunk[key])}")
                else:
                    print(f"  ❌ {key}: MISSING")

            print(f"Sample content preview: {sample_chunk.get('content', '')[:100]}...")

        print()
        return chunks

    except Exception as e:
        print(f"❌ Error loading JSON: {e}")
        return None


def test_embeddings():
    """Test embedding manager"""
    print("=" * 50)
    print("EMBEDDINGS TEST")
    print("=" * 50)

    try:
        from src.embeddings import EmbeddingManager

        print("✅ Successfully imported EmbeddingManager")

        # Initialize
        embedding_manager = EmbeddingManager()
        print("✅ EmbeddingManager initialized")

        # Test embedding generation
        test_text = "HIV treatment guidelines"
        try:
            if hasattr(embedding_manager, 'get_embedding'):
                embedding = embedding_manager.get_embedding(test_text)
                print(f"✅ Generated embedding: {len(embedding)} dimensions")
            else:
                print("⚠️ get_embedding method not found, trying search...")
        except Exception as e:
            print(f"❌ Embedding generation failed: {e}")

        print()
        return embedding_manager

    except Exception as e:
        print(f"❌ EmbeddingManager error: {e}")
        print("   Check your embeddings.py file")
        return None


def test_llm_handler():
    """Test LLM handler"""
    print("=" * 50)
    print("LLM HANDLER TEST")
    print("=" * 50)

    try:
        from src.llm_handler import LLMHandler

        print("✅ Successfully imported LLMHandler")

        # Check API key again
        if not os.getenv('OPENAI_API_KEY'):
            print("❌ Cannot test LLM without API key")
            return None

        # Initialize
        llm_handler = LLMHandler()
        print("✅ LLMHandler initialized")

        # Test simple generation
        test_query = "What is HIV?"
        test_context = "HIV (Human Immunodeficiency Virus) is a virus that attacks the immune system."
        test_sources = ["Test Source"]

        try:
            response = llm_handler.generate_response(test_query, test_context, test_sources)
            print(f"✅ LLM response generated: {response.get('success', False)}")

            if response.get('success'):
                print(f"Response preview: {response['response'][:100]}...")
            else:
                print(f"❌ LLM error: {response.get('response', 'Unknown error')}")

        except Exception as e:
            print(f"❌ LLM generation failed: {e}")

        print()
        return llm_handler

    except Exception as e:
        print(f"❌ LLMHandler error: {e}")
        print("   Check your llm_handler.py file and API key")
        return None


def test_retrieval(embedding_manager, chunks):
    """Test retrieval system"""
    print("=" * 50)
    print("RETRIEVAL TEST")
    print("=" * 50)

    if not embedding_manager:
        print("❌ Cannot test retrieval without embedding manager")
        return None

    if not chunks:
        print("❌ Cannot test retrieval without chunks data")
        return None

    try:
        from src.retrieval import RAGRetriever

        print("✅ Successfully imported RAGRetriever")

        # Initialize
        retriever = RAGRetriever(embedding_manager)
        print("✅ RAGRetriever initialized")

        # Check if vectorstore exists
        if os.path.exists("vectorstore") and len(os.listdir("vectorstore")) > 0:
            print("✅ Vectorstore exists")
        else:
            print("⚠️ Vectorstore not found, creating...")
            try:
                result = embedding_manager.add_documents(chunks)
                print(f"✅ Created vectorstore: {result}")
            except Exception as e:
                print(f"❌ Failed to create vectorstore: {e}")
                return None

        # Test retrieval
        test_query = "HIV treatment"
        try:
            context_data = retriever.retrieve_context(test_query)
            print(f"✅ Retrieved context: {len(context_data.get('context', ''))} chars")
            print(f"   Sources found: {len(context_data.get('sources', []))}")

            if context_data.get('sources'):
                print(f"   Sample source: {context_data['sources'][0]}")

        except Exception as e:
            print(f"❌ Retrieval failed: {e}")

        print()
        return retriever

    except Exception as e:
        print(f"❌ RAGRetriever error: {e}")
        print("   Check your retrieval.py file")
        return None


def test_full_pipeline():
    """Test the complete pipeline"""
    print("=" * 50)
    print("FULL PIPELINE TEST")
    print("=" * 50)

    # Load components
    chunks = test_json_data()
    embedding_manager = test_embeddings()
    llm_handler = test_llm_handler()
    retriever = test_retrieval(embedding_manager, chunks)

    if not all([chunks, embedding_manager, llm_handler, retriever]):
        print("❌ Cannot test full pipeline - some components failed")
        return

    # Test complete flow
    test_query = "What are the HIV treatment guidelines?"

    try:
        print(f"Testing query: '{test_query}'")

        # Step 1: Retrieve context
        context_data = retriever.retrieve_context(test_query)
        print(f"✅ Context retrieved: {len(context_data.get('context', ''))} chars")

        # Step 2: Generate response
        response_data = llm_handler.generate_response(
            test_query,
            context_data["context"],
            context_data["sources"]
        )

        print(f"✅ Response generated: {response_data.get('success', False)}")

        if response_data.get('success'):
            print("🎉 FULL PIPELINE TEST PASSED!")
            print(f"Response preview: {response_data['response'][:200]}...")
        else:
            print(f"❌ Pipeline failed: {response_data.get('response', 'Unknown error')}")

    except Exception as e:
        print(f"❌ Full pipeline failed: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Run all tests"""
    print("HIV/AIDS RAG Chatbot - Component Testing")
    print("=" * 80)

    test_environment()
    chunks = test_json_data()
    embedding_manager = test_embeddings()
    llm_handler = test_llm_handler()
    retriever = test_retrieval(embedding_manager, chunks)
    test_full_pipeline()

    print("=" * 80)
    print("TESTING COMPLETE")
    print("If all tests passed, your chatbot should work!")
    print("If any tests failed, fix those issues first.")


if __name__ == "__main__":
    main()