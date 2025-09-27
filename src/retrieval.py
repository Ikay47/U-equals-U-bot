from typing import List, Dict
import re


class RAGRetriever:
    def __init__(self, embedding_manager):
        self.embedding_manager = embedding_manager

    def preprocess_query(self, query: str, conversation_history: str = "") -> str:
        """Enhance query for medical context and conversation continuity"""

        # Add HIV/AIDS context if not present
        hiv_keywords = ['hiv', 'aids', 'antiretroviral', 'art', 'cd4', 'viral load',
                        'prep', 'pep', 'treatment', 'prevention', 'transmission',
                        'opportunistic', 'infection', 'medication', 'monitoring',
                        'adherence', 'resistance', 'side effects']

        query_lower = query.lower()
        enhanced_query = query

        # If there's conversation history, extract context for better search
        if conversation_history:
            # Look for medical terms and topics in conversation history
            medical_terms = []
            topics = []

            # Extract key medical terms from conversation
            for keyword in hiv_keywords:
                if keyword in conversation_history.lower():
                    medical_terms.append(keyword)

            # Look for specific topics or questions being referenced
            if "question" in query_lower and conversation_history:
                # Extract topics from previous assistant responses for context
                lines = conversation_history.split('\n')
                for line in lines:
                    if 'Assistant:' in line:
                        # Look for numbered points or questions
                        if any(num in line for num in ['1.', '2.', '3.', '4.', '5.', '6.', '7.', '8.', '9.', '10.']):
                            topics.append(line.strip())

            # Enhance query with relevant context
            if medical_terms:
                enhanced_query = f"{' '.join(set(medical_terms))} {query}"

            if topics:
                # Add topic context for better retrieval
                enhanced_query = f"{enhanced_query} {' '.join(topics[:2])}"

        # Add HIV/AIDS context if no medical keywords found
        if not any(keyword in query_lower for keyword in hiv_keywords):
            enhanced_query = f"HIV AIDS {enhanced_query}"

        return enhanced_query

    def retrieve_context(self, query: str, conversation_history: str = "", n_results: int = 6) -> Dict:
        """Retrieve relevant context for query with conversation awareness"""

        enhanced_query = self.preprocess_query(query, conversation_history)

        try:
            results = self.embedding_manager.search(
                enhanced_query,
                n_results=n_results
            )

            if not results['documents'] or not results['documents'][0]:
                return {"context": "", "sources": [], "distances": []}

            # Format context with more detail
            context_parts = []
            sources = []

            for i, (doc, metadata) in enumerate(zip(results['documents'][0], results['metadatas'][0])):
                # Add more context around each retrieved chunk
                context_parts.append(f"[Guideline Reference {i + 1}]\n{doc}\n")
                sources.append(f"Page {metadata['page']} - {metadata['source']}")

            # Create a more comprehensive context
            full_context = "\n".join(context_parts)

            return {
                "context": full_context,
                "sources": sources,
                "distances": results.get('distances', [[]])[0]
            }

        except Exception as e:
            print(f"Error in retrieve_context: {e}")
            return {"context": "", "sources": [], "distances": []}