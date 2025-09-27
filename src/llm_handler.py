import openai
import os
from typing import Dict, List


class LLMHandler:
    def __init__(self):
        self.client = openai.OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

    def generate_response(self, query: str, context: str, sources: List[str], conversation_history: str = "") -> Dict:
        """Generate detailed, conversational response using RAG context and full conversation history"""

        # Create a more conversational and detailed prompt with better conversation awareness
        prompt = f"""You are a specialized HIV/AIDS medical assistant based on the National Guidelines For HIV Prevention Treatment and Care-2024. 

Your role is to provide detailed, comprehensive, and conversational responses about HIV/AIDS management. You maintain conversation continuity and can reference previous parts of our discussion.

CRITICAL INSTRUCTIONS FOR CONVERSATION CONTINUITY:
- ALWAYS read the conversation history carefully to understand the full context
- When users refer to "question 3", "the previous point", "that medication", "explain more about X" - look at the conversation history to understand what they're referencing
- Build upon previous responses naturally and reference specific details from earlier parts of our conversation
- If a user asks for clarification or expansion on something mentioned previously, provide detailed explanations while acknowledging the previous context

GUIDELINES FOR YOUR RESPONSES:
- Provide detailed, comprehensive answers with specific information
- Be conversational and engaging, like speaking with a knowledgeable colleague
- Include relevant medical details, dosages, procedures, and protocols when appropriate
- Reference specific guideline sections naturally within your response
- Build upon previous conversation context when available
- Explain medical concepts clearly but thoroughly
- Include practical implementation advice
- Avoid repetitive disclaimers about consulting healthcare professionals
- Be confident in presenting guideline-based information
- Use a warm, professional tone
- Remember and reference previous parts of our conversation

CONTEXT FROM HIV GUIDELINES:
{context}

{conversation_history}

CURRENT QUESTION: {query}

Please provide a detailed, conversational response that thoroughly addresses the current question while taking into account our previous conversation. If the user is referencing something from our previous discussion, make sure to connect it clearly:"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4",
                messages=[
                    {
                        "role": "system",
                        "content": """You are an expert HIV/AIDS medical assistant with deep knowledge of the National Guidelines For HIV Prevention Treatment and Care-2024. 

You excel at maintaining conversational continuity and understanding references to previous parts of the discussion. When users mention "question 3", "that point", "the medication we discussed", or ask to "explain more", you always refer back to the conversation history to provide context-appropriate responses.

You provide detailed, comprehensive, and conversational responses. Your tone is professional yet approachable. You explain concepts thoroughly, include specific details when relevant, and build seamlessly upon previous conversation context.

You are confident in presenting evidence-based information from the guidelines. Your responses are substantive, informative, and conversationally aware."""
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                max_tokens=3000,  # Increased for more detailed responses
                temperature=0.3,
                top_p=0.9
            )

            return {
                "response": response.choices[0].message.content,
                "sources": sources,
                "success": True
            }

        except openai.APIError as e:
            return {
                "response": f"I'm experiencing an API issue right now: {str(e)}. Please try your question again in a moment.",
                "sources": [],
                "success": False
            }
        except openai.RateLimitError as e:
            return {
                "response": "I'm currently experiencing high demand. Please wait a moment and try again.",
                "sources": [],
                "success": False
            }
        except Exception as e:
            return {
                "response": f"I encountered an unexpected error: {str(e)}. Please try rephrasing your question.",
                "sources": [],
                "success": False
            }