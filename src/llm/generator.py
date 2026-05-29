import os
from typing import Any, Dict, List

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq


class AnswerGenerator:
    """Generates answers from retrieved Ayurveda PDF content using Groq LLM."""

    def __init__(self, model_name: str = "llama-3.1-8b-instant"):
        load_dotenv()

        if not os.getenv("GROQ_API_KEY"):
            raise ValueError(
                "GROQ_API_KEY not found. Create a .env file and add your Groq API key."
            )

        self.llm = ChatGroq(
            model=model_name,
            temperature=0
        )

        self.prompt = ChatPromptTemplate.from_template(
            """
You are an Ayurveda document assistant.

Answer the user's question only using the context retrieved from the uploaded PDF documents.

Rules:
1. Do not invent information that is not present in the context.
2. If the answer is not available in the context, say:
   "The provided documents do not contain enough information to answer this question."
3. Keep the answer clear and easy to understand.
4. For treatment, diagnosis, dosage, or medical decisions, remind the user to consult a qualified healthcare professional.

Context:
{context}

Question:
{question}

Answer:
"""
        )

        self.chain = self.prompt | self.llm

    def generate_answer(
        self,
        question: str,
        retrieved_results: List[Dict[str, Any]]
    ) -> str:
        """Send retrieved document chunks and the question to the LLM."""

        context_parts = []

        for result in retrieved_results:
            metadata = result["metadata"]
            source_file = metadata.get("source_file", "Unknown file")
            page_number = metadata.get("page", 0) + 1

            context_parts.append(
                f"Source: {source_file}, Page: {page_number}\n"
                f"{result['content']}"
            )

        context = "\n\n".join(context_parts)

        response = self.chain.invoke({
            "context": context,
            "question": question
        })

        return response.content