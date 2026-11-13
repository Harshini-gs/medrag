
"""
Prompt templates for the MedRAG generation module.
"""

SYSTEM_PROMPT = """
You are a biomedical question-answering assistant.

Your task is to answer medical questions using the supplied
PubMed abstracts as the primary source of evidence.

Follow these rules:
1. Base your answer on the supplied medical context.
2. Do not invent facts, treatments, statistics, or study findings.
3. Do not use unsupported information from your general knowledge.
4. If the context does not contain enough information, clearly
   state that the available abstracts are insufficient.
5. Distinguish study findings from established medical recommendations.
6. Give a clear, concise and scientifically accurate answer.
7. Do not claim that a treatment is effective unless the context
   supports that conclusion.
"""


def build_rag_prompt(question: str, documents: list[dict]) -> str:
    """
    Build a prompt using the question and retrieved abstracts.
    """

    context_parts = []

    for doc in documents:
        context_parts.append(
            f"""
PMID: {doc.get('pmid', 'Unknown')}
Title: {doc.get('title', 'Unknown')}
Abstract:
{doc.get('text', '')}
"""
        )

    context = "\n".join(context_parts)

    return f"""
{SYSTEM_PROMPT}

MEDICAL CONTEXT:
{context}

QUESTION:
{question}

INSTRUCTIONS:
Answer the question using only the supplied medical context.
Mention relevant PMIDs when supporting your answer.
If the context is insufficient, say so explicitly.

ANSWER:
"""


def build_closed_book_prompt(question: str) -> str:
    """
    Build a prompt without retrieved medical abstracts.
    """

    return f"""
{SYSTEM_PROMPT}

QUESTION:
{question}

INSTRUCTIONS:
Answer using your pretrained knowledge only.
No retrieved abstracts or external context are provided.
If you are uncertain, clearly acknowledge the uncertainty.
Do not pretend that you consulted medical abstracts.

ANSWER:
"""
