
from pathlib import Path
import chromadb
import urllib.request
import json


# ==========================================
# 1. HELPER FUNCTION: COMMUNICATE WITH OLLAMA
# ==========================================

def generate_ollama_response(prompt):

    generate_url = "http://localhost:11434/api/generate"

    generate_payload = {
        "model": "llama3.2:3b",
        "prompt": prompt,
        "stream": False
    }

    generate_request = urllib.request.Request(
        generate_url,
        data=json.dumps(generate_payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urllib.request.urlopen(generate_request) as response:
        generate_result = json.loads(
            response.read().decode("utf-8")
        )

    return generate_result["response"]


# ==========================================
# 2. VALIDATE MEDICAL QUESTIONS
# ==========================================

def is_medical_question(question, chat_history=None):

    if chat_history is None:
        chat_history = []

    conversation = ""

    for message in chat_history[-6:]:

        conversation += (
            f"{message['role']}: {message['content']}\n"
        )

    validation_prompt = f"""
You are a medical question classification assistant.

Classify the LATEST USER QUESTION.

MEDICAL:
- Diseases and health conditions.
- Symptoms and causes of diseases.
- Treatments and prevention.
- Medicines and medical procedures.
- Human anatomy and physiology.
- Healthcare and medical education.
- Medical reports and medical documents.
- Medical follow-up questions.

UNRELATED:
- Python programming and coding.
- Mathematics.
- Geography.
- Entertainment.
- Sports.
- General knowledge unrelated to healthcare.
- Other non-medical topics.

IMPORTANT RULES:

1. Classify the latest question, not the entire conversation.
2. Use conversation history only to understand medical follow-up questions.
3. Do not classify unrelated standalone questions as medical.
4. If uncertain whether a question is medical-related, classify it as MEDICAL.
5. Return exactly one word: MEDICAL or UNRELATED.
6. Do not provide explanations.

Conversation History:
{conversation}

Latest User Question:
{question}

Classification:
"""

    result = generate_ollama_response(
        validation_prompt
    ).strip().upper()

    if result.startswith("UNRELATED"):
        return False

    return True


# ==========================================
# 3. MAIN MEDICAL RAG FUNCTION
# ==========================================

def get_medical_answer(question, chat_history=None):

    if chat_history is None:
        chat_history = []

    # STEP 1: VALIDATE USER QUESTION

    if not is_medical_question(question, chat_history):

        polite_reply = (
            "Thank you for your question! I'm MediGuide AI, "
            "your medical document assistant. I can help you "
            "understand medical documents and provide general "
            "healthcare information. Please ask me a question "
            "related to medicine or healthcare."
        )

        return polite_reply, []

    # STEP 2: UNDERSTAND CONVERSATION HISTORY

    conversation = ""

    for message in chat_history[-6:]:

        role = message["role"]
        content = message["content"]

        conversation += f"{role}: {content}\n"

    # STEP 3: REWRITE FOLLOW-UP QUESTION

    if conversation.strip():

        rewrite_prompt = f"""
You are a question rewriting assistant.

Use the conversation history to understand the
latest user question.

Rewrite the latest question as a standalone
medical search question.

Do not answer the question.
Do not add new medical information.
Return only the rewritten question.

Conversation History:
{conversation}

Latest User Question:
{question}

Standalone Search Question:
"""

        search_question = generate_ollama_response(
            rewrite_prompt
        ).strip()

        if not search_question:
            search_question = question

    else:
        search_question = question

    # STEP 4: CONNECT TO CHROMADB

    project_folder = Path(__file__).resolve().parent.parent

    database_folder = project_folder / "database" / "chroma_db"

    client = chromadb.PersistentClient(
        path=str(database_folder)
    )

    collection = client.get_collection(
        name="mediguide_medical_docs"
    )

    # STEP 5: GENERATE QUESTION EMBEDDING

    embedding_url = "http://localhost:11434/api/embed"

    embedding_payload = {
        "model": "nomic-embed-text:latest",
        "input": search_question
    }

    embedding_request = urllib.request.Request(
        embedding_url,
        data=json.dumps(embedding_payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urllib.request.urlopen(embedding_request) as response:
        embedding_result = json.loads(
            response.read().decode("utf-8")
        )

    question_embedding = embedding_result["embeddings"][0]

    # STEP 6: RETRIEVE RELEVANT MEDICAL DOCUMENTS

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=3
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    context = ""

    for i, document in enumerate(documents):

        metadata = metadatas[i]

        context += f"""
Source: {metadata['source']}
Page: {metadata['page']}
Content:
{document}
"""

    # STEP 7: GENERATE MEDICAL ANSWER

    generate_prompt = f"""
You are MediGuide AI, an educational medical
information assistant.

Answer using only the medical context provided.

Use conversation history only to understand
the user's follow-up question.

Do not use previous AI answers as medical evidence.

If the answer is not available in the medical
context, say:
"The provided medical document does not contain enough information."

Do not diagnose diseases or prescribe medicines.

Conversation History:
{conversation}

Medical Context:
{context}

User Question:
{question}

Answer:
"""

    answer = generate_ollama_response(
        generate_prompt
    )

    # STEP 8: COLLECT SOURCE REFERENCES

    sources = []

    for metadata in metadatas:

        source = {
            "pdf": metadata["source"],
            "page": metadata["page"]
        }

        if source not in sources:
            sources.append(source)

    # STEP 9: RETURN ANSWER AND SOURCES

    return answer, sources
