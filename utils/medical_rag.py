
from pathlib import Path
import tomllib
import time

import streamlit as st
from google import genai
from qdrant_client import QdrantClient


# ==========================================
# 1. CONFIGURATION
# ==========================================

GENERATION_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-2"

COLLECTION_NAME = "mediguide_medical_docs"
VECTOR_DIMENSIONS = 768

TOP_K = 3

MAX_RETRIES = 4


# ==========================================
# 2. LOAD API SECRETS
# ==========================================

def load_medical_secrets():

    required_keys = [
        "GEMINI_API_KEY",
        "QDRANT_URL",
        "QDRANT_API_KEY"
    ]

    # Streamlit Cloud secrets
    try:
        secrets = st.secrets

        if all(key in secrets for key in required_keys):
            return {
                key: str(secrets[key]).strip()
                for key in required_keys
            }

    except Exception:
        pass

    # Local development secrets
    project_folder = Path(__file__).resolve().parent.parent

    secrets_path = (
        project_folder
        / ".streamlit"
        / "secrets.toml"
    )

    if not secrets_path.exists():
        raise FileNotFoundError(
            "Secrets file not found. "
            "Check your .streamlit/secrets.toml file."
        )

    with secrets_path.open("rb") as file:
        secrets = tomllib.load(file)

    missing_keys = [
        key for key in required_keys
        if key not in secrets
    ]

    if missing_keys:
        raise ValueError(
            f"Missing configuration keys: {missing_keys}"
        )

    return {
        key: str(secrets[key]).strip()
        for key in required_keys
    }


# ==========================================
# 3. CONNECT TO GEMINI
# ==========================================

def get_gemini_client():

    secrets = load_medical_secrets()

    return genai.Client(
        api_key=secrets["GEMINI_API_KEY"]
    )


# ==========================================
# 4. CHECK RETRYABLE ERRORS
# ==========================================

def is_retryable_error(error):

    error_message = str(error).upper()

    retryable_errors = [
        "429",
        "500",
        "502",
        "503",
        "504",
        "RESOURCE_EXHAUSTED",
        "UNAVAILABLE",
        "INTERNAL",
        "DEADLINE_EXCEEDED",
        "TOO MANY REQUESTS",
        "SERVICE UNAVAILABLE",
        "INTERNAL SERVER ERROR"
    ]

    return any(
        error_code in error_message
        for error_code in retryable_errors
    )


# ==========================================
# 5. GENERATE GEMINI RESPONSE WITH RETRIES
# ==========================================

def generate_gemini_response(prompt):

    client = get_gemini_client()

    for attempt in range(MAX_RETRIES):

        try:

            response = client.models.generate_content(
                model=GENERATION_MODEL,
                contents=prompt
            )

            answer = response.text

            if not answer:
                raise RuntimeError(
                    "Gemini returned an empty response."
                )

            return answer.strip()

        except Exception as error:

            if (
                not is_retryable_error(error)
                or attempt == MAX_RETRIES - 1
            ):
                raise

            wait_time = 2 ** (attempt + 1)

            print(
                f"Gemini temporary error: {error}"
            )

            print(
                f"Retry attempt {attempt + 1} "
                f"of {MAX_RETRIES - 1}"
            )

            time.sleep(wait_time)

    raise RuntimeError(
        "Gemini failed after multiple retry attempts."
    )


# ==========================================
# 6. CONNECT TO QDRANT
# ==========================================

def get_qdrant_client():

    secrets = load_medical_secrets()

    client = QdrantClient(
        url=secrets["QDRANT_URL"],
        api_key=secrets["QDRANT_API_KEY"]
    )

    if not client.collection_exists(COLLECTION_NAME):
        raise RuntimeError(
            f"Qdrant collection '{COLLECTION_NAME}' "
            "does not exist."
        )

    return client


# ==========================================
# 7. GENERATE QUESTION EMBEDDING WITH RETRIES
# ==========================================

def generate_question_embedding(question):

    client = get_gemini_client()

    for attempt in range(MAX_RETRIES):

        try:

            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=question,
                config={
                    "output_dimensionality": VECTOR_DIMENSIONS
                }
            )

            if not response.embeddings:
                raise RuntimeError(
                    "Gemini did not return an embedding."
                )

            embedding = response.embeddings[0].values

            if (
                not embedding
                or len(embedding) != VECTOR_DIMENSIONS
            ):
                raise RuntimeError(
                    "Question embedding dimensions "
                    "do not match Qdrant."
                )

            return embedding

        except Exception as error:

            if (
                not is_retryable_error(error)
                or attempt == MAX_RETRIES - 1
            ):
                raise

            wait_time = 2 ** (attempt + 1)

            print(
                f"Gemini embedding temporary error: {error}"
            )

            print(
                f"Embedding retry attempt "
                f"{attempt + 1} of {MAX_RETRIES - 1}"
            )

            time.sleep(wait_time)

    raise RuntimeError(
        "Gemini embedding failed after multiple retries."
    )


# ==========================================
# 8. VALIDATE MEDICAL QUESTIONS
# ==========================================

def is_medical_question(question, chat_history=None):

    if chat_history is None:
        chat_history = []

    conversation = ""

    for message in chat_history[-6:]:

        role = message.get("role", "unknown")
        content = message.get("content", "")

        conversation += (
            f"{role}: {content}\n"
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

    result = generate_gemini_response(
        validation_prompt
    ).strip().upper()

    if result.startswith("UNRELATED"):
        return False

    return True


# ==========================================
# 9. MAIN MEDICAL RAG FUNCTION
# ==========================================

def get_medical_answer(question, chat_history=None):

    if chat_history is None:
        chat_history = []

    # --------------------------------------
    # STEP 1: VALIDATE USER QUESTION
    # --------------------------------------

    if not is_medical_question(question, chat_history):

        polite_reply = (
            "Thank you for your question! I'm MediGuide AI, "
            "your medical document assistant. I can help you "
            "understand medical documents and provide general "
            "healthcare information. Please ask me a question "
            "related to medicine or healthcare."
        )

        return polite_reply, []

    # --------------------------------------
    # STEP 2: PREPARE CONVERSATION HISTORY
    # --------------------------------------

    conversation = ""

    for message in chat_history[-6:]:

        role = message.get("role", "unknown")
        content = message.get("content", "")

        conversation += (
            f"{role}: {content}\n"
        )

    # --------------------------------------
    # STEP 3: REWRITE FOLLOW-UP QUESTION
    # --------------------------------------

    if conversation.strip():

        rewrite_prompt = f"""
You are a medical search question rewriting assistant.

Use conversation history to understand the latest
user question.

Rewrite the latest question as a standalone
medical search question.

Rules:
- Do not answer the question.
- Do not add new medical information.
- Preserve the original meaning.
- Return only the rewritten question.

Conversation History:
{conversation}

Latest User Question:
{question}

Standalone Search Question:
"""

        search_question = generate_gemini_response(
            rewrite_prompt
        ).strip()

        if not search_question:
            search_question = question

    else:
        search_question = question

    # --------------------------------------
    # STEP 4: GENERATE QUESTION EMBEDDING
    # --------------------------------------

    question_embedding = generate_question_embedding(
        search_question
    )

    # --------------------------------------
    # STEP 5: RETRIEVE DOCUMENTS FROM QDRANT
    # --------------------------------------

    qdrant_client = get_qdrant_client()

    search_result = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=question_embedding,
        limit=TOP_K,
        with_payload=True
    )

    retrieved_points = search_result.points

    if not retrieved_points:

        return (
            "The provided medical document does not contain "
            "enough information to answer this question. "
            "Please consult a qualified healthcare professional "
            "for further guidance.",
            []
        )

    # --------------------------------------
    # STEP 6: BUILD MEDICAL CONTEXT
    # --------------------------------------

    context = ""

    sources = []

    for index, point in enumerate(retrieved_points, start=1):

        metadata = point.payload or {}

        document_text = metadata.get("text", "")

        if not document_text:
            continue

        source_name = metadata.get(
            "source",
            "Unknown source"
        )

        page_number = metadata.get(
            "page",
            "Unknown"
        )

        context += f"""
Document {index}

Source: {source_name}
Page: {page_number}

Content:
{document_text}

"""

        source = {
            "pdf": source_name,
            "page": page_number
        }

        if source not in sources:
            sources.append(source)

    if not context.strip():

        return (
            "The provided medical document does not contain "
            "enough information to answer this question.",
            []
        )

    # --------------------------------------
    # STEP 7: GENERATE MEDICAL ANSWER
    # --------------------------------------

    generate_prompt = f"""
You are MediGuide AI, an educational medical
document assistant.

Your task is to answer the user's medical question
using the retrieved medical document context.

STRICT RULES:

1. Use only the information available in the medical context.
2. Do not invent medical facts or unsupported information.
3. If the answer is not available in the context, clearly say:
   "The provided medical document does not contain enough information."
4. Do not diagnose diseases.
5. Do not prescribe medicines or recommend individual dosages.
6. Explain medical concepts in simple, understandable language.
7. If appropriate, organize the answer using short headings
   and bullet points.
8. Never treat previous AI responses as medical evidence.
9. If the retrieved context contains conflicting information,
   mention that the document contains conflicting information.
10. The document is for educational reference and is not
    a substitute for professional medical advice.

Conversation History:
{conversation}

Retrieved Medical Document Context:
{context}

Latest User Question:
{question}

Medical Answer:
"""

    answer = generate_gemini_response(
        generate_prompt
    )

    # --------------------------------------
    # STEP 8: RETURN ANSWER AND SOURCES
    # --------------------------------------

    return answer, sources
