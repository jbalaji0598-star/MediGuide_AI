
import streamlit as st
from pathlib import Path
from collections import Counter
import tomllib

from qdrant_client import QdrantClient
from utils.medical_rag import get_medical_answer


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="MediGuide AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. SESSION STATE INITIALIZATION
# =====================================================

st.session_state.setdefault("messages", [])
st.session_state.setdefault("selected_page", "Home")
st.session_state.setdefault("selected_question", None)
st.session_state.setdefault("confirm_clear", False)


# =====================================================
# 3. DATABASE CONFIGURATION - QDRANT CLOUD
# =====================================================

COLLECTION_NAME = "mediguide_medical_docs"


def load_app_secrets():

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
    base_dir = Path(__file__).resolve().parent

    secrets_path = (
        base_dir
        / ".streamlit"
        / "secrets.toml"
    )

    if not secrets_path.exists():

        raise FileNotFoundError(
            "Secrets file not found. "
            "Check .streamlit/secrets.toml"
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


@st.cache_resource
def get_database_client():

    secrets = load_app_secrets()

    client = QdrantClient(
        url=secrets["QDRANT_URL"],
        api_key=secrets["QDRANT_API_KEY"]
    )

    return client


def get_database_statistics():

    try:

        client = get_database_client()

        if not client.collection_exists(COLLECTION_NAME):

            raise RuntimeError(
                "Qdrant collection does not exist."
            )

        count_result = client.count(
            collection_name=COLLECTION_NAME,
            exact=True
        )

        total_chunks = count_result.count

        documents = set()
        page_count = Counter()

        # Read document metadata from Qdrant
        offset = None

        while True:

            records, next_offset = client.scroll(
                collection_name=COLLECTION_NAME,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )

            for record in records:

                metadata = record.payload or {}

                source = metadata.get(
                    "source",
                    "Unknown document"
                )

                documents.add(str(source))
                page_count[str(source)] += 1

            if next_offset is None:
                break

            offset = next_offset

        return {
            "available": True,
            "chunks": total_chunks,
            "documents": sorted(documents),
            "page_counts": page_count
        }

    except Exception as error:

        return {
            "available": False,
            "chunks": 0,
            "documents": [],
            "page_counts": Counter(),
            "error": str(error)
        }


# =====================================================
# 4. PROFESSIONAL UI STYLING
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #F8FAFC;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: #17365D !important;
}

.stApp p {
    color: #334155;
}

section[data-testid="stSidebar"] {
    background-color: #142B4A;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label {
    color: #FFFFFF !important;
}

section[data-testid="stSidebar"] .stButton button {
    width: 100%;
    min-height: 42px;
    border-radius: 8px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px;
}

div[data-testid="stChatMessage"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 12px;
}

.footer-text {
    text-align: center;
    color: #64748B;
    font-size: 13px;
}

.stButton button {
    border-radius: 8px;
}

div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 15px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 5. HELPER FUNCTIONS
# =====================================================

def start_new_chat():

    st.session_state.messages = []

    st.session_state.selected_question = None

    st.session_state.selected_page = "Home"

    st.session_state.confirm_clear = False


def process_question(question):

    question = question.strip()

    if not question:
        return

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    try:

        with st.spinner(
            "MediGuide AI is preparing your answer..."
        ):

            answer, sources = get_medical_answer(
                question,
                st.session_state.messages
            )

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources
        })

    except Exception as error:

        st.session_state.messages.append({
            "role": "assistant",
            "content": (
                "Sorry, something went wrong while generating "
                "your answer.\n\n"
                "Please check your Gemini API and Qdrant Cloud "
                "connections.\n\n"
                f"Error: {error}"
            ),
            "sources": []
        })


def display_sources(sources):

    if not sources:
        return

    with st.expander("📚 View Sources"):

        for source in sources:

            pdf_name = source.get(
                "pdf",
                "Unknown document"
            )

            page_number = source.get(
                "page",
                "Unknown"
            )

            st.text(
                f"PDF: {pdf_name} | Page: {page_number}"
            )


# =====================================================
# 6. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown(
        "<div style='text-align:center; font-size:45px;'>🩺</div>",
        unsafe_allow_html=True
    )

    st.title("MediGuide AI")

    st.caption("Medical Document Assistant")

    st.divider()

    # New Chat

    if st.button(
        "➕  New Chat",
        use_container_width=True
    ):

        start_new_chat()
        st.rerun()

    # Clear Chat History

    if st.button(
        "🗑️  Clear Chat History",
        use_container_width=True
    ):

        st.session_state.confirm_clear = True

    if st.session_state.confirm_clear:

        st.warning("Are you sure you want to clear this chat?")

        yes_col, no_col = st.columns(2)

        with yes_col:

            if st.button("Yes", key="confirm_yes"):

                st.session_state.messages = []
                st.session_state.selected_question = None
                st.session_state.confirm_clear = False

                st.rerun()

        with no_col:

            if st.button("Cancel", key="confirm_no"):

                st.session_state.confirm_clear = False

                st.rerun()

    st.divider()

    # Navigation

    st.subheader("📌 Navigation")

    pages = [
        ("🏠", "Home"),
        ("📊", "Dashboard"),
        ("🕘", "Chat History"),
        ("📚", "Knowledge Base"),
        ("📄", "Documents"),
        ("⚙️", "Settings")
    ]

    for icon, page in pages:

        is_active = (
            st.session_state.get("selected_page", "Home") == page
        )

        if st.button(
            f"{icon}  {page}",
            key=f"navigation_{page}",
            use_container_width=True,
            type="primary" if is_active else "secondary"
        ):

            st.session_state.selected_page = page

            st.rerun()

    st.divider()

    st.subheader("🟢 System Information")

    st.caption("MediGuide AI Application")

    st.caption("Gemini + Qdrant RAG Assistant")

    st.divider()

    st.caption("MediGuide AI © 2026")


# =====================================================
# 7. MAIN HEADER
# =====================================================

header_col1, header_col2 = st.columns(
    [0.10, 0.90],
    vertical_alignment="center"
)

with header_col1:
    st.markdown("## 🩺")

with header_col2:
    st.title("MediGuide AI")

    st.caption(
        "Your AI-Powered Medical Document Assistant"
    )

st.divider()


# =====================================================
# 8. HOME PAGE
# =====================================================

if st.session_state.selected_page == "Home":

    with st.container(border=True):

        st.subheader("Welcome to MediGuide AI 👋")

        st.write(
            "Ask questions about your uploaded medical "
            "documents and get answers based on the "
            "information available in your knowledge base."
        )

    st.write("")

    # Suggested questions

    st.subheader("💡 Suggested Questions")

    suggestions = [
        "What are the common symptoms of diabetes?",
        "What are the causes of high blood pressure?",
        "How can blood sugar levels be controlled?",
        "What are the symptoms of anemia?"
    ]

    suggestion_columns = st.columns(2)

    for index, question in enumerate(suggestions):

        with suggestion_columns[index % 2]:

            if st.button(
                question,
                key=f"suggestion_{index}",
                use_container_width=True
            ):

                st.session_state.selected_question = question

                st.rerun()

    st.divider()

    # Chat section

    st.subheader("💬 Chat with MediGuide AI")

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                display_sources(
                    message.get("sources", [])
                )

    typed_question = st.chat_input(
        "Ask your medical document question here..."
    )

    question = st.session_state.selected_question

    if question:

        st.session_state.selected_question = None

    elif typed_question:

        question = typed_question

    if question:

        process_question(question)

        st.rerun()


# =====================================================
# 9. DASHBOARD PAGE
# =====================================================

elif st.session_state.selected_page == "Dashboard":

    st.title("📊 Dashboard")

    st.write(
        "Overview of your MediGuide AI knowledge base."
    )

    stats = get_database_statistics()

    if stats["available"]:

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Total Chunks",
                stats["chunks"]
            )

        with col2:

            st.metric(
                "Total Documents",
                len(stats["documents"])
            )

        with col3:

            st.metric(
                "Database Status",
                "Connected"
            )

        st.divider()

        st.subheader("📄 Document Overview")

        if stats["documents"]:

            for document in stats["documents"]:

                count = stats["page_counts"][document]

                st.write(f"📄 **{document}**")

                st.progress(
                    min(
                        count / max(stats["chunks"], 1),
                        1.0
                    )
                )

                st.caption(
                    f"{count} indexed chunks"
                )

        else:

            st.info("No documents have been indexed yet.")

    else:

        st.warning(
            "Could not connect to the Qdrant knowledge base."
        )

        st.caption(
            stats.get("error", "Unknown database error")
        )


# =====================================================
# 10. CHAT HISTORY PAGE
# =====================================================

elif st.session_state.selected_page == "Chat History":

    st.title("🕘 Chat History")

    st.write("Your current session conversation.")

    if st.session_state.messages:

        for index, message in enumerate(
            st.session_state.messages
        ):

            role = (
                "You"
                if message["role"] == "user"
                else "MediGuide AI"
            )

            with st.expander(
                f"{role} — Message {index + 1}"
            ):

                st.markdown(message["content"])

                if message["role"] == "assistant":

                    display_sources(
                        message.get("sources", [])
                    )

    else:

        st.info("No conversations available in this session.")

    st.caption(
        "Chat messages are stored in the current Streamlit session. "
        "They are not permanently saved in this version."
    )


# =====================================================
# 11. KNOWLEDGE BASE PAGE
# =====================================================

elif st.session_state.selected_page == "Knowledge Base":

    st.title("📚 Knowledge Base")

    st.write(
        "Information stored in your medical vector database."
    )

    stats = get_database_statistics()

    if stats["available"]:

        st.metric(
            "Total Indexed Chunks",
            stats["chunks"]
        )

        st.divider()

        st.subheader("Indexed Documents")

        if stats["documents"]:

            for document in stats["documents"]:

                st.write(f"📄 {document}")

        else:

            st.info("Your knowledge base is currently empty.")

    else:

        st.error("Unable to access the knowledge base.")

        st.caption(
            stats.get("error", "Unknown database error")
        )


# =====================================================
# 12. DOCUMENTS PAGE
# =====================================================

elif st.session_state.selected_page == "Documents":

    st.title("📄 Documents")

    st.write(
        "View documents currently indexed in MediGuide AI."
    )

    stats = get_database_statistics()

    if stats["available"]:

        if stats["documents"]:

            for document in stats["documents"]:

                with st.container(border=True):

                    st.markdown(f"### 📄 {document}")

                    st.write(
                        "Indexed Chunks:",
                        stats["page_counts"][document]
                    )

        else:

            st.info("No documents have been indexed.")

    else:

        st.error("Unable to retrieve document information.")

        st.caption(
            stats.get("error", "Unknown database error")
        )


# =====================================================
# 13. SETTINGS PAGE
# =====================================================

elif st.session_state.selected_page == "Settings":

    st.title("⚙️ Settings")

    st.subheader("Application Information")

    with st.container(border=True):

        st.write("**Application:** MediGuide AI")

        st.write("**Framework:** Streamlit")

        st.write("**Language Model:** gemini-3.5-flash-lite")

        st.write("**Embedding Model:** gemini-embedding-2")

        st.write("**Embedding Dimensions:** 768")

        st.write("**Vector Database:** Qdrant Cloud")

        st.write(
            "**Architecture:** Retrieval-Augmented Generation (RAG)"
        )

    st.divider()

    st.subheader("Database Information")

    stats = get_database_statistics()

    if stats["available"]:

        st.success("Qdrant Cloud connection successful.")

        st.metric(
            "Total Indexed Chunks",
            stats["chunks"]
        )

        st.metric(
            "Total Indexed Documents",
            len(stats["documents"])
        )

    else:

        st.error("Qdrant Cloud connection failed.")

        st.caption(
            stats.get("error", "Unknown database error")
        )

    st.divider()

    st.info(
        "MediGuide AI provides information based on available "
        "medical documents. It is not a substitute for professional "
        "medical advice, diagnosis, or treatment."
    )


# =====================================================
# 14. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#64748B;
        font-size:13px;
        padding:20px;
    ">
        🩺 MediGuide AI |
        Your AI-Powered Medical Document Assistant
        <br>
        For educational and informational purposes only.
        Always consult a qualified healthcare professional.
    </div>
    """,
    unsafe_allow_html=True
)
