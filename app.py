import streamlit as st
import time
from google import genai
from google.genai import types

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="MedPharmIQ | AI Medical Intelligence",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
section[data-testid="stSidebar"] {
    display: none;
}

button[data-testid="collapsedControl"] {
    display: none;
}

.stApp {
    background: linear-gradient(135deg, #f3f8fb, #edf5f7);
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.brand {
    font-size: 38px;
    font-weight: 800;
    color: #087e8b;
    letter-spacing: -1px;
}

.tagline {
    color: #64748b;
    font-size: 16px;
}

.hero {
    background: linear-gradient(120deg, #073b50, #087e8b);
    padding: 55px 45px;
    border-radius: 22px;
    color: white;
    margin-top: 30px;
    margin-bottom: 35px;
    box-shadow: 0 12px 30px rgba(7, 59, 80, 0.12);
}

.hero h1 {
    color: white;
    font-size: 39px;
    font-weight: 750;
}

.hero p {
    color: #e2f4f5;
    font-size: 17px;
    line-height: 1.7;
}

.section-title {
    color: #123b50;
    font-size: 24px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 10px;
}

div.stButton > button {
    border-radius: 12px;
    border: 1px solid #dce8ed;
    background: white;
    color: #16475b;
    padding: 14px;
    min-height: 65px;
    font-weight: 600;
    transition: 0.2s;
}

div.stButton > button:hover {
    border-color: #087e8b;
    color: #087e8b;
    background: #f0fbfb;
}

.stChatInput textarea {
    border-radius: 15px;
}

.stChatMessage {
    background: white;
    border: 1px solid #e5edf1;
    border-radius: 15px;
    padding: 15px;
}

.footer {
    text-align: center;
    color: #82919d;
    font-size: 13px;
    padding: 35px 0 10px 0;
}
</style>
""", unsafe_allow_html=True)


# ---------------- SESSION STATE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "gemini_client" not in st.session_state:
    st.session_state.gemini_client = None


# ---------------- GEMINI CONNECTION ----------------

try:
    if st.session_state.gemini_client is None:

        api_key = st.secrets["GEMINI_API_KEY"]

        st.session_state.gemini_client = genai.Client(
            api_key=api_key
        )

    client = st.session_state.gemini_client

except Exception:
    st.error(
        "Gemini API connection failed. "
        "Please check your .streamlit/secrets.toml configuration."
    )
    st.stop()


# ---------------- HEADER ----------------

st.markdown(
    '<div class="brand">MedPharmIQ 🧬</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="tagline">Intelligent Healthcare. Powered by AI.</div>',
    unsafe_allow_html=True
)


# ---------------- HERO SECTION ----------------

st.markdown("""
<div class="hero">
    <h1>Your Medical Knowledge,<br>Powered by Intelligence.</h1>
    <p>
        <p>
    MedPharmIQ is an AI-powered medical intelligence platform
    designed to help medical students and healthcare learners
    explore diseases, understand medicines, interpret laboratory
    investigations, and learn clinical concepts.
    </p>
</div>
""", unsafe_allow_html=True)


# ---------------- SUGGESTED QUESTIONS ----------------

st.markdown(
    '<div class="section-title">What would you like to explore?</div>',
    unsafe_allow_html=True
)

st.write("Start with a question or choose a suggested topic.")

col1, col2 = st.columns(2)

suggested_question = None

with col1:

    if st.button("🧬 Explain a disease", use_container_width=True):
        suggested_question = (
            "Explain the pathophysiology of diabetes mellitus."
        )

    if st.button("💊 Understand a medicine", use_container_width=True):
        suggested_question = (
            "Explain the mechanism of action of metformin."
        )

with col2:

    if st.button("🔬 Explore laboratory tests", use_container_width=True):
        suggested_question = (
            "Explain the clinical significance of HbA1c."
        )

    if st.button("🩺 Discuss a clinical case", use_container_width=True):
        suggested_question = (
            "Explain how to approach a clinical case for educational purposes."
        )


# ---------------- CHAT HISTORY ----------------

st.markdown("---")

st.markdown(
    '<div class="section-title">🩺 Medical AI Assistant</div>',
    unsafe_allow_html=True
)

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ---------------- AI RESPONSE FUNCTION ----------------

def get_ai_response(question):

    models = [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite"
    ]

    instructions = """
You are MedPharmIQ, an educational Medical AI Assistant.

Your audience includes medical students and healthcare learners.

RESPONSE STYLE:
- Give accurate, clear and concise answers.
- Answer simple questions directly.
- Explain complex topics using headings and bullet points.
- Avoid unnecessary repetition.

MEDICAL TOPICS:
- Explain diseases and pathophysiology.
- Discuss clinical features and investigations.
- Explain pharmacology and mechanisms of action.
- Discuss clinical cases for educational purposes.
- Explain laboratory tests and their interpretation.

SAFETY:
- Never invent medication doses or references.
- Mention uncertainty when appropriate.
- Do not claim to diagnose individual patients.
- Distinguish educational information from individual medical advice.
"""

    last_error = None

    for model in models:

        for attempt in range(2):

            try:

                stream = client.models.generate_content_stream(
                    model=model,
                    contents=question,
                    config=types.GenerateContentConfig(
                        system_instruction=instructions
                    )
                )

                answer_parts = []

                for chunk in stream:

                    if chunk.text:
                        answer_parts.append(chunk.text)

                answer = "".join(answer_parts)

                if answer:
                    yield answer
                    return

                raise Exception("Gemini returned an empty response.")

            except Exception as e:

                last_error = e
                error_text = str(e).upper()

                temporary_error = any(
                    code in error_text
                    for code in [
                        "503",
                        "UNAVAILABLE",
                        "429",
                        "RESOURCE_EXHAUSTED",
                        "OVERLOADED"
                    ]
                )

                if temporary_error:
                    time.sleep(1.5 * (attempt + 1))
                else:
                    raise

    raise Exception(
        f"Both Gemini models failed. Last error: {last_error}"
    )


# ---------------- GENERATE RESPONSE ----------------

question = st.chat_input(
    "Ask anything about medicine, diseases, or clinical science..."
)

if suggested_question:
    question = suggested_question

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            answer = st.write_stream(
                get_ai_response(question)
            )

            if answer:

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            else:

                st.warning(
                    "Gemini returned an empty response. Please try again."
                )

        except Exception as e:

            error_message = str(e)

            if "503" in error_message or "UNAVAILABLE" in error_message:

                st.error(
                    "Gemini is temporarily unavailable. Please try again."
                )

            elif "429" in error_message or "RESOURCE_EXHAUSTED" in error_message:

                st.error(
                    "Gemini API usage limit reached. "
                    "Please check your Google AI Studio quota."
                )

            else:

                st.error("Unable to generate a medical AI response.")
                st.code(error_message)


# ---------------- CLEAR CONVERSATION ----------------

if st.session_state.messages:

    if st.button("🗑️ Clear conversation"):

        st.session_state.messages = []
        st.rerun()


# ---------------- DISCLAIMER ----------------

st.markdown("---")

st.info(
    "MedPharmIQ provides educational medical information. "
    "It does not replace qualified medical professionals "
    "or individual clinical care."
)


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    © 2026 MedPharmIQ | Medical AI Assistant
</div>
""", unsafe_allow_html=True)