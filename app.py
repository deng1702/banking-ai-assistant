import streamlit as st
from src.assistant import BankAssistant, INTENTS

st.set_page_config(page_title="Banking AI Assistant", page_icon="🏦", layout="wide")

@st.cache_resource
def load_assistant():
    return BankAssistant()

assistant = load_assistant()

st.title("🏦 Banking Intent Assistant")
st.caption("A demo AI assistant for recognizing banking requests.")

with st.sidebar:
    st.header("Settings")
    model = st.selectbox("Model", ["TF-IDF + Logistic Regression", "Rule-based"])
    threshold = st.slider("Confidence threshold", 0.10, 0.95, 0.45, 0.05)
    st.divider()
    st.markdown("**Supported categories**")
    st.caption(f"{len(INTENTS)} banking intents")

if "messages" not in st.session_state:
    st.session_state.messages = []

col1, col2 = st.columns([3, 1])
with col1:
    st.subheader("Chat")
with col2:
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("details"):
            with st.expander("Classification details"):
                st.write(msg["details"])

prompt = st.chat_input("For example: What is my account balance")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    result = assistant.predict(prompt, model=model, threshold=threshold)
    answer = result["response"]
    details = {
        "Detected intent": result["intent"],
        "Confidence": f'{result["confidence"]:.1%}',
        "Model": model,
        "Status": result["status"],
    }
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "details": details,
    })
    st.rerun()

with st.expander("Example queries"):
    st.write(
        "- I lost my debit card\n"
        "- What is my account balance?\n"
        "- I want to dispute a transaction\n"
        "- How do I reset my PIN?\n"
        "- I need to transfer money\n"
        "- What are your branch opening hours?"
        "- Money withdrawal\n"
    )

st.divider()
st.caption(
    "Important: This is an educational prototype. It is not connected to bank accounts, "
    "cannot make transfers, and must not be used to process real personal or payment data."
)
