import streamlit as st
from src.assistant import BankAssistant, INTENTS

st.set_page_config(
page_title="Banking AI Assistant",
page_icon="🏦",
)

st.title("🏦 Banking AI Assistant")
st.caption("A demo assistant for common banking questions.")

if "assistant" not in st.session_state:
st.session_state.assistant = BankAssistant()

if "messages" not in st.session_state:
st.session_state.messages = []

with st.sidebar:
st.header("About")
st.write("An educational assistant for common banking requests.")
st.write(f"Supported categories: {len(INTENTS)}")

st.warning(
    "Do not enter real account numbers, passwords, PINs, "
    "card details, or other sensitive information."
)

if st.button("Clear Chat"):
    st.session_state.messages = []
    st.rerun()
st.subheader("Chat")

for message in st.session_state.messages:
with st.chat_message(message["role"]):
st.write(message["content"])

    if message.get("details"):
        st.caption(message["details"])
prompt = st.chat_input("Type your banking question in English...")

if prompt:
st.session_state.messages.append(
{"role": "user", "content": prompt}
)

result = st.session_state.assistant.reply(prompt)

st.session_state.messages.append(
    {
        "role": "assistant",
        "content": result["response"],
        "details": (
            f"Intent: {result['intent']} | "
            f"Confidence: {result['confidence']:.0%}"
        ),
    }
)

st.rerun()
with st.expander("Example Queries"):
st.write("What is my account balance?")
st.write("I lost my debit card.")
st.write("I need to transfer money.")
st.write("I forgot my PIN.")
st.write("Where is my bank statement?")

st.info(
"This is an educational prototype. It is not connected "
"to real bank accounts and cannot perform payments or transfers."
)
