import streamlit as st
from src.assistant import BankAssistant, INTENTS

st.set_page_config(page_title="Banking AI Assistant", page_icon="🏦", layout="wide")

@st.cache_resource
def load_assistant():
    return BankAssistant()

assistant = load_assistant()

st.title("🏦 Banking Intent Assistant")
st.caption("Демонстрационный AI-ассистент для распознавания банковских запросов")

with st.sidebar:
    st.header("Настройки")
    model = st.selectbox("Модель", ["TF-IDF + Logistic Regression", "Rule-based"])
    threshold = st.slider("Порог уверенности", 0.10, 0.95, 0.45, 0.05)
    st.divider()
    st.markdown("**Поддерживаемые категории**")
    st.caption(f"{len(INTENTS)} банковских намерений")

if "messages" not in st.session_state:
    st.session_state.messages = []

col1, col2 = st.columns([3, 1])
with col1:
    st.subheader("Чат")
with col2:
    if st.button("Очистить чат", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("details"):
            with st.expander("Детали классификации"):
                st.write(msg["details"])

prompt = st.chat_input("Например: I lost my debit card")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    result = assistant.predict(prompt, model=model, threshold=threshold)
    answer = result["response"]
    details = {
        "Распознанное намерение": result["intent"],
        "Уверенность": f'{result["confidence"]:.1%}',
        "Модель": model,
        "Статус": result["status"],
    }
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "details": details,
    })
    st.rerun()

with st.expander("Примеры запросов"):
    st.write(
        "- I lost my debit card\n"
        "- What is my account balance?\n"
        "- I want to dispute a transaction\n"
        "- How do I reset my PIN?\n"
        "- I need to transfer money\n"
        "- What are your branch opening hours?"
    )

st.divider()
st.caption(
    "Важно: это учебный прототип. Он не подключён к банковским счетам, "
    "не выполняет переводы и не должен использоваться для обработки реальных "
    "персональных или платёжных данных."
)
