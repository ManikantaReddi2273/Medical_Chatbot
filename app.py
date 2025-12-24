import streamlit as st
from chains import build_rag_chain

st.set_page_config(
    page_title="Medical Chatbot",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Medical Chatbot")
st.caption("Answers are generated strictly from the uploaded medical book.")

st.warning(
    "⚠️ This chatbot provides medical information only. "
    "It does NOT provide diagnosis, treatment, or medical advice."
)

# ---------------- SESSION STATE ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = build_rag_chain()

# ---------------- DISPLAY CHAT ----------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------- INPUT ----------------
user_input = st.chat_input("Ask a medical question...")

if user_input:
    # store user message
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing medical text..."):
            response = st.session_state.rag_chain.invoke({
                "question": user_input,
                "chat_history": st.session_state.messages
            })
            st.markdown(response)

    # store assistant message
    st.session_state.messages.append(
        {"role": "assistant", "content": response}
    )
