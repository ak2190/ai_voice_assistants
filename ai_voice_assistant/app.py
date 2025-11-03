import streamlit as st

# --- Page Config ---
st.set_page_config(page_title="AI Assistant Utility", layout="centered")

# --- Title and Description ---
st.title("AI Assistant Utility")
st.markdown("Ask anything and get intelligent support instantly.")

# --- Sidebar for Personality and Parameters ---
st.sidebar.header("Options")
max_tokens = st.sidebar.slider("Max Tokens", 16, 1024, 256)
temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.7)
assistant_type = st.sidebar.selectbox("Assistant Type", ["Helpful Assistant", "Sassy", "Custom"])
if assistant_type == "Custom":
    system_prompt = st.sidebar.text_area("Custom System Message", "Describe your custom assistant here.")
else:
    system_prompt = {
        "Helpful Assistant": "You are a helpful, knowledgeable assistant.",
        "Sassy": "You are a sassy assistant who answers with wit.",
    }[assistant_type]

# --- Initialize Session State for Messages ---
if "messages" not in st.session_state:
    st.session_state["messages"] = [{"role": "assistant", "content": "Hello! How can I assist you today?"}]

# --- Display Chat History ---
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- User Input ---
user_input = st.text_input("Your message", key="user_input")
if st.button("Send") and user_input:
    # Record user input in the chat history
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Here you would implement the backend call (to your AI model or API)
    # For demonstration, let's echo the user's message as the assistant's reply
    ai_response = f"{system_prompt} (Echo): {user_input}"
    st.session_state.messages.append({"role": "assistant", "content": ai_response})

    # Clear the text input after sending
    st.experimental_rerun()
