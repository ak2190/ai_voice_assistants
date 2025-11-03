import os
import subprocess
import signal
import time
import threading
import streamlit as st

# Streamlit UI to control the offline assistant
st.set_page_config(page_title="Assistant Desktop UI", layout="wide")

st.title("Desktop AI Assistant — Local (pyttsx3) UI")

col1, col2 = st.columns([2,1])

with col1:
    st.header("Assistant Role / System Prompt")
    role_text = st.text_area("Define the AI assistant role (system prompt)", height=300, value=os.getenv('ASSISTANT_SYSTEM_PROMPT',''))
    if st.checkbox("Show example role prompt"):
        st.info("Example: Be a calm, professional trading co-pilot. Suggest high-confidence intraday setups, explain reasoning, and provide stop-loss and targets.")

    st.markdown("---")
    st.header("Control")
    start_button = st.button("Start Assistant")
    stop_button = st.button("Stop Assistant")
    restart_button = st.button("Restart Assistant")

with col2:
    st.header("Status")
    status = st.empty()
    logs = st.empty()
    st.markdown("---")
    st.header("Options")
    use_openai = st.checkbox("Enable OpenAI Chat (requires OPENAI_API_KEY)", value=True)
    show_screenshots = st.checkbox("Show desktop screenshots in UI (preview)", value=True)
    tts_choice = st.selectbox("TTS engine", ["pyttsx3 (fallback, lightweight)", "Coqui TTS (optional, heavy)"])

# Where the assistant script lives
ASSISTANT_SCRIPT = os.getenv('ASSISTANT_SCRIPT_PATH', 'assistant_desktop_offline.py')
process = None
proc_lock = threading.Lock()

# helper functions

def start_assistant(role_prompt, use_openai_flag=True):
    """Start the assistant script as a subprocess with environment overrides."""
    global process
    with proc_lock:
        if process is not None and process.poll() is None:
            return False, 'Already running'

        env = os.environ.copy()
        env['ASSISTANT_SYSTEM_PROMPT'] = role_prompt
        if not use_openai_flag:
            env['DISABLE_OPENAI_CHAT'] = '1'

        # start the script
        try:
            process = subprocess.Popen(["python", ASSISTANT_SCRIPT], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            threading.Thread(target=_stream_logs, args=(process,)).start()
            return True, 'Started'
        except Exception as e:
            return False, str(e)


def stop_assistant():
    global process
    with proc_lock:
        if process is None:
            return False, 'Not running'
        try:
            process.terminate()
            # give it a second to stop
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
            process = None
            return True, 'Stopped'
        except Exception as e:
            return False, str(e)


def _stream_logs(proc):
    # read stdout and write to Streamlit log area
    for line in proc.stdout:
        with open('assistant_ui.log', 'a', encoding='utf-8') as f:
            f.write(line)
        # update UI log
        logs.text(open('assistant_ui.log', 'r', encoding='utf-8').read())
    # process finished
    logs.text(open('assistant_ui.log', 'r', encoding='utf-8').read())

# react to buttons
if start_button:
    ok, msg = start_assistant(role_text, use_openai)
    status.info(msg)
if stop_button:
    ok, msg = stop_assistant()
    status.info(msg)
if restart_button:
    stop_assistant()
    time.sleep(0.5)
    ok, msg = start_assistant(role_text, use_openai)
    status.info(msg)

st.markdown("---")
st.header("Notes & Tips")
st.markdown("""
- This UI launches the existing `assistant_desktop_offline.py` script as a subprocess and passes the system prompt through the `ASSISTANT_SYSTEM_PROMPT` environment variable.
- Make sure `assistant_desktop_offline.py` is in the same folder, or set the environment variable `ASSISTANT_SCRIPT_PATH` to its path.
- The assistant writes logs to `assistant_ui.log` and the UI streams them live.
- If you don't want OpenAI chat, uncheck the "Enable OpenAI Chat" box — the assistant will still run (but may produce limited responses).
""")

st.markdown("---")
st.caption("Developed for local/offline use with pyttsx3 TTS and Vosk ASR. Ensure your mic and audio playback devices are accessible to the script.")
