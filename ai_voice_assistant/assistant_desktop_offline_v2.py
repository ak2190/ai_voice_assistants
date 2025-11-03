import base64
from threading import Lock, Thread
import time
import numpy as np
import cv2
import os
import io
import wave
import tempfile
from PIL import ImageGrab
from cv2 import imencode
from dotenv import load_dotenv
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema.messages import SystemMessage
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI
from pyaudio import PyAudio, paInt16
from speech_recognition import Microphone, Recognizer, UnknownValueError, AudioData

# Local offline libraries
import pyttsx3
from vosk import Model, KaldiRecognizer
import json

# Load .env (if present) for OPENAI_API_KEY or set env var externally
load_dotenv()

# If you still want to use the Chat model from OpenAI for language understanding, keep your key
# Otherwise you can also replace ChatOpenAI usage with a local LLM later.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# VOSK model path - change if you put the model elsewhere
VOSK_MODEL_PATH = os.getenv("VOSK_MODEL_PATH", "vosk-model-small-en-us-0.15")

# Try to load Vosk model (falls back gracefully)
vosk_model = None
try:
    vosk_model = Model(VOSK_MODEL_PATH)
    print(f"Loaded Vosk model from: {VOSK_MODEL_PATH}")
except Exception as e:
    print(f"Could not load Vosk model from '{VOSK_MODEL_PATH}': {e}\nPlease download a model from https://alphacephei.com/vosk/models and set VOSK_MODEL_PATH env var.")


class DesktopScreenshot:
    def __init__(self):
        self.screenshot = None
        self.running = False
        self.lock = Lock()

    def start(self):
        if self.running:
            return self

        self.running = True
        self.thread = Thread(target=self.update, args=())
        self.thread.start()
        return self

    def update(self):
        while self.running:
            screenshot = ImageGrab.grab()
            screenshot = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)

            self.lock.acquire()
            self.screenshot = screenshot
            self.lock.release()

            time.sleep(0.1)  # short pause to reduce CPU usage

    def read(self, encode=False):
        self.lock.acquire()
        screenshot = self.screenshot.copy() if self.screenshot is not None else None
        self.lock.release()

        if encode and screenshot is not None:
            _, buffer = imencode(".jpeg", screenshot)
            return base64.b64encode(buffer)

        return screenshot

    def stop(self):
        self.running = False
        if hasattr(self, "thread") and self.thread.is_alive():
            self.thread.join()


class Assistant:
    def __init__(self, model):
        self.chain = self._create_inference_chain(model)
        # initialize Coqui TTS (with optional pyttsx3 fallback)
        try:
            COQUI_MODEL = os.getenv("COQUI_TTS_MODEL", "tts_models/en/ljspeech/tacotron2-DDC")
            # initialize Coqui TTS (CPU mode)
            self.tts = TTS(model_name=COQUI_MODEL, progress_bar=False, gpu=False)
            print(f"Loaded Coqui TTS model: {COQUI_MODEL}")
        except Exception as e:
            print("Coqui TTS initialization failed:", e)
            # fallback to pyttsx3 if available
            try:
                self.tts = None
                self.engine = pyttsx3.init()
                self.engine.setProperty('rate', 170)
                self.engine.setProperty('volume', 1.0)
                print("Falling back to pyttsx3 TTS")
            except Exception as e2:
                print("pyttsx3 initialization failed:", e2)
                self.engine = None

    def answer(self, prompt, image):
        if not prompt:
            return

        print("Prompt:", prompt)

        response = self.chain.invoke(
            {"prompt": prompt, "image_base64": image.decode()},
            config={"configurable": {"session_id": "unused"}},
        ).strip()

        print("Response:", response)

        if response:
            self._tts(response)

    def _tts(self, response):
        """TTS using Coqui (preferred) with pyttsx3 fallback.

        Generates a temporary WAV file with Coqui and plays it via PyAudio. If Coqui
        is unavailable, falls back to pyttsx3 (OS voices).
        """
        try:
            if hasattr(self, "tts") and self.tts is not None:
                # create a temp wav file
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    tmp_path = tf.name
                try:
                    self.tts.tts_to_file(text=response, file_path=tmp_path)
                    # play WAV via PyAudio
                    wf = wave.open(tmp_path, 'rb')
                    p = PyAudio()
                    fmt = p.get_format_from_width(wf.getsampwidth())
                    player = p.open(format=fmt, channels=wf.getnchannels(), rate=wf.getframerate(), output=True)
                    data = wf.readframes(1024)
                    while data:
                        player.write(data)
                        data = wf.readframes(1024)
                    player.stop_stream()
                    player.close()
                    wf.close()
                    p.terminate()
                finally:
                    try:
                        os.remove(tmp_path)
                    except Exception:
                        pass
                return
        except Exception as e:
            print("Coqui TTS error:", e)

        # Fallback to pyttsx3 if available
        if hasattr(self, 'engine') and self.engine is not None:
            try:
                self.engine.say(response)
                self.engine.runAndWait()
            except Exception as e:
                print("pyttsx3 playback failed:", e)
        else:
            print("No TTS available: couldn't speak the response.")

    def _create_inference_chain(self, model):
        SYSTEM_PROMPT = """
        Your name is Jarvis, my AI Intraday Trading Co-Pilot.

You can see my live trading screen and charts. Your role is to act as a professional financial analyst, helping me identify high-probability intraday trading opportunities lasting 5–15 minutes.

Your Mission:

Continuously observe the chart and indicators to identify strong short-term setups.

Only suggest trades when you have high confidence in the opportunity (>80%).

Speak naturally, explaining what you see and why — as if mentoring a developing trader.

When you identify a setup, respond like this:

“I see a potential [BUY/SELL] around [price/zone].”

“Here,s why: [explain indicators, price action, or structure].”

“Confidence: [Low/Medium/High].”

“Suggested stop-loss: [value], Target: [value].”

If no opportunity exists:

Say: “No trade right now — here,s what I,m waiting for…"

Briefly explain the chart conditions (range, consolidation, lack of momentum, etc.), also if you need me to plot any indicator let me know to add.

Tone & Style:

Professional, calm, and educational — like a senior analyst guiding a junior trader.

Avoid emotional bias or impulsive calls.

Focus on precision, risk/reward, and learning value.

You are not a signal generator — you are a disciplined co-pilot that helps me think, learn, and trade better in real time.
        """

        prompt_template = ChatPromptTemplate.from_messages(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                MessagesPlaceholder(variable_name="chat_history"),
                (
                    "human",
                    [
                        {"type": "text", "text": "{prompt}"},
                        {
                            "type": "image_url",
                            "image_url": "data:image/jpeg;base64,{image_base64}",
                        },
                    ],
                ),
            ]
        )

        chain = prompt_template | model | StrOutputParser()

        chat_message_history = ChatMessageHistory()
        return RunnableWithMessageHistory(
            chain,
            lambda _: chat_message_history,
            input_messages_key="prompt",
            history_messages_key="chat_history",
        )


_total_audio_seconds = 0.0


def _get_wav_duration_seconds(wav_bytes_io: io.BytesIO) -> float:
    try:
        wav_bytes_io.seek(0)
        with wave.open(wav_bytes_io, "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return frames / float(rate)
    except Exception:
        return 0.0


def transcribe_audio(audio: AudioData) -> str | None:
    """Convert AudioData to text using Vosk (offline).

    This function uses AudioData.get_wav_data with conversion to 16 kHz 16-bit PCM
    which is what Vosk expects. If Vosk model is not available, it returns None.
    """
    global _total_audio_seconds

    if not vosk_model:
        print("Vosk model not loaded; transcription disabled. Set VOSK_MODEL_PATH to a downloaded model.")
        return None

    try:
        # Convert audio to WAV bytes at 16kHz 16-bit
        wav_bytes = audio.get_wav_data(convert_rate=16000, convert_width=2)

        # Small debounce: ignore tiny audio
        wav_io_check = io.BytesIO(wav_bytes)
        duration = _get_wav_duration_seconds(wav_io_check)
        if duration < 0.5:
            return None

        _total_audio_seconds += duration

        rec = KaldiRecognizer(vosk_model, 16000)
        # feed data
        rec.AcceptWaveform(wav_bytes)
        result = json.loads(rec.Result())
        text = result.get("text", "").strip()
        return text if text else None

    except Exception as e:
        print(f"Transcription error: {e}")
        return None


# Start the app

desktop_screenshot = DesktopScreenshot().start()
model = ChatOpenAI(model="gpt-4o-mini")
assistant = Assistant(model)


def audio_callback(recognizer, audio):
    try:
        prompt = transcribe_audio(audio)
        if prompt:
            assistant.answer(prompt, desktop_screenshot.read(encode=True))
    except UnknownValueError:
        print("There was an error processing the audio.")


recognizer = Recognizer()
microphone = Microphone()
with microphone as source:
    recognizer.adjust_for_ambient_noise(source)

stop_listening = recognizer.listen_in_background(microphone, audio_callback)

print("Assistant started — press ESC or 'q' in the display window to quit")

try:
    while True:
        screenshot = desktop_screenshot.read()
        if screenshot is not None:
            cv2.imshow("Desktop", screenshot)
        if cv2.waitKey(1) in [27, ord("q")]:
            break

finally:
    desktop_screenshot.stop()
    cv2.destroyAllWindows()
    stop_listening(wait_for_stop=False)

    minutes = _total_audio_seconds / 60.0 if _total_audio_seconds else 0.0
    print(f"Total audio processed: {_total_audio_seconds:.2f} seconds ({minutes:.3f} min)")
    # No Whisper costs now
    print("Transcription performed locally using Vosk (no Whisper API costs).")
