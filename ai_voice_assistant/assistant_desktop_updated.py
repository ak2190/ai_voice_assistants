import base64
from threading import Lock, Thread
import time
import numpy
import cv2
import openai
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

# Load .env (if present) for OPENAI_API_KEY or set env var externally
load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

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
            screenshot = cv2.cvtColor(numpy.array(screenshot), cv2.COLOR_RGB2BGR)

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
        player = PyAudio().open(format=paInt16, channels=1, rate=24000, output=True)

        # Uses the same openai streaming TTS used previously in this project
        with openai.audio.speech.with_streaming_response.create(
            model="tts-1",
            voice="alloy",
            response_format="pcm",
            input=response,
        ) as stream:
            for chunk in stream.iter_bytes(chunk_size=1024):
                player.write(chunk)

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
    """Write audio to a temporary WAV file and send that file to OpenAI."""
    global _total_audio_seconds

    try:
        wav_bytes = audio.get_wav_data()

        # Debounce small chunks (ignore < 0.5s audio)
        wav_io_check = io.BytesIO(wav_bytes)
        duration = _get_wav_duration_seconds(wav_io_check)
        if duration < 0.5:
            return None

        # Create a temp file with .wav extension so OpenAI recognizes it.
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tf.write(wav_bytes)
            temp_name = tf.name

        _total_audio_seconds += duration

        with open(temp_name, "rb") as f:
            resp = openai.audio.transcriptions.create(
                model="whisper-1",
                file=f,
                language="en"
            )

        try:
            os.remove(temp_name)
        except OSError:
            pass

        text = resp.get("text") if isinstance(resp, dict) else getattr(resp, "text", None)
        return text.strip() if text else None

    except Exception as e:
        print(f"Transcription error: {e}")
        try:
            if 'temp_name' in locals() and os.path.exists(temp_name):
                os.remove(temp_name)
        except Exception:
            pass
        return None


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
    estimated_cost = minutes * 0.006  # $0.006 per audio minute (Whisper rate)
    print(f"Total audio processed: {_total_audio_seconds:.2f} seconds ({minutes:.3f} min)")
    print(f"Estimated Whisper cost: ${estimated_cost:.4f}")
