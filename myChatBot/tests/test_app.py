"""Offline tests: the model is faked, so no API key or credit is used."""
import io
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import chatbot
from streamlit.testing.v1 import AppTest


def fake_reply(question, history, api_key, store=None):
    yield f"echo: {question}"


def broken_reply(*args, **kwargs):
    raise RuntimeError("boom")
    yield


@patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
class AppTests(unittest.TestCase):
    def start(self):
        return AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()

    def test_conversation_and_clear(self):
        with patch("chatbot.stream_reply", fake_reply):
            app = self.start()
            app.chat_input[0].set_value("one").run()
            app.chat_input[0].set_value("two").run()
            self.assertEqual(len(app.session_state.messages), 4)
            app.button[0].click().run()
            self.assertEqual(app.session_state.messages, [])

    def test_blank_message(self):
        app = self.start()
        app.chat_input[0].set_value("   ").run()
        self.assertEqual(len(app.warning), 1)

    def test_api_failure(self):
        with patch("chatbot.stream_reply", broken_reply):
            app = self.start()
            app.chat_input[0].set_value("hi").run()
            self.assertEqual(len(app.error), 1)
            self.assertEqual(app.session_state.messages, [])

    def test_missing_key(self):
        os.environ.pop("GEMINI_API_KEY")
        self.assertEqual(len(self.start().error), 1)

    def test_history_is_sent(self):
        history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
        self.assertEqual(len(chatbot.build_messages("c", history)), 4)

    def test_damaged_pdf(self):
        with self.assertRaisesRegex(ValueError, "Could not read"):
            chatbot.build_vector_store(io.BytesIO(b"not a pdf"), "test-key")


if __name__ == "__main__":
    unittest.main()
