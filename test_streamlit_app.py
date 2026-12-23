"""Self-check with the backend faked: uv run python test_streamlit_app.py"""

from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest


def fake_get(url):
    output = {"answer": "Yes ![x](http://e.test/a)", "sources": ["a.pdf"]}
    body = {"data": [{"status": "Completed", "output": output}]}
    return httpx.Response(200, json=body, request=httpx.Request("GET", url))


with patch("inngest.Inngest.send_sync", return_value=["id"]), patch("httpx.get", fake_get):
    at = AppTest.from_file("streamlit_app.py").run()
    at.chat_input[0].set_value("Is it?").run()

assert not at.exception and not at.error
assert [m["role"] for m in at.session_state.messages] == ["user", "assistant"]
assert "![" not in at.session_state.messages[1]["content"]
print("ok")
