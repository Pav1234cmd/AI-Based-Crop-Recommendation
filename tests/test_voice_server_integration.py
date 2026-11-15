"""Real-server check: start Streamlit, open a genuine session over its websocket, and confirm the voice component is rendered and its page is served.
(Optional: needs the `websockets` package; skipped otherwise.)"""
import asyncio
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

websockets = pytest.importorskip("websockets")
ROOT = Path(__file__).resolve().parent.parent


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _status(url: str) -> int:
    try:
        return urllib.request.urlopen(url, timeout=5).status
    except urllib.error.HTTPError as e:
        return e.code


async def _run_session(port: int) -> list[str]:
    from streamlit.proto.BackMsg_pb2 import BackMsg
    from streamlit.proto.ForwardMsg_pb2 import ForwardMsg
    components = []
    async with websockets.connect(f"ws://127.0.0.1:{port}/_stcore/stream", subprotocols=["streamlit"], open_timeout=15) as ws:
        msg = BackMsg(); msg.rerun_script.query_string = ""
        await ws.send(msg.SerializeToString())
        while True:
            fm = ForwardMsg(); fm.ParseFromString(await asyncio.wait_for(ws.recv(), timeout=30))
            kind = fm.WhichOneof("type")
            if kind == "delta" and fm.delta.WhichOneof("type") == "new_element" and fm.delta.new_element.WhichOneof("type") == "component_instance":
                components.append(fm.delta.new_element.component_instance.component_name)
            if kind == "script_finished":
                return components


def test_voice_component_is_rendered_and_served_by_a_real_streamlit_server():
    port = _free_port()
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"), "--server.headless", "true", "--server.port", str(port),
                             "--browser.gatherUsageStats", "false"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            if proc.poll() is not None:
                pytest.fail("Streamlit server exited early")
            try:
                if _status(f"http://127.0.0.1:{port}/_stcore/health") == 200:
                    break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            pytest.fail("Streamlit server did not become healthy")
        comps = asyncio.run(_run_session(port))
        assert comps.count("src.voice.crop_voice") == 2                                      # place microphone + answers microphone
        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/component/src.voice.crop_voice/index.html", timeout=5).read().decode()
        assert "streamlit:componentReady" in html and "SpeechRecognition" in html and "speechSynthesis" in html
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
