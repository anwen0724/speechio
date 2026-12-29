"""Exercise the real loopback application in Chrome without submitting model tasks."""

import base64
import io
import wave
from importlib import import_module
from pathlib import Path
from threading import Thread
from typing import Any

import pytest
from apps.playground.server import Server
from apps.playground.service import Playground

import speechio


def test_app_uses_checkout() -> None:
    repo = Path(__file__).resolve().parents[3]
    assert Path(speechio.__file__).samefile(repo / "src/speechio/__init__.py")


def sample(seconds: int, channels: int) -> dict[str, object]:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setparams((channels, 2, 16000, 0, "NONE", ""))
        stream.writeframes(b"\0\0" * 16000 * channels * seconds)
    return {"name": f"{seconds}.wav", "mimeType": "audio/wav", "buffer": buffer.getvalue()}


def verify(page: Any, port: int, storage: Path) -> None:
    page.set_default_timeout(10000)
    page.goto(f"http://127.0.0.1:{port}/")
    page.wait_for_selector("#asr:not([hidden])")
    page.set_input_files("#asr .file", sample(2, 2))
    page.wait_for_selector("#asr .chosen:not([hidden])")
    if not page.locator("#asr .primary").is_disabled():
        raise RuntimeError("Did not require explicit mixing")
    page.check("#asr input[name=mix]")
    if "mix_down=True" not in page.locator("#asr code").text_content():
        raise RuntimeError("Mixing choice missing from Python example")
    page.click("#asr .round")
    page.wait_for_function("() => document.querySelector('#asr audio').currentTime > 0")
    # Replacing a playing element can deliver a stale timeupdate after the swap.
    page.set_input_files("#asr .file", sample(3, 1))
    page.wait_for_selector("#asr .filename:text-is('3.wav')")
    page.wait_for_function("() => document.querySelector('#asr audio').readyState >= 1")
    if not page.locator("#asr .clock").text_content().endswith(" / 0:03.0"):
        raise RuntimeError("Duration overwritten by previous recording")
    if "mix_down" in page.locator("#asr code").text_content():
        raise RuntimeError("Previous recording's settings leaked")
    page.click("nav a[href='#tts']")
    page.click(".choices summary")
    page.wait_for_selector(".choices .catalog .error:has-text('无法创建音色库目录')")
    assert not page.locator(".choices .catalog .empty").count()
    storage.unlink()
    page.click(".choices button:text-is('重新读取')")
    page.wait_for_selector(".choices .catalog .empty:has-text('尚无已保存音色')")
    page.click(".choices summary")
    page.click("nav a[href='#voice']")
    page.click("#voice a[href='#create']")
    page.fill("#create textarea[name=description]", "Warm")
    design = page.locator("#create .controls code").text_content()
    assert 'description="Warm"' in design and "voice=" not in design
    page.once("dialog", lambda dialog: dialog.accept())
    page.set_input_files("#create .file", sample(2, 1))
    page.wait_for_selector("#create .chosen")
    page.click("#create .caption summary")
    page.fill("#create input[name=instruction]", "quiet")
    page.fill("#create textarea[name=reference]", "example")
    clone = page.locator("#create .controls code").text_content()
    assert 'VoiceReference("2.wav", text="example")' in clone
    assert "create_voice(model=model, reference=reference)" in clone
    assert 'voice=VoiceData("created.siov")' in clone
    if not page.locator("#create input[name=instruction]").is_disabled():
        raise RuntimeError("Instruction is still enabled with reference text")
    if "instruction=" in page.locator("#create .controls code").text_content():
        raise RuntimeError("Disabled instruction still sent")
    page.fill("#create textarea[name=reference]", "")
    if 'instruction="quiet"' not in page.locator("#create .controls code").text_content():
        raise RuntimeError("Instruction draft not restored")
    # Only simulate the model answer; the form, transfer and player remain real.
    page.click("nav a[href='#asr']")
    page.route(
        "**/asr",
        lambda route: route.fulfill(
            json={
                "text": "<sample>",
                "language": "en",
                "source": "test",
                "units": [["<sample>", 1500, 2000]],
            }
        ),
        times=1,
    )
    page.click("#asr .primary")
    page.click("#asr .transcript summary")
    page.locator("#asr audio").evaluate(
        """audio => audio.addEventListener('seeking', () => {
          audio.dataset.seekTarget = String(audio.currentTime);
        }, {once: true})"""
    )
    page.click("#asr .units button")
    page.wait_for_function("() => document.querySelector('#asr audio').currentTime > 1.6")
    page.wait_for_function("() => document.querySelector('#asr audio').dataset.seekTarget")
    position = page.locator("#asr audio").evaluate("audio => Number(audio.dataset.seekTarget)")
    if abs(position - 1.5) > 0.1:
        raise RuntimeError("Playback did not seek to the selected unit")
    page.click("#asr .round")
    # Pausing before play() settles cancels playback; it isn't a format error.
    page.locator("#asr .units button").evaluate(
        """button => {
          button.click();
          document.querySelector('#asr .round').click();
        }"""
    )
    if page.locator("#asr .preview .error").is_visible():
        raise RuntimeError("Pausing a pending seek reported a playback failure")
    page.click("#asr .toText")
    page.keyboard.press("Escape")
    if page.locator("#tts textarea[name=text]").input_value() == "<sample>":
        raise RuntimeError("Cancelling transfer replaced the draft")
    page.focus("#asr .toText")
    page.keyboard.press("Enter")
    page.click("dialog .confirm")
    page.wait_for_selector("#tts:visible")
    page.click("nav a[href='#voice']")
    page.click("#voice a[href='#create']")
    page.click("#create .back")
    page.wait_for_selector("#library:visible")
    page.click("nav a[href='#tts']")
    if page.locator("#tts textarea[name=text]").input_value() != "<sample>":
        raise RuntimeError("Lost the transferred draft")
    page.click("nav a[href='#asr']")
    page.route(
        "**/asr",
        lambda route: route.fulfill(
            json={"text": "", "language": None, "source": None, "units": []}
        ),
        times=1,
    )
    page.click("#asr .primary")
    page.wait_for_selector("#asr .text:has-text('未识别到语音')")
    if page.locator("#asr .toText").is_visible() or page.locator("#asr .units button").count():
        raise RuntimeError("Silent input left a stale transfer or timestamp")
    for width in (1280, 768, 390):
        page.set_viewport_size({"width": width, "height": 850})
        for tab in ("tts", "voice", "create", "asr"):
            page.click(f"{'#voice' if tab == 'create' else 'nav'} a[href='#{tab}']")
            page.wait_for_selector(f"#{tab}:visible")
            if page.evaluate("document.documentElement.scrollWidth > window.innerWidth"):
                raise RuntimeError(f"Horizontal overflow on {tab} at {width}px")
    page.click("nav a[href='#asr']")
    page.wait_for_selector("#asr .filename:text-is('3.wav')")


def sound_workflow(page: Any, port: int) -> None:
    """Intercept inference only. Exercise actual files, per-workspace state and requests."""
    page.set_default_timeout(6000)
    page.goto(f"http://127.0.0.1:{port}/#tts")
    calls = []
    takes = []
    heard = sample(4, 1)["buffer"]
    assert isinstance(heard, bytes)
    audio = base64.b64encode(heard).decode()

    def answer(route):
        op = route.request.url.rsplit("/", 1)[1]
        calls.append((op, route.request.post_data_json))
        reply = {
            "file": audio,
            "duration": 4,
            "channels": 1,
            "rate": 16000,
            "format": "WAV",
            "subtype": "PCM_16",
            "peaks": [0.1] * 50,
        }
        if op == "design" and route.request.post_data_json["description"] == "Second":
            other = sample(3, 1)["buffer"]
            assert isinstance(other, bytes)
            reply.update(file=base64.b64encode(other).decode(), duration=3)
        if op in {"clone", "preview"}:
            takes.append(f"take-{len(calls)}")
            reply.update(
                token=takes[-1],
                paired=False,
                controls={"description": False, "instruction": True},
            )
        route.fulfill(json=reply)

    for op in ("tts", "clone", "design", "preview"):
        page.route("**/" + op, answer)
    page.fill("#tts [name=text]", "Draft")
    page.fill("#tts [name=description]", "Warm")
    page.fill("#tts [name=instruction]", "Quiet")
    page.click("#tts .controls .primary")
    page.wait_for_selector("#tts .records .entry")
    assert calls[0][1]["description"] == "Warm"
    assert 'description="Warm"' in page.locator("#tts .current code").text_content()

    page.once("dialog", lambda dialog: dialog.dismiss())
    page.set_input_files("#tts .file", sample(1, 1))
    page.wait_for_selector("#tts .file-status", state="hidden")
    assert page.locator("#tts [name=description]").is_enabled()
    page.once("dialog", lambda dialog: dialog.accept())
    page.set_input_files("#tts .file", sample(2, 2))
    page.wait_for_selector("#tts .chosen")
    assert page.locator("#tts .controls .primary").is_disabled()
    page.check("#tts [name=mix]")
    page.click("#tts .caption summary")
    page.fill("#tts [name=reference]", "Original")
    assert page.locator("#tts [name=instruction]").is_disabled()
    code = page.locator("#tts .controls code").text_content()
    assert 'VoiceReference("2.wav", text="Original", mix_down=True)' in code
    assert "reference=reference" in code and "create_voice" not in code
    page.click("#tts .controls .primary")
    page.wait_for_selector("#tts .entry:nth-child(2)")
    operation, payload = calls[-1]
    assert operation == "tts" and payload["choice"] == "reference"
    assert payload["reference"] == "Original" and payload["mix"]
    assert not {"instruction", "description", "token", "id"}.intersection(payload)

    page.click("#tts .material > button")
    page.wait_for_selector("#create:visible")
    assert page.locator("#create [name=reference]").input_value() == "Original"
    assert page.locator("#create [name=mix]").is_checked()
    assert page.locator("#create [name=text]").input_value() != "Draft"
    page.click("#create .back")
    page.once("dialog", lambda dialog: dialog.accept())
    page.click("#tts .current .choose")
    page.wait_for_selector("#create .filename:text-is('tts-2.wav')")
    assert not page.locator("#create [name=reference]").input_value()
    page.click("#create .controls .primary")
    page.wait_for_selector("#create .records .entry")
    assert calls[-1][0] == "clone" and calls[-1][1]["file"] == audio
    page.fill("#create [name=text]", "Again")
    page.click("#create .controls .primary")
    page.wait_for_selector("#create .records .entry:nth-child(2)")
    assert calls[-1][0] == "preview" and calls[-1][1]["token"] == takes[0]
    page.click("#create .back")
    page.wait_for_selector("#tts:visible")
    assert page.locator("#tts [name=reference]").input_value() == "Original"
    page.click("#tts .choices summary")
    page.fill("#tts input[type=search]", "试听 1")
    page.click("#tts .options .audition")
    assert page.locator("#tts .filename").inner_text() == "2.wav"
    page.once("dialog", lambda dialog: dialog.accept())
    page.click("#tts .options .choose")
    assert page.locator("#tts [name=instruction]").input_value() == "Quiet"
    assert page.locator("#tts [name=instruction]").is_enabled()
    page.click("#tts .controls .primary")
    page.wait_for_selector("#tts .records .entry:nth-child(3)")
    assert calls[-1][1]["token"] == takes[0] and "file" not in calls[-1][1]
    page.click("#tts .records .entry:nth-child(2) button:text-is('恢复文稿和设置')")
    page.click("dialog .confirm")
    page.wait_for_selector("#tts .chosen")
    assert page.locator("#tts [name=reference]").input_value() == "Original"
    assert page.locator("#tts [name=mix]").is_checked()
    assert len(calls) == 5

    # The selected audition, not the latest one or the live form, owns the extraction.
    page.click("nav a[href='#voice']")
    page.click("#voice a[href='#create']")
    page.once("dialog", lambda dialog: dialog.accept())
    page.click("#create .chosen button:text-is('移除')")
    for i, description in enumerate(("First", "Second"), start=1):
        page.fill("#create [name=description]", description)
        page.click("#create .controls .primary")
        page.wait_for_selector(f"#create .take:nth-child({i})")
    page.click("#create .take:nth-child(2) button:text-is('选择这段')")
    page.fill("#create [name=description]", "Not a take")
    page.click("#create .current .emphasis")
    page.click("dialog .confirm")
    page.wait_for_selector("#create .offer")
    assert calls[-1][0] == "clone"
    assert calls[-1][1]["file"] == audio and calls[-1][1]["from_design"]
    assert not {"description", "reference", "instruction"}.intersection(calls[-1][1])
    assert page.locator("#create .take[aria-current] strong").inner_text().startswith("试听 3")
    page.click("#create .back")
    page.wait_for_selector("#voice:visible")
    assert page.locator("#library .catalog .empty").is_visible()


def test_browser_workflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Keep the browser profile and Playwright artifacts in this test's sandbox.
    for name in ("TEMP", "TMP", "TMPDIR"):
        monkeypatch.setenv(name, str(tmp_path))
    storage = tmp_path / "data"
    storage.touch()  # A file blocks first-time directory creation until the user resolves it.
    app = Playground(tmp_path / "models", "cpu", storage)
    with Server(app, 0) as server, import_module("playwright.sync_api").sync_playwright() as api:
        browser = api.chromium.launch(channel="chrome")
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            verify(browser.new_page(), server.server_port, storage)
            sound_workflow(browser.new_page(), server.server_port)
        finally:
            server.shutdown()
            thread.join()
            browser.close()
