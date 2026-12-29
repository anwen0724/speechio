"""Exercise the real loopback application in Chrome without submitting model tasks."""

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
    page.click(".choices button:text-is('不指定音色')")
    page.click("#tts a[href='#design']")
    page.fill("#design textarea[name=description]", "Warm")
    design = page.locator("#design .controls code").text_content()
    assert 'description="Warm"' in design and "voice=" not in design
    page.click(".tabs a[href='#clone']")
    page.fill("#clone input[name=instruction]", "quiet")
    page.fill("#clone textarea[name=reference]", "example")
    clone = page.locator("#clone .controls code").text_content()
    assert 'VoiceReference("speech.wav", text="example")' in clone
    assert "create_voice(model=model, reference=reference)" in clone
    assert 'voice=VoiceData("created.siov")' in clone
    if not page.locator("#clone input[name=instruction]").is_disabled():
        raise RuntimeError("Instruction is still enabled with reference text")
    if "instruction=" in page.locator("#clone .controls code").text_content():
        raise RuntimeError("Disabled instruction still sent")
    page.fill("#clone textarea[name=reference]", "")
    if 'instruction="quiet"' not in page.locator("#clone .controls code").text_content():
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
    if page.locator("#tts textarea").input_value() == "<sample>":
        raise RuntimeError("Cancelling transfer replaced the draft")
    page.focus("#asr .toText")
    page.keyboard.press("Enter")
    page.click("dialog .confirm")
    page.wait_for_selector("#tts:visible")
    page.click("#tts a[href='#design']")
    page.click(".tabs a[href='#tts']")
    if page.locator("#tts textarea").input_value() != "<sample>":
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
        for tab in ("tts", "voice", "design", "clone", "asr"):
            page.click(f"{'nav' if tab in ('asr', 'tts', 'voice') else '.tabs'} a[href='#{tab}']")
            page.wait_for_selector(f"#{tab}:visible")
            if page.evaluate("document.documentElement.scrollWidth > window.innerWidth"):
                raise RuntimeError(f"Horizontal overflow on {tab} at {width}px")
    page.click("nav a[href='#asr']")
    page.wait_for_selector("#asr .filename:text-is('3.wav')")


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
        finally:
            server.shutdown()
            thread.join()
            browser.close()
