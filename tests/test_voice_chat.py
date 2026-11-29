import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import main as app_module  # noqa: E402


class FakeLLM:
    """Deterministic mock LLM capturing prompt inputs for verification."""

    def __init__(self, notes_md="# Notes\n\n- **Mutex** prevents race conditions.", chat_md=None):
        self.notes_md = notes_md
        self.chat_md = chat_md
        self.invocations = []

    def invoke(self, prompt_value):
        self.invocations.append(prompt_value)
        text = prompt_value.to_string() if hasattr(prompt_value, "to_string") else str(prompt_value)
        if "Part 1: Comprehensive Chapter Study Notes" in text:
            return SimpleNamespace(content=self.notes_md)
        if callable(self.chat_md):
            return SimpleNamespace(content=self.chat_md(text))
        return SimpleNamespace(
            content=self.chat_md or "## Mutex\n\nA **mutex** ensures *mutual exclusion*.\n\nSource: Page 1"
        )


class VoiceChatBackendTests(unittest.TestCase):
    def setUp(self):
        app_module.app.config["TESTING"] = True
        app_module.app.config["WTF_CSRF_ENABLED"] = False
        app_module._retriever_store.clear()
        app_module._notes_store.clear()
        self.client = app_module.app.test_client()

    def test_supported_language_speech_config(self):
        expected = {
            "en": ("en-IN", True),
            "hi": ("hi-IN", True),
            "de": ("de-DE", True),
            "ru": ("ru-RU", True),
            "sa": (None, False),
        }
        for code, (locale, voice_ok) in expected.items():
            cfg = app_module.SUPPORTED_LANGUAGES[code]
            self.assertEqual(cfg["speech_locale"], locale)
            self.assertEqual(cfg["voice_supported"], voice_ok)
        self.assertIn("Sanskrit", app_module.SUPPORTED_LANGUAGES["sa"]["voice_unavailable_message"])

    def test_render_chat_response_strips_html_markdown_and_sources(self):
        raw_md = (
            "### Binary Search\n\n"
            "Use **divide and conquer** on `sorted` arrays with [docs](https://example.com).\n\n"
            "- Step 1: Compare middle\n"
            "- Step 2: Halve interval\n\n"
            "| Case | Time |\n| --- | --- |\n| Worst | O(log n) |\n\n"
            "Source: Page 4, Lecture 2"
        )
        html_out, plain_out = app_module._render_chat_response(raw_md)
        self.assertIn("<h3>Binary Search</h3>", html_out)
        self.assertIn("<strong>divide and conquer</strong>", html_out)

        self.assertNotIn("<", plain_out)
        self.assertNotIn("**", plain_out)
        self.assertNotIn("###", plain_out)
        self.assertNotIn("`", plain_out)
        self.assertNotIn("https://example.com", plain_out)
        self.assertNotIn("Source: Page 4", plain_out)
        self.assertIn("Binary Search", plain_out)
        self.assertIn("Use divide and conquer on sorted arrays with docs.", plain_out)
        self.assertIn("Step 1: Compare middle", plain_out)
        self.assertIn("Worst, O(log n)", plain_out)

    def test_render_chat_response_preserves_mid_sentence_source_word(self):
        raw_md = (
            "The primary source: sunlight drives photosynthesis.\n\n"
            "Sources:\n"
            "- Chapter 1, Page 2\n"
            "- Slide 5"
        )
        _, plain_out = app_module._render_chat_response(raw_md)
        self.assertIn("The primary source: sunlight drives photosynthesis.", plain_out)
        self.assertNotIn("Chapter 1, Page 2", plain_out)
        self.assertNotIn("Slide 5", plain_out)

    def test_render_chat_response_strips_markdown_source_lists_and_headings(self):
        cases = [
            (
                "The primary source: sunlight.\n\nSources:\n\n- Chapter 1, Page 2\n- Slide 5",
                "The primary source: sunlight.",
                ["Sources", "Chapter 1", "Slide 5"],
            ),
            (
                "Mutexes guard shared state.\n\n### Sources\n- Lecture 3\n- Page 9\n\nNext topic follows.",
                "Mutexes guard shared state.\n\nNext topic follows.",
                ["Sources", "Lecture 3", "Page 9"],
            ),
            (
                "### References\n\n* Doc A\n* Doc B",
                "",
                ["References", "Doc A", "Doc B"],
            ),
            (
                "उत्तर सारांश।\n\nस्रोत:\n\n- पृष्ठ 4",
                "उत्तर सारांश।",
                ["स्रोत", "पृष्ठ 4"],
            ),
            (
                "Kurze Antwort.\n\nQuellen:\n\n- Folie 2",
                "Kurze Antwort.",
                ["Quellen", "Folie 2"],
            ),
            (
                "Краткий ответ.\n\nИсточники:\n\n- Слайд 3",
                "Краткий ответ.",
                ["Источники", "Слайд 3"],
            ),
        ]
        for raw_md, expected_in, forbidden in cases:
            _, plain_out = app_module._render_chat_response(raw_md)
            for part in expected_in.split("\n\n"):
                if part:
                    self.assertIn(part, plain_out, msg=f"Missing {part!r} in {plain_out!r}")
            for bad in forbidden:
                self.assertNotIn(bad, plain_out, msg=f"Unexpected citation {bad!r} in {plain_out!r}")

    def test_render_chat_response_handles_multilingual_refusals_and_list_content(self):
        for code, cfg in app_module.SUPPORTED_LANGUAGES.items():
            _, plain_out = app_module._render_chat_response(cfg["not_found"])
            self.assertEqual(plain_out, cfg["not_found"], msg=f"Refusal mismatch for {code}")

        _, list_plain = app_module._render_chat_response([{"type": "text", "text": "**Answered** & verified `<ok>`."}])
        self.assertEqual(list_plain, "Answered & verified <ok>.")

    def test_upload_chat_and_export_flow_for_voice_languages(self):
        sample_doc = (
            b"Operating systems use semaphores and mutexes to coordinate concurrent processes. "
            b"A mutex provides mutual exclusion for critical sections."
        )
        for code, expected_locale in [("en", "en-IN"), ("hi", "hi-IN"), ("de", "de-DE"), ("ru", "ru-RU")]:
            fake_llm = FakeLLM(
                notes_md=f"# Study Notes ({code})\n\n- **Mutex** summary.",
                chat_md=lambda _t, c=code: (
                    app_module.SUPPORTED_LANGUAGES[c]["not_found"]
                    if "quantum" in _t.lower()
                    else "A **mutex** enforces *mutual exclusion*.\n\nSource: Slide 1"
                ),
            )
            with tempfile.TemporaryDirectory() as tmpdir:
                orig_cwd = os.getcwd()
                os.chdir(tmpdir)
                os.makedirs("uploads", exist_ok=True)
                try:
                    with patch.object(app_module, "get_llm", return_value=fake_llm):
                        client = app_module.app.test_client()
                        upload_resp = client.post(
                            "/",
                            data={
                                "target_language": code,
                                "file": (BytesIO(sample_doc), "notes.txt"),
                            },
                            content_type="multipart/form-data",
                        )
                        self.assertEqual(upload_resp.status_code, 200)
                        page_html = upload_resp.get_data(as_text=True)

                        self.assertIn(f'"{expected_locale}"', page_html)
                        self.assertIn('id="mic-btn"', page_html)
                        self.assertIn('id="voice-privacy-tooltip"', page_html)
                        self.assertIn('class="listen-btn', page_html)
                        self.assertNotIn('id="mic-btn"\n                                    disabled', page_html)

                        chat_resp = client.post("/chat", data={"query": "What is a mutex?"})
                        self.assertEqual(chat_resp.status_code, 200)
                        chat_json = chat_resp.get_json()
                        self.assertIsNotNone(chat_json)
                        self.assertIn("<strong>mutex</strong>", chat_json["html"])
                        self.assertEqual(chat_json["plain_text"], "A mutex enforces mutual exclusion.")

                        refusal_resp = client.post("/chat", data={"query": "Explain quantum tunneling"})
                        self.assertEqual(refusal_resp.status_code, 200)
                        refusal_json = refusal_resp.get_json()
                        self.assertEqual(refusal_json["plain_text"], app_module.SUPPORTED_LANGUAGES[code]["not_found"])

                        export_resp = client.get("/export/notes.md")
                        self.assertEqual(export_resp.status_code, 200)
                        self.assertIn(f"Study Notes ({code})", export_resp.get_data(as_text=True))
                finally:
                    os.chdir(orig_cwd)

    def test_sanskrit_renders_disabled_voice_controls_and_preserves_text_chat(self):
        sample_doc = b"A semaphore is a synchronization primitive used in operating systems."
        fake_llm = FakeLLM(
            notes_md="# अध्ययनटिप्पणी",
            chat_md=app_module.SUPPORTED_LANGUAGES["sa"]["not_found"],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            os.makedirs("uploads", exist_ok=True)
            try:
                with patch.object(app_module, "get_llm", return_value=fake_llm):
                    upload_resp = self.client.post(
                        "/",
                        data={
                            "target_language": "sa",
                            "file": (BytesIO(sample_doc), "os.txt"),
                        },
                        content_type="multipart/form-data",
                    )
                    self.assertEqual(upload_resp.status_code, 200)
                    page_html = upload_resp.get_data(as_text=True)

                    self.assertIn('supportedLanguage: false', page_html)
                    self.assertIn("not yet available in Sanskrit", page_html)
                    # Both mic button and greeting Listen button must be disabled in HTML
                    mic_pos = page_html.index('id="mic-btn"')
                    self.assertIn("disabled", page_html[mic_pos:mic_pos + 220])
                    listen_pos = page_html.index('class="listen-btn')
                    self.assertIn("disabled", page_html[listen_pos:listen_pos + 650])

                    chat_resp = self.client.post("/chat", data={"query": "What is a semaphore?"})
                    self.assertEqual(chat_resp.status_code, 200)
                    chat_json = chat_resp.get_json()
                    self.assertEqual(chat_json["plain_text"], app_module.SUPPORTED_LANGUAGES["sa"]["not_found"])
            finally:
                os.chdir(orig_cwd)

    def test_chat_error_paths_return_structured_json(self):
        # Empty query
        resp = self.client.post("/chat", data={"query": "   "})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["error"], "Please provide a query.")

        # Missing language
        resp = self.client.post("/chat", data={"query": "Hello"})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("upload study material", resp.get_json()["error"].lower())

        # Language set but no retriever uploaded
        with self.client.session_transaction() as sess:
            sess["session_id"] = "missing-retriever-sid"
            sess["target_language"] = "hi"
        resp = self.client.post("/chat", data={"query": "Hello"})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["error"], app_module.SUPPORTED_LANGUAGES["hi"]["error_no_pdf"])

    def test_rendered_result_js_syntax_and_behavior(self):
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("Node.js not installed")

        harness = os.path.join(PROJECT_ROOT, "tests", "verify_frontend.js")
        with app_module.app.app_context():
            for code, cfg in app_module.SUPPORTED_LANGUAGES.items():
                rendered = app_module.render_template(
                    "result.html",
                    summary="<p>Notes</p>",
                    target_language=cfg["name"],
                    target_language_code=code,
                    speech_locale=cfg["speech_locale"],
                    voice_supported=cfg["voice_supported"],
                    voice_unavailable_message=cfg.get("voice_unavailable_message", ""),
                    chat_greeting=cfg["chat_greeting"],
                    filename="sample.pdf",
                    has_notes=True,
                    export_lang=code,
                )
                scripts = re.findall(r"<script>(.*?)</script>", rendered, flags=re.DOTALL)
                self.assertGreaterEqual(len(scripts), 2)
                client_js = scripts[-1]

                with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
                    tf.write(client_js)
                    js_path = tf.name
                try:
                    syntax_proc = subprocess.run(
                        [node_bin, "--check", js_path],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(
                        syntax_proc.returncode,
                        0,
                        msg=f"JS syntax error for {code}: {syntax_proc.stderr}",
                    )
                    if code in ("en", "sa"):
                        beh_proc = subprocess.run(
                            [node_bin, harness, js_path, code],
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        self.assertEqual(
                            beh_proc.returncode,
                            0,
                            msg=f"JS behavior failed for {code}: {beh_proc.stderr}\n{beh_proc.stdout}",
                        )
                    if code == "en":
                        unsup_proc = subprocess.run(
                            [node_bin, harness, js_path, "unsupported"],
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        self.assertEqual(
                            unsup_proc.returncode,
                            0,
                            msg=f"JS unsupported browser check failed: {unsup_proc.stderr}",
                        )
                finally:
                    if os.path.exists(js_path):
                        os.unlink(js_path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
