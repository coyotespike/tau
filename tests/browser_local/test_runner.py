"""Unit tests for assets/browser_local (tab attach, 1Password attach binding, read_text, state dir).

Run with the tau-local-browser venv Python (needs Pillow):
    <venv>/bin/python -m unittest discover -s tests/browser_local -v
"""

import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ASSETS = Path(__file__).resolve().parents[2] / "assets" / "browser_local"
sys.path.insert(0, str(ASSETS))

try:
    import PIL  # noqa: F401
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("Pillow not installed (use the tau-local-browser venv)")

import cdp_client  # noqa: E402
import runner  # noqa: E402

PAGES = [
    {"id": "AAA", "type": "page", "url": "https://example.com/", "webSocketDebuggerUrl": "ws://x/AAA"},
    {"id": "BBB", "type": "page", "url": "https://shop.test/cart", "webSocketDebuggerUrl": "ws://x/BBB"},
    {"id": "CCC", "type": "page", "url": "https://shop.test/account", "webSocketDebuggerUrl": "ws://x/CCC"},
    {"id": "DDD", "type": "page", "url": "https://claimed.test/"},
]


class AttachTargetTests(unittest.TestCase):
    def test_exact_id_and_unique_url_prefix(self):
        self.assertEqual(cdp_client.match_attach_target(PAGES, "BBB")["id"], "BBB")
        self.assertEqual(cdp_client.match_attach_target(PAGES, " https://example.com ")["id"], "AAA")
        self.assertEqual(cdp_client.match_attach_target(PAGES, "https://shop.test/cart")["id"], "BBB")

    def test_refuses_zero_ambiguous_non_http_and_claimed(self):
        for sel in ("nope", "https://shop.test/", "shop.test", "", "https://claimed.test"):
            with self.assertRaises(RuntimeError, msg=sel):
                cdp_client.match_attach_target(PAGES, sel)

    def test_attached_tab_is_detached_not_closed(self):
        tab = cdp_client.CDPBrowserTab("http://127.0.0.1:9")
        with mock.patch.object(tab, "list_page_targets", return_value=PAGES), mock.patch.object(
            tab, "_connect", side_effect=lambda t: setattr(tab, "target_id", t["id"])
        ):
            self.assertEqual(tab.attach_tab("https://example.com/"), "AAA")
        self.assertFalse(tab.owns_target)
        self.assertEqual(tab.attached_host, "example.com")
        with mock.patch("urllib.request.urlopen") as urlopen:
            tab.close()
            urlopen.assert_not_called()
        self.assertIsNone(tab.target_id)

    def test_owned_tab_is_closed(self):
        tab = cdp_client.CDPBrowserTab("http://127.0.0.1:9")
        tab.target_id = "OWN"
        with mock.patch("urllib.request.urlopen") as urlopen:
            tab.close()
            self.assertIn("/json/close/OWN", urlopen.call_args[0][0].full_url)


class AttachSelectorTests(unittest.TestCase):
    def test_cli_wins_then_prompt_line(self):
        self.assertEqual(runner.resolve_attach_selector("AAA", "ATTACH_TAB: BBB"), "AAA")
        self.assertEqual(runner.resolve_attach_selector(None, "Read it.\nATTACH_TAB: https://example.com/\n"), "https://example.com/")
        self.assertIsNone(runner.resolve_attach_selector(None, "mention ATTACH_TAB: AAA mid-line"))
        self.assertIsNone(runner.resolve_attach_selector(None, "plain task"))


class OnePasswordAttachBindingTests(unittest.TestCase):
    META = {"category": "LOGIN", "urls": ["https://shop.test/login"]}

    def test_attached_host_must_match_live_top_level_host(self):
        runner.verify_1pw_origin_binding(self.META, "https://shop.test/login", "https://shop.test/login")
        runner.verify_1pw_origin_binding(
            self.META, "https://shop.test/login", "https://shop.test/login", attached_host="shop.test"
        )
        with self.assertRaises(RuntimeError):
            runner.verify_1pw_origin_binding(
                self.META, "https://shop.test/login", "https://shop.test/login", attached_host="example.com"
            )
        with self.assertRaises(RuntimeError):
            runner.verify_1pw_origin_binding(
                self.META, "https://shop.test/login", "https://shop.test/login", attached_host=""
            )

    def test_oopif_cross_origin_and_non_login_still_refused(self):
        # Cross-origin iframe host must match item URLs even when top-level matches attached_host
        with self.assertRaises(RuntimeError):
            runner.verify_1pw_origin_binding(
                self.META,
                "https://shop.test/login",
                "https://evil.example/iframe",
                attached_host="shop.test",
            )
        # Non-LOGIN categories remain refused
        note_meta = {"category": "SECURE_NOTE", "urls": ["https://shop.test/login"]}
        with self.assertRaises(RuntimeError):
            runner.verify_1pw_origin_binding(
                note_meta,
                "https://shop.test/login",
                "https://shop.test/login",
                attached_host="shop.test",
            )
        # fetch_1pw_secret enforces attached_host before invoking op CLI
        with mock.patch.object(runner, "verify_op_binary", return_value="/usr/bin/true"), mock.patch.object(
            runner, "_build_op_child_env"
        ) as build_env:
            with self.assertRaises(RuntimeError):
                runner.fetch_1pw_secret(
                    {"op_bin": "/usr/bin/true"},
                    "shop-login",
                    "password",
                    top_url="https://shop.test/login",
                    frame_url="https://shop.test/login",
                    item_meta=self.META,
                    attached_host="example.com",
                )
            build_env.assert_not_called()


class ReadTextDedupTests(unittest.TestCase):
    def rt(self, text, offset=0, has_more=False, url="https://shop.test/cart"):
        return {"url": url, "offset": offset, "has_more": has_more, "text": text}

    def test_duplicate_complete_read_is_detected(self):
        seen = {}
        self.assertEqual(runner.classify_read_text_result(seen, self.rt("a", has_more=True), 2)[0], "partial")
        self.assertEqual(runner.classify_read_text_result(seen, self.rt("cart"), 2), ("complete", 2))
        self.assertEqual(runner.classify_read_text_result(seen, self.rt("cart"), 3), ("duplicate", 2))
        self.assertEqual(runner.classify_read_text_result(seen, self.rt("cart v2"), 4), ("complete", 4))
        self.assertEqual(runner.classify_read_text_result(seen, self.rt("cart", url="https://other/"), 5)[0], "complete")

    def test_serializer_js_keeps_form_state_and_card_boundaries(self):
        js = runner.EXTRACT_FULL_TEXT_JS
        for needle in (
            '[input value="',
            "[SELECTED]",
            "\\n---\\n",
            "cart-item",
            '"password"',
            "one-time-code",
            "data-tau-redacted",
        ):
            self.assertIn(needle, js)


class LegacyStateDirTests(unittest.TestCase):
    def test_stops_only_verified_legacy_server(self):
        with tempfile.TemporaryDirectory() as td:
            legacy = Path(td) / "legacy"
            legacy.mkdir()
            fake = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)", "mlx_vlm.server", "--port", "45677"]
            )
            other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            try:
                (legacy / "server.pid").write_text(f"{fake.pid}\n")
                (legacy / "server.port").write_text("45677\n")
                (legacy / "reaper.pid").write_text(f"{other.pid}\n")
                time.sleep(0.3)
                stopped = runner.retire_legacy_state_dir_server(legacy)
                self.assertEqual(stopped, [fake.pid])
                self.assertIsNotNone(fake.wait(timeout=5))
                self.assertIsNone(other.poll(), "unverified pid must not be signalled")
                self.assertFalse((legacy / "server.pid").exists())
            finally:
                for p in (fake, other):
                    if p.poll() is None:
                        p.kill()
                        p.wait(timeout=5)

    def test_symlinked_legacy_dir_is_ignored(self):
        with tempfile.TemporaryDirectory() as td:
            real = Path(td) / "real"
            real.mkdir()
            (real / "server.pid").write_text(f"{os.getpid()}\n")
            link = Path(td) / "link"
            link.symlink_to(real)
            self.assertEqual(runner.retire_legacy_state_dir_server(link), [])
            self.assertTrue((real / "server.pid").exists())

    def test_writable_legacy_dir_is_ignored(self):
        with tempfile.TemporaryDirectory() as td:
            legacy = Path(td) / "legacy"
            legacy.mkdir()
            (legacy / "server.pid").write_text(f"{os.getpid()}\n")
            os.chmod(legacy, 0o777)
            try:
                self.assertEqual(runner.retire_legacy_state_dir_server(legacy), [])
                self.assertTrue((legacy / "server.pid").exists())
            finally:
                os.chmod(legacy, 0o700)


if __name__ == "__main__":
    unittest.main()
