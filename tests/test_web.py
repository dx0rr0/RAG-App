import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from rag_app.adapters.config import Settings
from rag_app.presentation.web import create_app


class WebSmokeTests(unittest.TestCase):
    def test_local_pages_health_and_state_start_without_ai_calls(self):
        with tempfile.TemporaryDirectory() as root:
            settings = Settings(database_path=Path(root) / "test.sqlite3", openrouter_api_key="")
            app = create_app(settings=settings, start_worker=False)
            with TestClient(app) as client:
                page = client.get("/")
                self.assertEqual(page.status_code, 200)
                self.assertIn("Talk to your videos", page.text)
                self.assertEqual(client.get("/health").json()["retrieval"], "hybrid")
                state = client.get("/api/state").json()
                self.assertEqual(state["channels"], [])
                self.assertEqual(state["jobs"], [])
                self.assertEqual(client.get("/static/app.js").status_code, 200)



class DemoModeTests(unittest.TestCase):
    def make_client(self, root, **limits):
        settings = Settings(database_path=Path(root) / "demo.sqlite3", openrouter_api_key="", demo_mode=True, **limits)
        app = create_app(settings=settings, start_worker=False)
        return app

    def test_demo_library_is_read_only_and_page_shows_the_demo(self):
        with tempfile.TemporaryDirectory() as root:
            with TestClient(self.make_client(root)) as client:
                page = client.get("/")
                self.assertIn("Ask the AI Engineer talks", page.text)
                self.assertIn("example-questions", page.text)
                self.assertNotIn("channel-form", page.text)
                self.assertTrue(client.get("/api/state").json()["demo"])
                self.assertEqual(client.post("/api/channels", json={"url": "https://www.youtube.com/@x"}).status_code, 403)
                self.assertEqual(client.post("/api/channels/x/refresh").status_code, 403)
                self.assertEqual(client.post("/api/ingestion/approve", json={"video_ids": ["a"]}).status_code, 403)

    def test_demo_limits_questions_per_visitor(self):
        with tempfile.TemporaryDirectory() as root:
            with TestClient(self.make_client(root, demo_questions_per_ip_per_hour=2)) as client:
                codes = [client.post("/api/chat", json={"question": "hola"}).status_code for _ in range(3)]
                # An empty library abstains without calling a model; the third question is refused.
                self.assertEqual(codes[:2], [200, 200])
                self.assertEqual(codes[2], 429)


class DemoLimiterTests(unittest.TestCase):
    def test_daily_ceilings_and_hourly_window(self):
        from rag_app.presentation.demo import DemoLimiter
        now = [0.0]
        limiter = DemoLimiter(per_ip_per_hour=1, questions_per_day=2, usd_per_day=1.0, clock=lambda: now[0])
        self.assertIsNone(limiter.check("a"))
        self.assertIsNotNone(limiter.check("a"))
        now[0] = 3601
        self.assertIsNone(limiter.check("a"))
        self.assertIsNotNone(limiter.check("b"))  # two questions today in total
        now[0] = 86400 * 2
        limiter.record_cost(1.5)
        self.assertIsNotNone(limiter.check("c"))  # the day's spend is used up

if __name__ == "__main__":
    unittest.main()
