"""Real loopback HTTP verifies that error responses do not hang or become mock success."""
import contextlib
import importlib.util
import io
import threading
import unittest
import urllib.error
from email.message import Message
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import httpx


class EdgeIngestionTransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[2] / "gateway-infra/scripts/joy3_edge_node.py"
        spec = importlib.util.spec_from_file_location("cv_edge_transport", source)
        cls.edge = importlib.util.module_from_spec(spec)
        with patch("urllib.request.urlopen", side_effect=OSError("No discovery network in tests")):
            spec.loader.exec_module(cls.edge)

    def request_with_error(self, error):
        server = ThreadingHTTPServer(("127.0.0.1", 0), self.edge.Joy3EdgeDispatcherHandler)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            with contextlib.redirect_stdout(io.StringIO()), patch.object(self.edge.urllib.request, "urlopen", side_effect=error):
                return httpx.post(f"http://127.0.0.1:{server.server_port}/api/v1/profile/upload-transcript", content=b"synthetic fixture", timeout=1.0)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_validation_error_has_complete_http_framing(self):
        body = b'{"detail":"Unreadable synthetic PDF"}'
        headers = Message()
        headers["Content-Type"] = "application/problem+json"
        response = self.request_with_error(urllib.error.HTTPError("http://fixture.invalid", 422, "Unprocessable Entity", headers, io.BytesIO(body)))
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.content, body)
        self.assertEqual(int(response.headers["content-length"]), len(body))
        self.assertEqual(response.headers["content-type"], "application/problem+json")

    def test_connection_error_returns_502_without_read_timeout(self):
        response = self.request_with_error(OSError("Synthetic upstream unavailable"))
        self.assertEqual(response.status_code, 502)
        self.assertIn("detail", response.json())
        self.assertEqual(int(response.headers["content-length"]), len(response.content))


if __name__ == "__main__":
    unittest.main(verbosity=2)
