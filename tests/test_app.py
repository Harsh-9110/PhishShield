import unittest
from unittest.mock import patch

from app import app
from ml_models import predict_phishing
from utils import is_valid_url, normalize_url


class PhishGuardTests(unittest.TestCase):
    def setUp(self):
        app.config.update(TESTING=True)
        self.client = app.test_client()

    def test_health_and_pages(self):
        self.assertEqual(self.client.get("/healthz").json, {"status": "ok"})
        for path in ("/", "/about", "/history"):
            self.assertEqual(self.client.get(path).status_code, 200)

    def test_url_validation_blocks_private_targets(self):
        self.assertEqual(normalize_url("example.com"), "https://example.com")
        self.assertTrue(is_valid_url("https://example.com"))
        self.assertFalse(is_valid_url("http://127.0.0.1/admin"))
        self.assertFalse(is_valid_url("http://localhost/admin"))
        self.assertFalse(is_valid_url("file:///etc/passwd"))

    @patch("feature_extraction.fetch_website_analysis")
    def test_analyze_renders_a_report(self, fetch):
        fetch.return_value = ("Welcome to this example website", {
            "has_login_form": 0,
            "has_password_field": 0,
            "has_suspicious_html": 0,
            "external_resources_count": 0,
            "form_count": 0,
            "iframe_count": 0,
            "favicon_same_domain": 1,
            "has_meta_redirect": 0,
            "has_statusbar_customization": 0,
            "has_popup_window": 0,
        })
        response = self.client.post("/analyze", data={"url": "https://example.com"})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"URL Signals", response.data)
        self.assertIn(b"https://example.com", response.data)

    def test_scoring_is_deterministic(self):
        suspicious = {
            "has_https": 0,
            "has_ip": 1,
            "suspicious_keywords_count": 3,
            "url_length": 140,
            "has_at_symbol": 1,
            "is_shortener": 0,
            "suspicious_tld": 1,
            "subdomain_count": 4,
            "hostname_length": 60,
            "has_punycode": 0,
            "hyphen_count": 3,
            "numeric_chars_in_domain": 8,
            "has_password_field": 1,
            "has_login_form": 1,
            "has_suspicious_html": 1,
            "has_meta_redirect": 1,
            "has_popup_window": 1,
            "suspicious_content_words": 4,
        }
        first = predict_phishing(suspicious)
        self.assertEqual(first, predict_phishing(suspicious))
        self.assertTrue(all(item["is_phishing"] for item in first.values()))


if __name__ == "__main__":
    unittest.main()
