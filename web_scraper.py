"""Small, bounded webpage fetcher used by the phishing risk analyzer."""

import logging
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from utils import is_safe_public_url


logger = logging.getLogger(__name__)
MAX_RESPONSE_BYTES = 1_000_000
MAX_REDIRECTS = 3
USER_AGENT = "PhishGuard/1.0 (+website risk analysis)"


def _download_html(url, timeout=8):
    current_url = url
    with requests.Session() as session:
        for _ in range(MAX_REDIRECTS + 1):
            if not is_safe_public_url(current_url):
                raise ValueError("URL does not resolve to a public website")
            response = session.get(
                current_url,
                headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"},
                timeout=(3, timeout),
                allow_redirects=False,
                stream=True,
            )
            if response.is_redirect or response.is_permanent_redirect:
                location = response.headers.get("Location")
                response.close()
                if not location:
                    raise ValueError("Redirect did not include a destination")
                current_url = urljoin(current_url, location)
                continue
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "").lower()
            if "html" not in content_type and "text/plain" not in content_type:
                response.close()
                raise ValueError("Destination is not an HTML page")
            chunks = []
            size = 0
            for chunk in response.iter_content(16_384):
                size += len(chunk)
                if size > MAX_RESPONSE_BYTES:
                    break
                chunks.append(chunk)
            encoding = response.encoding or "utf-8"
            response.close()
            return b"".join(chunks).decode(encoding, errors="replace"), current_url
    raise ValueError("Too many redirects")


def fetch_website_analysis(url, timeout=8):
    features = {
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
    }
    try:
        html, final_url = _download_html(url, timeout=timeout)
        soup = BeautifulSoup(html, "html.parser")
        domain = urlparse(final_url).hostname or ""
        forms = soup.find_all("form")
        features["form_count"] = len(forms)
        for form in forms:
            input_types = {item.get("type", "text").lower() for item in form.find_all("input")}
            if "password" in input_types:
                features["has_password_field"] = 1
                if input_types.intersection({"text", "email", "tel"}):
                    features["has_login_form"] = 1

        features["iframe_count"] = len(soup.find_all("iframe"))
        for tag in soup.find_all(["script", "img", "link"]):
            source = tag.get("src") or tag.get("href") or ""
            source_host = urlparse(source).hostname
            if source_host and source_host != domain:
                features["external_resources_count"] += 1

        if soup.find("meta", attrs={"http-equiv": lambda value: value and value.lower() == "refresh"}):
            features["has_meta_redirect"] = 1

        favicon = soup.find("link", rel=lambda value: value and "icon" in value)
        if favicon:
            favicon_host = urlparse(favicon.get("href", "")).hostname
            if favicon_host and favicon_host != domain:
                features["favicon_same_domain"] = 0

        script_text = " ".join(script.get_text(" ", strip=True) for script in soup.find_all("script")).lower()
        features["has_statusbar_customization"] = int("window.status" in script_text)
        features["has_popup_window"] = int("window.open" in script_text)
        suspicious_script_tokens = ("eval(", "unescape(", "document.location", "window.location")
        features["has_suspicious_html"] = int(any(token in script_text for token in suspicious_script_tokens))

        for element in soup(["script", "style", "noscript"]):
            element.decompose()
        text = soup.get_text(" ", strip=True)
        return text, features
    except Exception as exc:
        logger.info("Page content was unavailable for %s: %s", url, exc)
        return "", features


def get_website_text_content(url, timeout=8):
    return fetch_website_analysis(url, timeout=timeout)[0] or None


def extract_html_features(url, timeout=8):
    return fetch_website_analysis(url, timeout=timeout)[1]
