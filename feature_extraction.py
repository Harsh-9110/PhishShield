"""Extract deterministic URL and page-content signals."""

import re
from urllib.parse import parse_qs, urlparse

from web_scraper import fetch_website_analysis


SUSPICIOUS_KEYWORDS = {
    "secure", "account", "update", "banking", "login", "signin", "verify",
    "confirm", "paypal", "password", "credit", "card", "wallet", "unlock",
}
SUSPICIOUS_TLDS = {
    "tk", "ml", "ga", "cf", "gq", "xyz", "info", "online", "site", "work",
    "top", "bid", "stream", "date", "review", "win", "click", "zip", "mov",
}
URL_SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
}


def extract_features_from_url(url):
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()
    labels = hostname.split(".")
    suffix = labels[-1] if labels else ""
    domain = labels[-2] if len(labels) >= 2 else hostname
    subdomain_count = max(0, len(labels) - 2)

    features = {
        "url_length": len(url),
        "hostname_length": len(hostname),
        "dots_count": url.count("."),
        "subdomain_count": subdomain_count,
        "path_length": len(parsed.path),
        "query_params_count": len(parse_qs(parsed.query)),
        "numeric_chars_in_domain": sum(char.isdigit() for char in hostname),
        "special_chars": sum(char in "@_-+=%" for char in url),
        "has_ip": int(bool(re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", hostname))),
        "suspicious_tld": int(suffix in SUSPICIOUS_TLDS),
        "suspicious_keywords_count": sum(word in domain for word in SUSPICIOUS_KEYWORDS),
        "has_https": int(parsed.scheme == "https"),
        "domain_length": len(domain),
        "has_at_symbol": int("@" in url),
        "has_punycode": int("xn--" in hostname),
        "hyphen_count": hostname.count("-"),
        "is_shortener": int(hostname in URL_SHORTENERS),
    }

    content, html_features = fetch_website_analysis(url)
    features.update(html_features)
    tokens = re.findall(r"[a-z]+", content.lower())
    features.update(
        suspicious_content_words=sum(word in tokens for word in SUSPICIOUS_KEYWORDS),
        content_length=len(content),
        unique_word_ratio=(len(set(tokens)) / len(tokens)) if tokens else 0,
        has_login_words=int(any(word in tokens for word in ("login", "signin", "account", "username"))),
        has_password_words=int(any(word in tokens for word in ("password", "passcode", "credential"))),
    )

    return [list(features.values())], features
