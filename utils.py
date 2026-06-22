"""URL normalization and outbound-request safety helpers."""

import ipaddress
import socket
from urllib.parse import urlsplit, urlunsplit


ALLOWED_PORTS = {None, 80, 443}


def normalize_url(value):
    value = (value or "").strip()
    if value and "://" not in value:
        value = "https://" + value
    return value


def _public_ip(address):
    try:
        return ipaddress.ip_address(address).is_global
    except ValueError:
        return False


def is_valid_url(url):
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return False
        if parsed.username or parsed.password or parsed.port not in ALLOWED_PORTS:
            return False
        hostname = parsed.hostname.rstrip(".").lower()
        if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".local"):
            return False
        try:
            ipaddress.ip_address(hostname)
        except ValueError:
            return "." in hostname
        return _public_ip(hostname)
    except (TypeError, ValueError):
        return False


def is_safe_public_url(url):
    """Validate syntax and ensure every resolved address is public."""
    if not is_valid_url(url):
        return False
    hostname = urlsplit(url).hostname
    try:
        addresses = {item[4][0] for item in socket.getaddrinfo(hostname, None)}
    except socket.gaierror:
        return False
    return bool(addresses) and all(_public_ip(address) for address in addresses)


def sanitize_url(url):
    parsed = urlsplit(normalize_url(url))
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, parsed.query, ""))


def check_url_accessibility(url):
    return is_safe_public_url(url)
