import re
import math
from collections import Counter
from urllib.parse import urlparse

SUSPICIOUS_WORDS = [
    "login", "verify", "secure", "account", "update",
    "bank", "confirm", "password", "signin", "paypal",
    "free", "bonus", "wallet", "support", "billing"
]


def _entropy(s: str) -> float:
    """Calculate Shannon entropy of a string."""
    if not s:
        return 0.0

    counts = Counter(s)
    length = len(s)

    return -sum(
        (count / length) * math.log2(count / length)
        for count in counts.values()
    )


def extract_features(url: str) -> dict:
    """Extract numerical features from a URL."""

    url = str(url).strip()

    parsed = urlparse(
        url if "://" in url else "http://" + url
    )

    host = (parsed.hostname or "").lower()
    path = parsed.path
    query = parsed.query

    parts = host.split(".")
    low = url.lower()
    n = max(len(url), 1)

    digit_count = sum(c.isdigit() for c in url)

    return {
        "url_length": len(url),
        "host_length": len(host),
        "path_length": len(path),
        "query_length": len(query),

        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_underscores": url.count("_"),
        "num_slashes": url.count("/"),

        "num_digits": digit_count,
        "digit_ratio": digit_count / n,

        "num_special": len(re.findall(r"[^A-Za-z0-9]", url)),
        "num_at": url.count("@"),
        "num_question": url.count("?"),
        "num_equals": url.count("="),
        "num_ampersand": url.count("&"),

        "num_subdomains": max(len(parts) - 2, 0),
        "tld_length": len(parts[-1]) if parts else 0,

        "has_ip": int(bool(
            re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host)
        )),

        "is_https": int(parsed.scheme.lower() == "https"),

        "suspicious_word_count": sum(
            word in low for word in SUSPICIOUS_WORDS
        ),

        "host_entropy": _entropy(host),
        "url_entropy": _entropy(url),

        "has_double_slash_in_path": int("//" in path),
        "host_has_hyphen": int("-" in host)
    }