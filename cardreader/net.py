"""Shared HTTP session with retries.

pokemontcg.io returns intermittent 5xx under load, so every call goes through a
session with backoff rather than a bare ``requests.get``.
"""

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from . import config


def make_session(api_key: str = "") -> requests.Session:
    session = requests.Session()

    retry = Retry(
        total=5,
        connect=3,
        read=3,
        status=5,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    session.headers.update({"User-Agent": "pokemon-card-reader/0.1"})
    if api_key:
        session.headers["X-Api-Key"] = api_key

    if config.CA_BUNDLE.exists():
        session.verify = str(config.CA_BUNDLE)

    return session
