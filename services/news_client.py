from __future__ import annotations

import os
import time
from typing import List, Dict, Any

import httpx
from dotenv import load_dotenv

load_dotenv()


class NewsClient:
    """
    NewsAPI with multi-key rotation and graceful 429 handling.

    Env:
      NEWSAPI_KEYS   (comma-separated list)
      NEWSAPI_KEY    (optional single key; appended to the list)
    """

    def __init__(self) -> None:
        keys_env = os.getenv("NEWSAPI_KEYS", "").strip()
        single = os.getenv("NEWSAPI_KEY", "").strip()
        keys = [k.strip() for k in keys_env.split(",") if k.strip()]
        if single:
            keys.append(single)
        # unique preserve order
        self.keys: List[str] = list(dict.fromkeys(keys))
        self.base = "https://newsapi.org/v2/everything"
        self._client = httpx.Client(timeout=12)

    def search(self, query: str, since_iso: str, language: str = "en", max_pages: int = 1) -> List[Dict[str, Any]]:
        if not self.keys:
            return []
        results: List[Dict[str, Any]] = []
        key_index = 0
        page = 1

        while page <= max_pages:
            tried = 0
            while tried < len(self.keys):
                key = self.keys[key_index % len(self.keys)]
                key_index += 1
                tried += 1
                try:
                    params = {
                        "q": query,
                        "from": since_iso,
                        "sortBy": "publishedAt",
                        "language": language,
                        "pageSize": 100,
                        "page": page,
                    }
                    r = self._client.get(self.base, params=params, headers={"Authorization": f"Bearer {key}"})
                    if r.status_code == 429:
                        time.sleep(0.35)
                        continue
                    r.raise_for_status()
                    data = r.json()
                    results.extend(data.get("articles", []))
                    break
                except httpx.HTTPStatusError as e:
                    if e.response is not None and e.response.status_code in (500, 502, 503, 504):
                        time.sleep(0.25)
                        continue
                    break
                except Exception:
                    time.sleep(0.15)
                    continue
            page += 1

        # Deduplicate by URL or title
        seen = set()
        out: List[Dict[str, Any]] = []
        for a in results:
            k = a.get("url") or a.get("title")
            if not k or k in seen:
                continue
            seen.add(k)
            out.append(a)
        return out
