from cachetools import LRUCache, cached
from typing import Any, Dict, List, Optional, Callable
import hashlib
import json


class CacheLayer:
    def __init__(self, max_size: int = 1000, ttl: Optional[int] = None):
        self.max_size = max_size
        self.cache: LRUCache = LRUCache(maxsize=max_size)
        self.hits = 0
        self.misses = 0

    def _make_key(self, context: str, **kwargs) -> str:
        key_data = {
            "context": context,
            **kwargs
        }
        key_str = json.dumps(key_data, sort_keys=True)
        return hashlib.md5(key_str.encode('utf-8')).hexdigest()

    def get(self, context: str, **kwargs) -> Optional[List[str]]:
        key = self._make_key(context, **kwargs)
        result = self.cache.get(key)
        if result is not None:
            self.hits += 1
        else:
            self.misses += 1
        return result

    def set(self, context: str, completions: List[str], **kwargs):
        key = self._make_key(context, **kwargs)
        self.cache[key] = completions

    def get_stats(self) -> Dict[str, Any]:
        total = self.hits + self.misses
        hit_rate = (self.hits / total * 100) if total > 0 else 0
        return {
            "hits": self.hits,
            "misses": self.misses,
            "total_requests": total,
            "hit_rate": round(hit_rate, 2),
            "cache_size": len(self.cache),
            "max_size": self.max_size
        }

    def clear(self):
        self.cache.clear()
        self.hits = 0
        self.misses = 0

    def cached_decorator(self) -> Callable:
        def decorator(func: Callable) -> Callable:
            def wrapper(context: str, **kwargs) -> List[str]:
                cached_result = self.get(context, **kwargs)
                if cached_result is not None:
                    return cached_result
                result = func(context, **kwargs)
                self.set(context, result, **kwargs)
                return result
            return wrapper
        return decorator
