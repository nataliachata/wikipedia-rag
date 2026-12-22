"""Measure logical calls. Parallel search spans may overlap."""
from time import perf_counter
from types import SimpleNamespace
from threading import Lock


class Trace:
    def __init__(self):
        self.origin = perf_counter()
        self.events = []
        self.lock = Lock()

    def wrap(self, stage, fn, kind="search"):
        def call(*args, **kwargs):
            start = perf_counter()
            event = dict(stage=stage, kind=kind, start_ms=round((start-self.origin)*1000, 3))
            with self.lock:
                self.events.append(event)
            try:
                value = fn(*args, **kwargs)
                if kind == "chat":
                    usage = getattr(value, "usage_metadata", None) or {}
                    raw = (getattr(value, "response_metadata", None) or {}).get("token_usage") or {}
                    details = usage.get("input_token_details") or {}
                    cached = (raw.get("prompt_tokens_details") or {}).get("cached_tokens")
                    event.update(cached_tokens=details.get("cache_read", cached),
                                 input_tokens=usage.get("input_tokens", raw.get("prompt_tokens")),
                                 output_tokens=usage.get("output_tokens", raw.get("completion_tokens")),
                                 reported_usd=raw.get("cost"))
                    if stage in ("route", "check"):
                        event["reply"] = value.content
                elif kind == "search":
                    event.update(query=args[0], hits=[label for label, _ in value],
                                 scores=[float(score) for _, score in value])
                    if stage == "article":
                        event["article"] = args[1]
                return value
            except Exception as error:
                event["error"] = type(error).__name__
                raise
            finally:
                event["duration_ms"] = round((perf_counter()-start)*1000, 3)
        return call

    def model(self, stage, model):
        return SimpleNamespace(invoke=self.wrap(stage, model.invoke, "chat"))

    def finish(self):
        chats = [e for e in self.events if e["kind"] == "chat"]
        def total(field):
            return sum(e[field] for e in chats) if all(e.get(field) is not None for e in chats) else None
        return dict(wall_ms=round((perf_counter()-self.origin)*1000, 3),
                    chat_calls=len(chats), input_tokens=total("input_tokens"),
                    output_tokens=total("output_tokens"),
                    embedding_calls=sum(e["kind"] == "embedding" for e in self.events),
                    events=self.events)
