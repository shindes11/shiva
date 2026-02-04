from collections import deque
from threading import RLock
from typing import Deque, Dict, List, Optional, Tuple

# Simple in-memory store for per-user chat context.
# Keys are user_id (str or None), values are deques of (question, answer).
_store: Dict[Optional[str], Deque[Tuple[str, str]]] = {}
_lock = RLock()
_DEFAULT_MAXLEN = 10
_DEFAULT_SNIPPET_CHARS = 800


def add_context(user_id: Optional[str], question: str, answer: str, maxlen: int = _DEFAULT_MAXLEN) -> None:
    with _lock:
        if user_id not in _store:
            _store[user_id] = deque(maxlen=maxlen)
        _store[user_id].appendleft((str(question), str(answer)))


def get_recent_context(user_id: Optional[str], limit: int = 2) -> List[Dict[str, str]]:
    with _lock:
        if user_id not in _store:
            return []
        recent = list(_store[user_id])[: max(0, limit)]
        return [{"question": q, "answer": a} for q, a in recent]


def get_last_answer(user_id: Optional[str]) -> Optional[str]:
    with _lock:
        if user_id not in _store or not _store[user_id]:
            return None
        _, answer = _store[user_id][0]
        return answer


def get_last_pair_snippet(user_id: Optional[str], max_chars: int = _DEFAULT_SNIPPET_CHARS) -> Optional[Dict[str, str]]:
    with _lock:
        if user_id not in _store or not _store[user_id]:
            return None
        question, answer = _store[user_id][0]
        if answer and len(answer) > max_chars:
            answer_snippet = answer[: max_chars] + "..."
        else:
            answer_snippet = answer
        return {"question": question, "answer_snippet": answer_snippet}






