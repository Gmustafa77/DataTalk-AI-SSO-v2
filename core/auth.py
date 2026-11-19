"""Authentication primitives for the DataTalk.AI login gate. No Streamlit imports.

Kept free of Streamlit on purpose (``core.runtime`` is the only ``core`` module that imports it):
the Streamlit wiring lives in ``components/login_page.py``.

What is here
------------
* ``hash_password`` / ``verify_password`` — salted ``scrypt`` (standard library, no extra dependency).
  The stored format is self-describing (``scrypt$N$r$p$salt$hash``) so the cost can be raised later
  without invalidating existing hashes. Verification is constant-time, and an unknown user costs the
  same work as a wrong password so response time does not reveal which usernames exist.
* ``parse_users`` — validates the ``[login.users.*]`` secrets table at start-up (fail closed).
* ``LoginThrottle`` — process-wide failed-attempt counter with a growing lockout. It is keyed by
  username (unknown names included) so the error behaviour is identical for real and invented users.
* ``session_status`` — idle and absolute session timeout rules.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import shutil
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Literal

SCRYPT_N = 2 ** 15          # 32 MiB of memory per hash; raise when your host allows it
SCRYPT_R = 8
SCRYPT_P = 1
SALT_BYTES = 16
KEY_BYTES = 32
_MAXMEM = 256 * 1024 * 1024  # OpenSSL's default limit (32 MiB) is below what N=2**15 needs
MIN_PASSWORD_LENGTH = 12
MAX_PASSWORD_LENGTH = 256    # bounds the work an attacker can force per attempt
_PREFIX = "scrypt"


# ── passwords ──────────────────────────────────────────────────────────────────
def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"), validate=True)


def _derive(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=KEY_BYTES, maxmem=_MAXMEM)


def password_problems(password: str) -> list[str]:
    """Reasons a new password is rejected (empty list = acceptable)."""
    problems = []
    if len(password) < MIN_PASSWORD_LENGTH:
        problems.append(f"use at least {MIN_PASSWORD_LENGTH} characters")
    if len(password) > MAX_PASSWORD_LENGTH:
        problems.append(f"use at most {MAX_PASSWORD_LENGTH} characters")
    if password and len(set(password)) < 5:
        problems.append("use more than a few distinct characters")
    return problems


def hash_password(password: str) -> str:
    """Salted scrypt hash in the ``scrypt$N$r$p$salt$hash`` format."""
    salt = secrets.token_bytes(SALT_BYTES)
    key = _derive(password, salt, SCRYPT_N, SCRYPT_R, SCRYPT_P)
    return f"{_PREFIX}${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${_b64(salt)}${_b64(key)}"


def _parse_hash(stored: str) -> tuple[int, int, int, bytes, bytes]:
    parts = str(stored).strip().split("$")
    if len(parts) != 6 or parts[0] != _PREFIX:
        raise ValueError("password_hash must look like scrypt$N$r$p$salt$hash")
    n, r, p = (int(x) for x in parts[1:4])
    if n < 2 ** 14 or n & (n - 1) or r < 1 or p < 1 or n > 2 ** 20:
        raise ValueError("password_hash has unsupported scrypt parameters")
    salt, key = _unb64(parts[4]), _unb64(parts[5])
    if len(salt) < 8 or len(key) < 16:
        raise ValueError("password_hash salt or key is too short")
    return n, r, p, salt, key


# Verified against when the username does not exist, so both cases cost one scrypt run.
_DUMMY = (SCRYPT_N, SCRYPT_R, SCRYPT_P, b"\x00" * SALT_BYTES, b"\x00" * KEY_BYTES)


def verify_password(password: str, stored: str | None) -> bool:
    """Constant-time check. ``stored=None`` (unknown user) still performs the hashing work."""
    if not isinstance(password, str) or not password or len(password) > MAX_PASSWORD_LENGTH:
        return False
    try:
        n, r, p, salt, key = _parse_hash(stored) if stored else _DUMMY
    except (ValueError, TypeError):
        n, r, p, salt, key = _DUMMY
        stored = None
    try:
        candidate = _derive(password, salt, n, r, p)
    except (ValueError, MemoryError):
        return False
    return hmac.compare_digest(candidate, key) and stored is not None


# ── users ──────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class UserRecord:
    username: str
    name: str
    password_hash: str = ""
    role: str = ""


def normalise_username(value: str) -> str:
    return " ".join(str(value or "").split()).lower()


def parse_users(raw: Mapping[str, Any] | None) -> dict[str, UserRecord]:
    """Validate the ``[login.users.<username>]`` tables. Raises ``ValueError`` naming the user only."""
    users: dict[str, UserRecord] = {}
    for username, entry in (raw or {}).items():
        key = normalise_username(username)
        if not key or len(key) > 64:
            raise ValueError("a username is empty or longer than 64 characters")
        if key in users:
            raise ValueError(f"duplicate username '{key}' (usernames are case-insensitive)")
        if not isinstance(entry, Mapping):
            raise ValueError(f"user '{key}' must be a table with name and password_hash")
        try:
            _parse_hash(str(entry.get("password_hash", "")))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"user '{key}': {exc}") from None
        users[key] = UserRecord(username=key, name=str(entry.get("name") or username).strip()[:80],
                                password_hash=str(entry["password_hash"]).strip(),
                                role=str(entry.get("role") or "").strip()[:32])
    return users


USERNAME_PATTERN = re.compile(r"[a-z0-9._@\-]{1,64}")   # what a new username may contain (after lower-casing)


def clean_display_name(text: str) -> str:
    """Drop characters that would need escaping inside the single-quoted .env value; max 80 characters."""
    return re.sub(r"[\\'\"\r\n\t]", "", str(text or "")).strip()[:80]


# ── persisting users to .env ───────────────────────────────────────────────────
_ENV_LINE = re.compile(r"^[ \t]*LOGIN_USERS[ \t]*=[^\r\n]*", re.M)
_env_lock = threading.Lock()


def save_user_to_env(path: str | Path, username: str, entry: Mapping[str, Any]) -> None:
    """Add or replace ``username`` in the ``LOGIN_USERS`` JSON line of the ``.env`` file at ``path``.

    Same result as ``scripts/hash_password.py --env-file``: every other line, other users and the file's
    line endings stay exactly as they are. The change is serialised with a lock and written to a temporary
    file that then replaces the original, so a crash or two simultaneous sign-ups cannot corrupt ``.env``.
    Raises ``ValueError`` if the existing ``LOGIN_USERS`` line is not a JSON object and ``OSError`` if the
    file cannot be read or written.
    """
    path = Path(path)
    with _env_lock:
        text = ""
        if path.exists():
            with path.open("r", encoding="utf-8", newline="") as fh:  # newline="" keeps CRLF files unchanged
                text = fh.read()
        users: dict[str, Any] = {}
        match = _ENV_LINE.search(text)
        if match:
            raw = match.group(0).split("=", 1)[1].strip()
            if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"":
                raw = raw[1:-1]
            try:
                users = json.loads(raw) if raw else {}
            except ValueError:
                raise ValueError("the existing LOGIN_USERS line is not valid JSON") from None
            if not isinstance(users, dict):
                raise ValueError("the existing LOGIN_USERS value is not a JSON object")
        users[username] = dict(entry)
        line = "LOGIN_USERS='" + json.dumps(users, separators=(",", ":")) + "'"
        if match:
            text = text[:match.start()] + line + text[match.end():]
        else:
            newline = "\r\n" if "\r\n" in text else "\n"
            text = text + ("" if not text or text.endswith(("\n", "\r")) else newline) + line + newline
        tmp = path.with_name(path.name + ".tmp")
        try:
            with tmp.open("w", encoding="utf-8", newline="") as fh:
                fh.write(text)
            if path.exists():
                shutil.copymode(path, tmp)  # keep restrictive permissions if the file had them
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)


# ── throttling ─────────────────────────────────────────────────────────────────
class LoginThrottle:
    """Failed-attempt counter shared by every session in the process (thread-safe).

    After ``max_attempts`` consecutive failures a key is locked for ``lockout_seconds``; each further
    lockout doubles the time (up to 8x). A success resets the key. Memory is bounded by ``max_entries``.
    """

    def __init__(self, max_attempts: int = 5, lockout_seconds: int = 900, max_entries: int = 1000) -> None:
        self.max_attempts = max(1, int(max_attempts))
        self.lockout_seconds = max(1, int(lockout_seconds))
        self.max_entries = max(10, int(max_entries))
        self._state: dict[str, dict[str, float]] = {}
        self._lock = threading.Lock()

    def locked_for(self, key: str, now: float) -> int:
        """Seconds still locked (0 = free to try)."""
        with self._lock:
            entry = self._state.get(key)
            return max(0, int(entry["until"] - now + 0.999)) if entry else 0

    def fail(self, key: str, now: float) -> int:
        """Record a failure. Returns the lockout seconds if this failure triggered one, else 0."""
        with self._lock:
            entry = self._state.setdefault(key, {"fails": 0.0, "locks": 0.0, "until": 0.0})
            if entry["until"] > now:
                return int(entry["until"] - now)
            entry["fails"] += 1
            triggered = 0
            if entry["fails"] >= self.max_attempts:
                triggered = self.lockout_seconds * min(2 ** int(entry["locks"]), 8)
                entry.update(fails=0.0, locks=entry["locks"] + 1, until=now + triggered)
            self._prune(now)
            return triggered

    def reset(self, key: str) -> None:
        with self._lock:
            self._state.pop(key, None)

    def _prune(self, now: float) -> None:
        if len(self._state) <= self.max_entries:
            return
        for k in [k for k, v in self._state.items() if v["until"] <= now and v["fails"] == 0][: len(self._state)]:
            self._state.pop(k, None)
        while len(self._state) > self.max_entries:
            self._state.pop(next(iter(self._state)))


# ── sessions ───────────────────────────────────────────────────────────────────
SessionStatus = Literal["ok", "idle", "expired"]


def session_status(record: Mapping[str, Any], now: float, idle_seconds: int, max_seconds: int) -> SessionStatus:
    """``idle`` after ``idle_seconds`` without activity, ``expired`` after ``max_seconds`` in total."""
    try:
        login_at, last_seen = float(record["login_at"]), float(record["last_seen"])
    except (KeyError, TypeError, ValueError):
        return "expired"
    if max_seconds and now - login_at > max_seconds:
        return "expired"
    if idle_seconds and now - last_seen > idle_seconds:
        return "idle"
    return "ok"


# ── audit trail ────────────────────────────────────────────────────────────────
# Who asked what, and when. Written to the ``datatalk.audit`` logger as one JSON object per line, so it
# can be routed to its own file or log sink. Kept free of Streamlit: ``components/login_page.py``
# registers a function that tells this module who the current user is.
_audit_log = logging.getLogger("datatalk.audit")
_user_provider: Callable[[], str] | None = None


def set_user_provider(provider: Callable[[], str] | None) -> None:
    """Register a zero-argument function returning the signed-in username (or ``""``)."""
    global _user_provider
    _user_provider = provider


def _current_username() -> str:
    try:
        return str(_user_provider() or "") if _user_provider else ""
    except Exception:  # e.g. called from a worker thread without a session
        return ""


# ── permissions ────────────────────────────────────────────────────────────────
# Roles (the optional ``role`` of a login user, lower-case) that may NOT download / export results.
# Empty = everyone who can sign in may export. Example: EXPORT_BLOCKED_ROLES = frozenset({"viewer"})
EXPORT_BLOCKED_ROLES: frozenset[str] = frozenset()
_role_provider: Callable[[], str] | None = None


def set_role_provider(provider: Callable[[], str] | None) -> None:
    """Register a zero-argument function returning the signed-in user's role (or ``""``)."""
    global _role_provider
    _role_provider = provider


def _current_role() -> str:
    try:
        return str(_role_provider() or "").strip().lower() if _role_provider else ""
    except Exception:
        return ""


def export_role_allowed(role: str | None = None) -> bool:
    """Role check only: is the current user's (or the given) role absent from ``EXPORT_BLOCKED_ROLES``?"""
    role = (_current_role() if role is None else str(role or "")).strip().lower()
    return role not in EXPORT_BLOCKED_ROLES


# The download PIN gate (``components/export_gate.py``) registers itself here, so this module stays free of
# Streamlit: ``allowed()`` says whether the session has unlocked downloads, ``notice(key)`` draws the
# "locked" message / PIN form.
_export_allowed: Callable[[], bool] | None = None
_export_notice: Callable[[str | None], None] | None = None


def set_export_gate(allowed: Callable[[], bool] | None = None,
                    notice: Callable[[str | None], None] | None = None) -> None:
    global _export_allowed, _export_notice
    _export_allowed, _export_notice = allowed, notice


def can_export(role: str | None = None) -> bool:
    """May the current user export / download results right now?

    ``True`` only if the role is allowed (see ``EXPORT_BLOCKED_ROLES``) **and** the download PIN gate, when
    installed, is open (PIN entered in this session and not expired). If the gate itself fails, the answer is
    ``False``. An explicit ``role`` checks that role only (the PIN is a property of the current session)."""
    if not export_role_allowed(role):
        return False
    if role is not None or _export_allowed is None:
        return True
    try:
        return bool(_export_allowed())
    except Exception:
        return False


def export_blocked_notice(key: str | None = None, **_ignored: Any) -> None:
    """Show why downloads are unavailable. With a unique ``key`` the PIN form is drawn in place; without
    one only a short pointer is shown (use a key at most once per page run)."""
    if _export_notice is None:
        return
    try:
        _export_notice(key if key is None else str(key))
    except Exception:
        logging.getLogger("datatalk.auth").exception("export notice failed")


def current_username() -> str:
    """Signed-in username, or ``""`` when login is off or there is no session."""
    return _current_username()


def question_fields(text: str) -> dict[str, Any]:
    """Audit fields describing a user question without storing its text.

    Questions about healthcare appeals can contain provider or member details, so only the length, the
    word count and a short SHA-256 prefix (to spot repeats) are recorded."""
    text = str(text or "")
    return {
        "question_chars": len(text),
        "question_words": len(text.split()),
        "question_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
    }


def audit(event: str, **fields: Any) -> None:
    """Record an audit event. Never raises: a logging problem must not break the user's request."""
    try:
        record = {"ts": round(time.time(), 3), "event": str(event), "user": _current_username(), **fields}
        _audit_log.info(json.dumps(record, default=str, separators=(",", ":")))
    except Exception:
        pass


__all__ = ["UserRecord", "LoginThrottle", "hash_password", "verify_password", "password_problems",
           "parse_users", "normalise_username", "session_status", "audit", "question_fields",
           "set_user_provider", "set_role_provider", "can_export", "export_role_allowed", "export_blocked_notice",
           "set_export_gate", "current_username", "EXPORT_BLOCKED_ROLES",
           "save_user_to_env", "clean_display_name", "USERNAME_PATTERN",
           "MIN_PASSWORD_LENGTH", "MAX_PASSWORD_LENGTH"]