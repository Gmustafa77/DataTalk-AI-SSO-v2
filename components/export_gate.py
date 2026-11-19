"""Download PIN gate for DataTalk.AI (Streamlit glue for ``core.auth.can_export``).

Everybody who is signed in can *view* data. Anything that downloads data (CSV export, insight exports, ...)
asks ``core.auth.can_export()`` first, and that answers ``True`` only after the person has entered the
download PIN in this browser session.

Configuration (``.env``)::

    EXPORT_PIN=482913             # the secret PIN, at least 4 characters (6+ recommended)
    EXPORT_UNLOCK_MINUTES=10      # how long one correct PIN keeps downloads open (default 10)
    EXPORT_PIN_REQUIRED=true      # default. false = no PIN needed when EXPORT_PIN is empty (old behaviour)

Behaviour
---------
* **Fails closed.** No PIN configured (or shorter than 4 characters) → downloads are disabled and the page
  says so, unless ``EXPORT_PIN_REQUIRED=false``.
* **Per session, time-limited.** The unlock lives in the browser session only. It ends after the configured
  minutes, on "Lock now", on sign-out, on a timeout or a page reload.
* **Rate-limited.** Wrong PINs are counted per user (or per app when login is off) with the same growing
  lockout as the login (``LOGIN_MAX_ATTEMPTS`` / ``LOGIN_LOCKOUT_MINUTES``). Comparison is constant-time and
  the PIN is never logged. Unlocks, failures and manual locks go to the audit log.
* Where the PIN is asked: in the sidebar (🔐 Downloads, via :func:`render_download_lock`) and wherever a page
  calls ``auth.export_blocked_notice(key="<unique>")``.

Limits: the gate controls the app's own download buttons. It cannot stop someone copying cells or taking
screenshots of data they are allowed to view. The table's built-in "download as CSV" icon is hidden by CSS
while downloads are locked (best effort: it depends on Streamlit's page markup).
"""
from __future__ import annotations

import hmac
import logging
import math
import time
from dataclasses import dataclass
from typing import Any

import streamlit as st

from core import auth as A

log = logging.getLogger("datatalk.auth")

UNLOCK_KEY = "_export_unlock_until"
MIN_PIN_LENGTH = 4
FAILURE_DELAY_SECONDS = 0.8
_warned: list[bool] = []

# Hides the "Download as CSV" icon that Streamlit puts in the hover toolbar of tables while downloads are locked.
_HIDE_TABLE_DOWNLOAD_CSS = (
    "<style>"
    "[data-testid='stDataFrame'] button[aria-label*='ownload' i],[data-testid='stDataFrame'] button[title*='ownload' i],"
    "[data-testid='stElementToolbar'] button[aria-label*='ownload' i],[data-testid='stElementToolbar'] button[title*='ownload' i]"
    "{display:none!important}"
    "</style>")


@dataclass(frozen=True)
class GateConfig:
    pin: str = ""
    required: bool = True
    unlock_seconds: int = 600
    max_attempts: int = 5
    lockout_seconds: int = 900


def load_config(settings: Any = None) -> GateConfig:
    """Read the ``EXPORT_*`` (and login lockout) values from ``core.settings`` / the environment / ``.env``."""
    if settings is None:
        try:
            from core.settings import get_settings
            settings = get_settings()
        except Exception:
            return GateConfig()
    raw = getattr(settings, "export_pin", "")
    pin = raw.get_secret_value() if hasattr(raw, "get_secret_value") else str(raw or "")
    return GateConfig(
        pin=pin.strip(),
        required=bool(getattr(settings, "export_pin_required", True)),
        unlock_seconds=max(60, int(float(getattr(settings, "export_unlock_minutes", 10)) * 60)),
        max_attempts=int(getattr(settings, "login_max_attempts", 5)),
        lockout_seconds=int(float(getattr(settings, "login_lockout_minutes", 15)) * 60),
    )


@st.cache_resource(show_spinner=False)
def _throttle(max_attempts: int, lockout_seconds: int) -> A.LoginThrottle:
    """One wrong-PIN counter per process, shared by every browser session."""
    return A.LoginThrottle(max_attempts, lockout_seconds)


def _unlock_until() -> float:
    try:
        return float(st.session_state.get(UNLOCK_KEY, 0.0))
    except (TypeError, ValueError):
        return 0.0


def status(cfg: GateConfig | None = None) -> str:
    """``open`` (no PIN needed), ``unlocked``, ``locked`` or ``unconfigured`` (no usable PIN: fail closed)."""
    cfg = cfg or load_config()
    if not cfg.pin:
        return "unconfigured" if cfg.required else "open"
    if len(cfg.pin) < MIN_PIN_LENGTH:
        if not _warned:
            _warned.append(True)   # log once per process, not on every page run
            log.warning("EXPORT_PIN is shorter than %d characters: downloads stay disabled", MIN_PIN_LENGTH)
        return "unconfigured"
    return "unlocked" if time.time() < _unlock_until() else "locked"


def downloads_open() -> bool:
    """Gate only (the role check lives in ``core.auth.can_export``)."""
    return status() in {"open", "unlocked"}


def minutes_left() -> int:
    return max(0, math.ceil((_unlock_until() - time.time()) / 60))


def try_unlock(pin: str) -> tuple[bool, str]:
    """Check ``pin``. Returns ``(True, "")`` and opens downloads, or ``(False, message for the user)``."""
    cfg = load_config()
    if status(cfg) == "unconfigured":
        return False, "Downloads are disabled until the administrator sets EXPORT_PIN."
    key = f"pin:{A.current_username() or '-'}"
    throttle = _throttle(cfg.max_attempts, cfg.lockout_seconds)
    now = time.time()
    wait = throttle.locked_for(key, now)
    if wait:
        log.warning("download PIN blocked (locked) user=%s", key[4:68])
        return False, f"Too many wrong PINs. Try again in {math.ceil(wait / 60)} minute(s)."
    if pin and hmac.compare_digest(str(pin).strip().encode("utf-8"), cfg.pin.encode("utf-8")):
        throttle.reset(key)
        st.session_state[UNLOCK_KEY] = now + cfg.unlock_seconds
        log.info("downloads unlocked user=%s for %d min", key[4:68], cfg.unlock_seconds // 60)
        A.audit("export_unlock", minutes=cfg.unlock_seconds // 60)
        return True, ""
    locked = throttle.fail(key, time.time())
    log.warning("download PIN wrong user=%s%s", key[4:68], " (now locked)" if locked else "")
    A.audit("export_unlock_failed", locked=bool(locked))
    time.sleep(FAILURE_DELAY_SECONDS)
    if locked:
        return False, f"Too many wrong PINs. Try again in {math.ceil(locked / 60)} minute(s)."
    return False, "Incorrect PIN."


def lock_now() -> None:
    st.session_state.pop(UNLOCK_KEY, None)
    A.audit("export_lock")
    st.rerun()


# ── UI ─────────────────────────────────────────────────────────────────────────
def render_unlock_form(key: str) -> None:
    """PIN form. ``key`` must be unique within one page run (it becomes the widget keys)."""
    minutes = load_config().unlock_seconds // 60
    with st.form(f"dt_pin_form_{key}", clear_on_submit=True, border=False):
        st.markdown(f"🔒 **Downloads are locked.** Enter the download PIN to unlock them for {minutes} min.")
        pin = st.text_input("Download PIN", type="password", max_chars=64, key=f"dt_pin_{key}",
                            autocomplete="off", placeholder="Enter the secret PIN")
        submitted = st.form_submit_button("🔓 Unlock downloads", type="primary", width="stretch")
    if submitted:
        ok, message = try_unlock(pin)
        if ok:
            st.toast("Downloads unlocked", icon="🔓")
            st.rerun()
        else:
            st.error(message)


def notice(key: str | None = None) -> None:
    """Called by ``core.auth.export_blocked_notice`` when a download is not available."""
    if not A.export_role_allowed():
        st.info("🔒 Your role is not permitted to download data.")
        return
    state = status()
    if state == "unconfigured":
        st.warning("🔒 Downloads are disabled until the administrator sets EXPORT_PIN in .env "
                   f"(at least {MIN_PIN_LENGTH} characters).")
    elif state == "locked":
        if key:
            render_unlock_form(key)
        else:
            st.caption("🔒 Downloads are locked. Enter the download PIN under **🔐 Downloads** in the sidebar "
                       "or on the Data Explorer page.")


def render_download_lock() -> None:
    """Sidebar block: lock status, PIN form, "Lock now". Call it once per run inside ``with st.sidebar``."""
    state = status()
    if state == "open":
        return
    st.markdown("### 🔐 Downloads")
    if not A.export_role_allowed():
        st.caption("🔒 Your role is not permitted to download data.")
    elif state == "unconfigured":
        st.caption("🔒 Disabled: the administrator has not set EXPORT_PIN.")
    elif state == "unlocked":
        st.caption(f"🔓 Unlocked · {minutes_left()} min left")
        if st.button("🔒 Lock now", key="dt_lock_now", width="stretch"):
            lock_now()
    else:
        st.caption("You can view data freely. A PIN is needed to download it.")
        render_unlock_form("sidebar")
    if not A.can_export():
        st.markdown(_HIDE_TABLE_DOWNLOAD_CSS, unsafe_allow_html=True)


def install() -> None:
    """Make ``core.auth.can_export`` / ``export_blocked_notice`` use this gate."""
    A.set_export_gate(downloads_open, notice)


__all__ = ["install", "render_download_lock", "render_unlock_form", "notice", "status", "try_unlock", "lock_now",
           "downloads_open", "load_config", "GateConfig"]