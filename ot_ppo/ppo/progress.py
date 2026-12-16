"""Zero-dependency live progress bar, ETA estimator, and status/log writer for training & precompute.

Adapts cleanly to:
- Interactive terminals (PowerShell / bash TTY): smooth in-place `\\r` progress bar.
- Non-TTY environments (Kaggle notebooks, piped/redirected logs): throttled single-line updates.
- Concurrent monitoring: writes `<log_dir>/live_status.json` (atomic JSON) and `<log_dir>/progress.log`.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any


def suppress_noisy_warnings() -> None:
    """Silence harmless sklearn unpickle version warnings that otherwise flood worker startup logs."""
    try:
        from sklearn.exceptions import InconsistentVersionWarning
        warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
    except Exception:
        pass
    warnings.filterwarnings("ignore", message="Trying to unpickle estimator .* from version .*")


def format_duration(seconds: float) -> str:
    """Format seconds into compact human-readable form (e.g. 12.3s, 4m18s, 1h25m)."""
    if seconds is None or seconds < 0 or seconds != seconds:
        return "--"
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    s_int = int(round(seconds))
    m, s = divmod(s_int, 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


class ProgressBar:
    """Lightweight ASCII progress bar with live elapsed time, rate, and ETA."""

    def __init__(
        self,
        total: int,
        prefix: str = "",
        *,
        unit: str = "ep",
        width: int = 22,
        non_tty_every_sec: float = 2.0,
        stream=None,
    ):
        self.total = max(1, int(total))
        self.prefix = prefix
        self.unit = unit
        self.width = int(width)
        self.non_tty_every_sec = float(non_tty_every_sec)
        self.stream = sys.stdout if stream is None else stream
        self.is_tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self.done = 0
        self.t0 = time.perf_counter()
        self._last_print = 0.0
        self._last_len = 0
        self._closed = False
        # Immediately show 0/total so user sees the stage has started
        self._render(suffix="starting...", force=True)

    def _build_line(self, suffix: str = "") -> str:
        frac = min(1.0, max(0.0, self.done / self.total))
        filled = int(round(self.width * frac))
        bar = "#" * filled + "-" * (self.width - filled)
        elapsed = time.perf_counter() - self.t0
        if self.done > 0:
            rate = self.done / max(elapsed, 1e-6)
            eta = (self.total - self.done) / max(rate, 1e-6)
            rate_str = f"{rate:.2f} {self.unit}/s" if rate >= 0.1 else f"{elapsed / self.done:.1f}s/{self.unit}"
            timing = f"{format_duration(elapsed)} | ETA {format_duration(eta)} | {rate_str}"
        else:
            timing = f"{format_duration(elapsed)} | ETA --"
        pct = 100.0 * frac
        head = f"{self.prefix} " if self.prefix else ""
        tail = f" | {suffix}" if suffix else ""
        return f"{head}[{bar}] {self.done}/{self.total} ({pct:5.1f}%) | {timing}{tail}"

    def _render(self, suffix: str = "", *, force: bool = False) -> None:
        now = time.perf_counter()
        if not force:
            if self.is_tty:
                if now - self._last_print < 0.08 and self.done < self.total:
                    return
            else:
                if now - self._last_print < self.non_tty_every_sec and self.done < self.total:
                    return
        line = self._build_line(suffix)
        self._last_print = now
        if self.is_tty:
            pad = max(0, self._last_len - len(line))
            self.stream.write("\r" + line + (" " * pad))
            self.stream.flush()
            self._last_len = len(line)
        else:
            self.stream.write(line + "\n")
            self.stream.flush()

    def update(self, n: int = 1, suffix: str = "") -> None:
        if self._closed:
            return
        self.done = min(self.total, self.done + int(n))
        self._render(suffix=suffix, force=(self.done >= self.total))

    def set(self, done: int, suffix: str = "") -> None:
        if self._closed:
            return
        self.done = min(self.total, max(0, int(done)))
        self._render(suffix=suffix, force=(self.done >= self.total))

    def close(self, final_line: str | None = None) -> None:
        if self._closed:
            return
        self._closed = True
        if self.is_tty:
            if final_line is not None:
                pad = max(0, self._last_len - len(final_line))
                self.stream.write("\r" + final_line + (" " * pad) + "\n")
            else:
                self.stream.write("\n")
            self.stream.flush()
        elif final_line is not None:
            self.stream.write(final_line + "\n")
            self.stream.flush()


class LiveLogger:
    """Writes human-readable progress to stdout + `progress.log` and machine-readable `live_status.json`."""

    def __init__(self, log_dir: Path, meta: dict[str, Any] | None = None):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / "progress.log"
        self.status_path = self.log_dir / "live_status.json"
        self.meta = dict(meta or {})
        self._last_status_write = 0.0

    def emit(self, msg: str, *, also_stdout: bool = True) -> None:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        if also_stdout:
            print(line, flush=True)
        try:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(f"[{ts}] {msg}\n")
        except OSError:
            pass

    def status(self, payload: dict[str, Any], *, min_interval_sec: float = 0.0) -> None:
        now = time.perf_counter()
        if min_interval_sec > 0.0 and (now - self._last_status_write) < min_interval_sec:
            return
        self._last_status_write = now
        body = {
            **self.meta,
            **payload,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        tmp = self.status_path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(body, indent=2), encoding="utf-8")
            tmp.replace(self.status_path)
        except OSError:
            pass
