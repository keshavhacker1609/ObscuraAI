# ml_engine package

# Windows consoles default to cp1252, which cannot print λ, σ or →.
import sys as _sys
for _s in (_sys.stdout, _sys.stderr):
    try:
        if _s and (_s.encoding or "").lower().replace("-", "") != "utf8":
            _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
