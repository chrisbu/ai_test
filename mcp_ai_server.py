"""
FastAPI MCP-like server that exposes a minimal HTTP endpoint to execute
Windows `dir` for a given folder path, with simple safety checks and API-key auth.

Run:
  pip install fastapi uvicorn pydantic
  set API_KEY=supersecret   # or use PowerShell: $env:API_KEY="supersecret"
  set ALLOW_BASE=C:/        # base directory allowlist (optional; defaults to current drive)
  python -m uvicorn mcp_ai_server:app --host 0.0.0.0 --port 8000 --reload

Test (curl - windows - json escaped):
  curl -X POST "http://127.0.0.1:8000/dir" -H "Content-Type: application/json" -d "{\"path\": \"K:\", \"flags\": [\"/b\"]}"


Test (PowerShell):
  $body = @{ path = "C:\\Windows"; flags = @("/b") } | ConvertTo-Json
  Invoke-RestMethod -Uri "http://127.0.0.1:8000/dir" -Method POST -ContentType 'application/json' -Body $body -Headers @{ "X-API-Key" = "supersecret" }

Notes:
- We invoke `dir` via `cmd /c` because `dir` is a built-in shell command.
- `shell=False` prevents injection; arguments are passed as a list.
- Paths are constrained to an allowlisted base directory (ALLOW_BASE env var).
- Flags are validated against a whitelist of safe `dir` switches.
"""
from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path
from typing import List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel

import logging

logger = logging.getLogger(__name__)

app = FastAPI(title="MCP Dir Server", version="0.1.0")

# ---------------------------
# Config / Auth helpers
# ---------------------------
API_KEY = os.getenv("API_KEY")
# Default allow-base to the root of the current drive, e.g., "C:\\"
DEFAULT_ALLOW_BASE = str(Path.cwd().anchor or "C:/")
ALLOW_BASE = os.getenv("ALLOW_BASE", DEFAULT_ALLOW_BASE)
ALLOW_BASE_PATH = Path(ALLOW_BASE).resolve()

SAFE_DIR_FLAGS = {
    "/b",  # bare format
    "/a",  # show all files (including hidden/system)
    "/ad",  # only directories
    "/a-d",  # only files
    "/o",  # sort by name (requires modifier; see below)
    "/on",  # sort by name
    "/oe",  # sort by extension
    "/od",  # sort by date
    "/os",  # sort by size
    "/s",  # recurse subdirectories
}


def require_api_key(x_api_key: Optional[str] = Header(default=None)):
    """Simple header-based API key auth. Set API_KEY env var to enable.
    If API_KEY is unset, auth is disabled (for local dev).
    """
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")


# ---------------------------
# Models
# ---------------------------
class DirRequest(BaseModel):
    path: str
    flags: Optional[List[str]] = None


class DirResponse(BaseModel):
    ok: bool
    returncode: int
    command: List[str]
    cwd: str
    stdout: str
    stderr: str
    resolved_path: str


# ---------------------------
# Utilities
# ---------------------------

def resolve_and_validate_path(user_path: str) -> Path:
    # Expand environment variables and user home
    logger.info(f"Resolving path: {user_path}")
    expanded = os.path.expandvars(os.path.expanduser(user_path))
    p = Path(expanded).resolve()
    try:
        p.relative_to(ALLOW_BASE_PATH)
    except ValueError:
        logger.error(f"Path '{p}' is outside allowed base '{ALLOW_BASE_PATH}'")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Path '{p}' is outside allowed base '{ALLOW_BASE_PATH}'."
        )
    if not p.exists():
        logger.error(f"Path not found: {p}")
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Path not found: {p}")
    if not p.is_dir():
        logger.error(f"Not a directory: {p}")
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Not a directory: {p}")
    return p


def build_dir_command(path: Path, flags: Optional[List[str]]) -> List[str]:
    # Validate flags against whitelist
    safe_flags: List[str] = []
    for f in (flags or ["/b"]):
        f = f.strip()
        if f.lower() in SAFE_DIR_FLAGS:
            safe_flags.append(f)
        else:
            logger.error(f"Unsupported flag: {f}")
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Unsupported flag: {f}")

    # `dir` is a shell builtin; call via cmd /c without using shell=True
    # Do NOT quote the path here; pass it as its own arg to avoid injection.

    cmd = ["cmd", "/c", "dir", *safe_flags, str(path)]
    return cmd


# ---------------------------
# Routes
# ---------------------------
@app.get("/health")
def health():
    return {"status": "ok", "allow_base": str(ALLOW_BASE_PATH)}


@app.post("/dir", response_model=DirResponse)
def run_dir(req: DirRequest, _=Depends(require_api_key)):
    target = resolve_and_validate_path(req.path)
    cmd = build_dir_command(target, req.flags)

    # Run the command
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        errors="replace",  # avoid UnicodeDecodeError on non-UTF8 output
        cwd=str(target),
        shell=False,
    )

    return DirResponse(
        ok=proc.returncode == 0,
        returncode=proc.returncode,
        command=cmd,
        cwd=str(target),
        stdout=proc.stdout,
        stderr=proc.stderr,
        resolved_path=str(target),
    )


# Optional: Root info
@app.get("/")
def root():
    return {
        "name": app.title,
        "version": app.version,
        "endpoints": ["GET /health", "POST /dir"],
        "allow_base": str(ALLOW_BASE_PATH),
        "auth": "Set API_KEY env var and send X-API-Key header to require auth.",
    }
