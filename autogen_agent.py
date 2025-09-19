"""
Autogen v0.7.x + FastAPI MCP demo: every 5 minutes, orchestrates:
  1) list first-level subfolders under the root via MCP,
  2) for each subfolder, list its files, and
  3) call an LLM-backed tool to describe what that folder is typically for.

Requires:
  pip install "autogen-agentchat>=0.7" "autogen-ext[openai]>=0.7" requests schedule pydantic

Environment:
  set OPENAI_API_KEY=...
  set MCP_BASE_URL=http://127.0.0.1:8000
  set MCP_API_KEY=supersecret
  set ROOT_PATH=K:\\projects\\ai_test\\   # or your chosen root

Run:
  python main.py
"""
from __future__ import annotations

import asyncio
import os
import time
import json
import logging
from typing import List

import requests
import schedule
from pydantic import BaseModel

from autogen_core.tools import FunctionTool
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.models import SystemMessage, UserMessage

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------
# Config
# ---------------------------
MCP_BASE_URL = os.getenv("MCP_BASE_URL", "http://127.0.0.1:8000")
MCP_API_KEY = os.getenv("MCP_API_KEY")
ROOT_PATH = os.getenv("ROOT_PATH", r"K:\\projects\\ai_test\\")

MODEL = os.getenv("AUTOGEN_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Custom logging client
class LoggingOpenAIChatClient(OpenAIChatCompletionClient):
    async def create(self, *args, **kwargs):
        logger.info("=== OpenAI Request ===\n%s", json.dumps(kwargs, indent=2, default=str))
        response = await super().create(*args, **kwargs)
        logger.info("=== OpenAI Response ===\n%s", response)
        return response

model_client = LoggingOpenAIChatClient(model=MODEL, api_key=OPENAI_API_KEY)

# ---------------------------
# MCP client helpers
# ---------------------------
class DirResult(BaseModel):
    ok: bool
    returncode: int
    stdout: str
    stderr: str
    resolved_path: str

def mcp_dir(path: str, flags: List[str]) -> DirResult:
    url = f"{MCP_BASE_URL}/dir"
    logger.info(f"Making MCP request: MCP dir: {url} | path={path} | flags={flags}")
    headers = {"Content-Type": "application/json"}
    if MCP_API_KEY:
        headers["X-API-Key"] = MCP_API_KEY
    resp = requests.post(url, json={"path": path, "flags": flags}, headers=headers, timeout=30)
    logger.info(f"MCP dir response for {path}: {resp.status_code} {resp.reason}\n{resp.text}")
    resp.raise_for_status()
    return DirResult(**resp.json())

def list_subfolders(path: str) -> List[str]:
    logger.info(f"Listing subfolders for {path}")
    res = mcp_dir(path, ["/ad", "/b"])
    if not res.ok or res.returncode != 0:
        raise RuntimeError(f"dir failed for {path}: {res.stderr}")
    return [line.strip() for line in res.stdout.splitlines() if line.strip() not in (".", "..")]

def list_files(path: str) -> List[str]:
    logger.info(f"Listing files for {path}")
    res = mcp_dir(path, ["/a-d", "/b"])
    if not res.ok or res.returncode != 0:
        raise RuntimeError(f"dir failed for {path}: {res.stderr}")
    return [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]

# ---------------------------
# LLM-backed helper (not FunctionTool)
# ---------------------------
async def describe_folder(path: str, files: List[str]) -> str:
    sys_msg = (
        "You are a precise system that explains what common project folders are for. "
        "Be concise (<= 2 sentences). If the folder name is a well-known convention, explain that convention."
    )
    user_msg = (
        f"Folder: {path}\n"
        f"Files (sample): {', '.join(files[:50]) if files else '(none)'}\n"
        "What is this folder typically for?"
    )

    # In autogen_ext 0.7, pass role/content dicts directly in list
    resp = await model_client.create(
        messages=[
            SystemMessage(content=sys_msg),
            UserMessage(content=user_msg, source="user"),
        ]
    )

    logger.info(f"describe_folder response for {path}: {resp.content}")
    return resp.content

# ---------------------------
# Deterministic controller loop
# ---------------------------
async def run_job() -> None:
    subfolders = list_subfolders(ROOT_PATH)

    results = {
        "root": ROOT_PATH,
        "subfolders": subfolders,
        "descriptions": {},
    }

    for name in subfolders:
        full = os.path.join(ROOT_PATH, name)
        try:
            files = list_files(full)
        except Exception as e:
            logger.warning(f"list_files error for {full}: {e}")
            files = []

        desc = await describe_folder(full, files)
        results["descriptions"][full] = desc

    logger.info("==== MCP DIR CRAWL RESULT ====")
    logger.info(json.dumps(results, indent=2))

# ---------------------------
# Scheduler loop
# ---------------------------
if __name__ == "__main__":
    print(f"[MCP] base={MCP_BASE_URL} | root={ROOT_PATH} | model={MODEL}")
    asyncio.run(run_job())
    schedule.every(5).minutes.do(lambda: asyncio.run(run_job()))
    while True:
        schedule.run_pending()
        time.sleep(1)
