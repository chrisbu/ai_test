"""
Autogen v0.7.x + MCP with AI-orchestrated tool calls (pure Autogen stack)
-----------------------------------------------------------------------
This version keeps **Autogen** in the loop end-to-end while still letting the
**model orchestrate** multiple tool calls (list subfolders → list files → describe).
We implement a standard tool-calling loop using Autogen's OpenAI client and
message classes, so the assistant can call tools repeatedly until it returns
a final answer.

Install:
  pip install "autogen-agentchat>=0.7" "autogen-ext[openai]>=0.7" requests schedule pydantic

Env (PowerShell examples):
  set OPENAI_API_KEY=...
  set MCP_BASE_URL=http://127.0.0.1:8000
  set MCP_API_KEY=supersecret
  set ROOT_PATH=K:\\projects\\ai_test\\
  set AUTOGEN_MODEL=gpt-4o-mini

Run:
  python main.py
"""
from __future__ import annotations

import asyncio
import json
import os
import time
import logging
from typing import List, Dict, Any

import requests
import schedule
from pydantic import BaseModel

# ✅ Autogen imports (v0.7)
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.models import (
    SystemMessage,
    UserMessage,
    AssistantMessage,
    FunctionExecutionResult,
    FunctionExecutionResultMessage,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------
# Config
# ---------------------------
MCP_BASE_URL = os.getenv("MCP_BASE_URL", "http://127.0.0.1:8000")
MCP_API_KEY = os.getenv("MCP_API_KEY")
ROOT_PATH = os.getenv("ROOT_PATH", r"K:\\projects\\ai_test\\")
MODEL = os.getenv("AUTOGEN_MODEL", "gpt-4o-mini")

model_client = OpenAIChatCompletionClient(model=MODEL, api_key=os.getenv("OPENAI_API_KEY"))

# ---------------------------
# MCP helpers
# ---------------------------
class DirResult(BaseModel):
    ok: bool
    returncode: int
    stdout: str
    stderr: str
    resolved_path: str

def mcp_dir(path: str, flags: List[str]) -> DirResult:
    url = f"{MCP_BASE_URL}/dir"
    headers = {"Content-Type": "application/json"}
    if MCP_API_KEY:
        headers["X-API-Key"] = MCP_API_KEY
    resp = requests.post(url, json={"path": path, "flags": flags}, headers=headers, timeout=60)
    logger.info(f"MCP /dir {path} {flags} -> {resp.status_code}")
    resp.raise_for_status()
    return DirResult(**resp.json())

def list_subfolders_impl(path: str) -> List[str]:
    res = mcp_dir(path, ["/ad", "/b"])  # directories only, bare names
    if not res.ok or res.returncode != 0:
        raise RuntimeError(res.stderr)
    return [ln.strip() for ln in res.stdout.splitlines() if ln.strip() and ln.strip() not in (".", "..")]

def list_files_impl(path: str) -> List[str]:
    res = mcp_dir(path, ["/a-d", "/b"])  # files only, bare names
    if not res.ok or res.returncode != 0:
        raise RuntimeError(res.stderr)
    return [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]

async def describe_folder_impl(path: str, files: List[str]) -> str:
    """One LLM call (via Autogen client) to describe a folder based on its name + sample file names."""
    sys_msg = (
        "You explain what common project folders are for. "
        "Be concise (<= 2 sentences). If the folder name is conventional, explain the convention."
    )
    user_msg = (
        f"Folder: {path}\n"
        f"Files (sample): {', '.join(files[:50]) if files else '(none)'}\n"
        "What is this folder typically for?"
    )
    r = await model_client.create(
        messages=[
            SystemMessage(content=sys_msg),
            UserMessage(content=user_msg, source="user"),
        ]
    )
    # r is an Autogen CreateResult. We expect plain text here.
    return r.content if isinstance(r.content, str) else ""

# ---------------------------
# Tool schemas for Autogen OpenAI client (flattened function objects)
# ---------------------------
# Note: autogen_ext OpenAI client expects a list of function objects with a top-level 'name'.
# Do not wrap with {"type": "function", "function": {...}}.
TOOLS: List[Dict[str, Any]] = [
    {
        "name": "list_subfolders",
        "description": "List immediate child directories for the given path using MCP dir.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "list_files",
        "description": "List file names (not directories) inside the given path using MCP dir.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "describe_folder",
        "description": "LLM-backed: describe what a folder is typically for, given its name and optional file names.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "files": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["path", "files"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]

# Local dispatcher that actually executes the tools

async def dispatch_tool(name: str, args: Dict[str, Any]) -> str:
    if name == "list_subfolders":
        out = list_subfolders_impl(args["path"])  # sync HTTP call is fine here
        return json.dumps(out)
    if name == "list_files":
        out = list_files_impl(args["path"])  # sync HTTP call is fine here
        return json.dumps(out)
    if name == "describe_folder":
        out = await describe_folder_impl(args["path"], args.get("files", []))
        return out
    raise ValueError(f"Unknown tool: {name}")

# ---------------------------
# AI-orchestrated tool-calling loop (pure Autogen client)
# ---------------------------
SYSTEM_MESSAGE = (
    "You are an automation agent that can call tools.\n"    
    "Task: For ROOT_PATH, list first-level subfolders, then for EACH subfolder, "
    "sample its files and describe the folder. Finally, return a concise JSON object with:\n"    
    "{ 'root': string, 'subfolders': [string], 'descriptions': { full_path: string } }.\n"    
    "Use the tools repeatedly as needed."
)

async def run_job() -> None:
    messages: List[Any] = [
        SystemMessage(content=SYSTEM_MESSAGE),
        UserMessage(content=f"ROOT_PATH: {ROOT_PATH}", source="user"),
    ]

    # tool loop
    while True:
        resp = await model_client.create(
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )

        content = resp.content

        # Case 1: final textual content
        if isinstance(content, str):
            logger.info("==== FINAL ====")
            logger.info(content)
            break

        # Case 2: function/tool calls -> execute
        if isinstance(content, list):
            # Record assistant turn with the function calls
            messages.append(AssistantMessage(content=content, source="assistant"))

            results: List[FunctionExecutionResult] = []
            for fc in content:
                name = fc.name
                args = fc.arguments or {}
                # Normalize in case some providers return a JSON string
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                try:
                    result_text = await dispatch_tool(name, args)
                    results.append(
                        FunctionExecutionResult(
                            content=result_text,
                            name=name,
                            call_id=fc.id or "",
                            is_error=False,
                        )
                    )
                except Exception as e:
                    results.append(
                        FunctionExecutionResult(
                            content=str(e),
                            name=name,
                            call_id=fc.id or "",
                            is_error=True,
                        )
                    )

            # Append batched results as a FunctionExecutionResultMessage
            messages.append(FunctionExecutionResultMessage(content=results))
            # Continue loop so model can see results and decide next steps
            continue

        # Unexpected content type
        logger.warning(f"Unexpected content type: {type(content)}")
        break

# ---------------------------
# Scheduler
# ---------------------------
if __name__ == "__main__":
    print(f"[MCP] base={MCP_BASE_URL} | root={ROOT_PATH} | model={MODEL}")
    asyncio.run(run_job())
    schedule.every(5).minutes.do(lambda: asyncio.run(run_job()))
    while True:
        schedule.run_pending()
        time.sleep(1)
        logger.info('Exiting schedule so as not to eat API usage...! Remove break to keep it running forever')
        break
