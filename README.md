# MCP + Agent example

Agent is autonomous, it follows the prompts to first list the folders, 
and then for each folder, describe the subfolders in it.


# Install requirements
`pip install -r requirements.txt`

# set OpenAPI key
`set OPENAI_API_KEY=<openapi key>`

# Run FastAPI MCP Server
`python -m uvicorn mcp_ai_server:app --host 0.0.0.0 --port 8000 --reload`

# Run Agent

`python autogen_agent.py`