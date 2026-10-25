#!/usr/bin/env python3
"""List the tools exposed by the MCP server."""

import asyncio
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


async def main():
    try:
        from src.server import mcp

        tools = await mcp.get_tools()
        print(f"Found {len(tools)} tools:")
        for name, tool in sorted(tools.items()):
            description = (tool.description or "").splitlines()[0]
            print(f"  - {name}: {description}")
        return bool(tools)
    except Exception as exc:
        print(f"Error: {exc}")
        return False


if __name__ == "__main__":
    raise SystemExit(0 if asyncio.run(main()) else 1)
