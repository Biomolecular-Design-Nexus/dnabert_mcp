#!/usr/bin/env python3
"""Test script to list MCP tools"""

from src.server import mcp
import asyncio

async def main():
    try:
        tools = await mcp.get_tools()
        print(f'Found {len(tools)} tools:')
        for tool in tools:
            if hasattr(tool, 'name'):
                name = tool.name
                desc = tool.description[:100] if hasattr(tool, 'description') and tool.description else "No description"
            else:
                # tools might be a dict or different structure
                name = str(tool)
                desc = "Unknown format"

            print(f'  - {name}: {desc}{"..." if len(desc) == 100 else ""}')

        # Also try to get just the names
        print(f'\nTools data type: {type(tools)}')
        if len(tools) > 0:
            print(f'First tool type: {type(tools[0])}')
            print(f'First tool: {tools[0]}')
        return True
    except Exception as e:
        print(f'Error: {e}')
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = asyncio.run(main())
    if not success:
        exit(1)