"""Talks to lineside-mcp exactly like an agent would: starts it over stdio,
lists the tools and calls the read-only ones against a running edge node.

    python scripts/smoke.py            # node on http://127.0.0.1:7480
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main() -> None:
    params = StdioServerParameters(command=sys.executable, args=["-m", "lineside_mcp.server"])
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        tools = await session.list_tools()
        print("tools:", ", ".join(t.name for t in tools.tools))
        for name, args in [
            ("line_status", {}),
            ("diagnose_drift", {}),
            ("defect_rate", {"window_minutes": 1}),
            ("labeling_queue", {}),
            ("latest_frame", {}),
        ]:
            result = await session.call_tool(name, args)
            print(f"\n== {name} (error={result.is_error})")
            for c in result.content:
                if c.type == "text":
                    text = c.text
                    with contextlib.suppress(ValueError):
                        text = json.dumps(json.loads(text), indent=2)[:1500]
                    print(text)
                else:
                    print(f"<{c.type} {getattr(c, 'mime_type', '')}>")


if __name__ == "__main__":
    asyncio.run(main())
