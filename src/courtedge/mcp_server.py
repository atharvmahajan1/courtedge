"""MCP server: lets apps such as Claude use the same tools as the agent. Run: python -m courtedge.mcp_server"""
from mcp.server.mcpserver import MCPServer
from .tools import make_tools

server = MCPServer("CourtEdge")
for t in make_tools():
    server.add_tool(t.func, name=t.name, description=t.description)

if __name__ == "__main__":
    server.run()  # talks over stdin/stdout, so the app starts it for you
