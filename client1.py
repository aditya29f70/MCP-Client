import os
import json
import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.messages import ToolMessage

load_dotenv()

SERVERS= {
    "math": {

        'transport':'stdio',
        "command": "C:\\Users\\Aditya Kumar\\AppData\\Roaming\\Python\\Python310\\Scripts\\uv.exe",
        "args": [
        "run",
        "--python",
        "3.12",
        "--with",
        "fastmcp",
        "fastmcp",
        "run",
        "D:\\Users\\Aditya_Kumar\\mcp_math_server\\main.py"
        ]
    },
    "expense":{
        'transport':'streamable_http', # if this fails, try "sse"
        'url':"https://moral-sapphire-python.fastmcp.app/mcp",
        'headers':{
            "Authorization":f"Bearer {os.getenv("FASTMCP_CLOUD")}"
        }
    }
}




async def main():
    client= MultiServerMCPClient(SERVERS)
    # using this client we have to fetch all the tools present on local mcp server (math)
    tools= await client.get_tools() # list of tools

    named_tools={}
    for tool in tools:
        named_tools[tool.name]= tool

    print(f"Available Tools: {named_tools.keys()}")

    llm= ChatGroq(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        api_key= os.getenv("GROQ_API_KEY")
    )

    llm_with_tools= llm.bind_tools(tools)

    # prompt= "What is the product of 12 and 15"
    # prompt= "What is capital of india?"
    # prompt = """
    # Add an expense of 800 rupees for groceries for today (2026-06-14).

    # IMPORTANT:
    # ""amount"" must be a numeric value, not a string. Date to be in date type format
    # """
    prompt = """
    Show all this week expenses today is (2026-06-14)

    IMPORTANT:
    amount must be a numeric value, not a string. Date to be in date type format
    """

    
    response = await llm_with_tools.ainvoke(prompt)

    print(f"Tools called by llm: {response.tool_calls}")

    if not getattr(response, 'tool_calls', None):
        print("\nLLM Reply:", response.content)
        return
    
    tool_messages=[]
    for tc in response.tool_calls:


        selected_tool= tc['name']   
        selected_tool_args= tc["args"]
        selected_tool_id= tc['id']

        print(f"Selected tool:{selected_tool}")
        print(f"Selected tool args: { selected_tool_args}")

        tool_result = await named_tools[selected_tool].ainvoke(selected_tool_args)
        print(tool_result)

        tool_message= ToolMessage(content= json.dumps(tool_result, indent=2), tool_call_id=selected_tool_id)
        tool_messages.append(tool_message)

    final_response= await llm_with_tools.ainvoke([prompt, response, *tool_messages])

    print(f"Final response: {final_response.content}")




if __name__== '__main__':
    asyncio.run(main())