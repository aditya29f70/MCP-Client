import requests


response= requests.get(
    "https://moral-sapphire-python.fastmcp.app/mcp"
)

print(response.status_code)
print(response.text)