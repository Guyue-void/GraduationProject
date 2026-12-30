import os
import json
import logging
import requests
from openai import OpenAI

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logging.getLogger("httpx2").setLevel(logging.WARNING)   # 关掉 SDK 的 HTTP 日志，可选

client = OpenAI(
    api_key=os.environ["LLM_API_KEY"],
    base_url="https://api.deepseek.com",
)

# ---------- 工具描述 ----------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市的当前天气",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名，如 武汉"}
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "查询指定城市的当前时间",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名，如 武汉"}
                },
                "required": ["city"],
            },
        },
    },
]

# ---------- 工具实现 ----------
def get_weather(city: str) -> dict:
    geo = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "zh"},
        timeout=10,
    ).json()
    results = geo.get("results")
    if not results:
        return {"error": f"city not found: {city}"}
    lat, lon = results[0]["latitude"], results[0]["longitude"]
    forecast = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,wind_speed_10m",
        },
        timeout=10,
    ).json()
    cur = forecast.get("current", {})
    return {
        "city": results[0]["name"],
        "temperature_c": cur.get("temperature_2m"),
        "wind_speed_kmh": cur.get("wind_speed_10m"),
    }


def get_time(city: str) -> dict:
    geo = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "zh"},
        timeout=10,
    ).json()
    results = geo.get("results")
    if not results:
        return {"error": f"city not found: {city}"}
    lat, lon = results[0]["latitude"], results[0]["longitude"]
    forecast = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={"latitude": lat, "longitude": lon, "current": "temperature_2m"},
        timeout=10,
    ).json()
    return {
        "city": results[0]["name"],
        "timezone": forecast.get("timezone"),
        "local_time": forecast.get("current", {}).get("time"),
    }


TOOL_FUNCS = {"get_weather": get_weather, "get_time": get_time}


# ---------- Agent 循环（处理一轮对话） ----------
def run_agent(messages: list, max_steps: int = 5) -> str:
    for step in range(max_steps):
        logger.info("step=%d", step + 1)
        resp = client.chat.completions.create(
            model="deepseek-flash",
            messages=messages,
            tools=TOOLS,
            temperature=0,
        )
        msg = resp.choices[0].message

        # 没有工具调用 → 最终回答
        if not msg.tool_calls:
            logger.info("final answer")
            messages.append(msg)          # 最终回答也存回历史
            return msg.content

        # 有工具调用 → 存回 assistant 消息，再逐个执行
        messages.append(msg)
        for tc in msg.tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments or "{}")
            logger.info("calling tool=%s args=%s", name, args)
            try:
                result = TOOL_FUNCS[name](**args)
            except Exception as e:
                result = {"error": str(e)}
            logger.info("tool result=%s", result)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(result, ensure_ascii=False),
            })

    return "达到最大步数仍未完成"


# ---------- 交互式入口 ----------
if __name__ == "__main__":
    messages = [
        {"role": "system", "content": "你是一个简洁的助手，需要时调用工具。"},
    ]

    while True:
        user_input = input("\n你> ").strip()
        if user_input.lower() in ("exit", "quit", "q"):
            print("再见")
            break
        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})
        answer = run_agent(messages)
        print(f"助手> {answer}")