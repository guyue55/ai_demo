# coding: utf-8
"""
使用封装好的 OpenAIClient 工具类进行调用
"""
# from pyexpat import model
from openai_utils import OpenAIClient
import os

def main():
    # 初始化客户端
    # 默认会从环境变量读取 OPENAI_API_KEY 和 OPENAI_BASE_URL
    # 如果没有设置环境变量，可以在这里显式传入
    api_key=os.environ.get("OPENAI_API_KEY")
    base_url="https://api.chatanywhere.tech/v1"
    model="gpt-3.5-turbo"

    # 接入文档：https://www.zaiwenai.com/dev/desc/app
    base_url="https://back.zaiwenai.com/api/v1/ai"
    api_key="sk-xxx"
    model="GLM-4.7"

    # 把网页版 Session，通过中间件，“伪装”成一个标准的 API。
    # 文档: https://mp.weixin.qq.com/s/LT-RN_LrOuXfjW1Rv3Iv3g
    base_url="http://127.0.0.1:8045/v1"
    api_key="sk-xxx"
    model="gemini-3-flash"

    client = OpenAIClient(
        api_key=api_key,
        base_url=base_url,
        model=model
    )

    messages = [{'role': 'user', 'content': '鲁迅和周树人的关系'}]

    print("--- 非流式调用 ---")
    content = client.chat(messages)
    if content:
        print(content)

    print("\n--- 流式调用 ---")
    for chunk in client.chat_stream(messages):
        print(chunk, end="", flush=True)
    print()

if __name__ == '__main__':
    main()
