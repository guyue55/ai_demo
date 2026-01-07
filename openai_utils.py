import logging
import os
from typing import List, Dict, Optional, Generator, AsyncGenerator
import asyncio

from openai import OpenAI, AsyncOpenAI, APIError, RateLimitError, AuthenticationError

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class OpenAIClient:
    """
    OpenAI API 封装工具类，遵循最佳实践：
    1. 同时支持同步和异步调用
    2. 异常处理
    3. 日志记录
    4. 类型提示
    5. 灵活配置
    """

    def __init__(
        self, 
        api_key: Optional[str] = None, 
        base_url: Optional[str] = None,
        model: str = "gpt-3.5-turbo",
        temperature: float = 0.7,
        max_tokens: Optional[int] = None
    ):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

        if not self.api_key:
            logger.error("API Key 未配置。请设置环境变量 OPENAI_API_KEY 或在初始化时传入。")
            raise ValueError("Missing API Key")

        # 初始化同步客户端
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
        # 初始化异步客户端
        self.async_client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
        logger.info(f"OpenAIClient 初始化成功，使用模型: {self.model}, Base URL: {self.base_url}")

    # --- 同步方法 ---

    def chat(self, messages: List[Dict[str, str]], **kwargs) -> Optional[str]:
        """
        同步非流式对话
        """
        try:
            params = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                **kwargs
            }
            response = self.client.chat.completions.create(**params)
            content = response.choices[0].message.content
            return content
        except AuthenticationError:
            logger.error("身份验证失败，请检查 API Key。")
        except RateLimitError:
            logger.error("达到速率限制，请稍后再试。")
        except APIError as e:
            logger.error(f"OpenAI API 发生错误: {e}")
        except Exception as e:
            logger.error(f"发生未知错误: {e}")
        return None

    def chat_stream(self, messages: List[Dict[str, str]], **kwargs) -> Generator[str, None, None]:
        """
        同步流式对话
        """
        try:
            params = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "stream": True,
                **kwargs
            }
            stream = self.client.chat.completions.create(**params)
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            logger.error(f"流式对话发生错误: {e}")
            yield f"\n[Error]: {str(e)}"

    # --- 异步方法 ---

    async def async_chat(self, messages: List[Dict[str, str]], **kwargs) -> Optional[str]:
        """
        异步非流式对话
        """
        try:
            params = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                **kwargs
            }
            response = await self.async_client.chat.completions.create(**params)
            content = response.choices[0].message.content
            return content
        except AuthenticationError:
            logger.error("异步身份验证失败，请检查 API Key。")
        except RateLimitError:
            logger.error("异步达到速率限制，请稍后再试。")
        except APIError as e:
            logger.error(f"异步 OpenAI API 发生错误: {e}")
        except Exception as e:
            logger.error(f"异步发生未知错误: {e}")
        return None

    async def async_chat_stream(self, messages: List[Dict[str, str]], **kwargs) -> AsyncGenerator[str, None]:
        """
        异步流式对话
        """
        try:
            params = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "stream": True,
                **kwargs
            }
            stream = await self.async_client.chat.completions.create(**params)
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            logger.error(f"异步流式对话发生错误: {e}")
            yield f"\n[Error]: {str(e)}"


if __name__ == "__main__":
    # 示例用法
    async def test_async():
        ai = OpenAIClient()
        test_messages = [{"role": "user", "content": "你好，请做个自我介绍。"}]
        
        print("\n--- 异步非流式测试 ---")
        res = await ai.async_chat(test_messages)
        if res:
            print(res)
            
        print("\n--- 异步流式测试 ---")
        async for part in ai.async_chat_stream(test_messages):
            print(part, end="", flush=True)
        print()

    try:
        # 同步测试
        ai = OpenAIClient()
        test_messages = [{"role": "user", "content": "你好，请做个自我介绍。"}]
        
        print("--- 同步非流式测试 ---")
        res = ai.chat(test_messages)
        if res:
            print(res)
            
        # 运行异步测试
        asyncio.run(test_async())
        
    except Exception as e:
        print(f"运行失败: {e}")
