from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """RepoPilot 应用配置管理类。

    基于 Pydantic BaseSettings 实现，支持从环境变量或 .env 文件中加载配置。
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    # Google Gemini API 密钥，用于大模型调用
    GOOGLE_API_KEY: SecretStr | None = None
    # 默认使用的 Gemini 聊天模型名称
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    # 默认使用的 Gemini 嵌入（Embedding）模型名称
    GEMINI_EMBEDDING_MODEL: str = "models/gemini-embedding-001"

    # FastAPI 服务监听的主机地址
    HOST: str = "127.0.0.1"
    # FastAPI 服务监听的端口号
    PORT: int = 8000

    # LangGraph 状态持久化及检查点（Checkpointer）的 SQLite 数据库路径
    SQLITE_DB_PATH: Path = Path("data/checkpoints.db")
    # 目标分析仓库的默认路径
    TARGET_REPO_PATH: Path = Path(".")
    # API 服务的基础访问 URL
    API_BASE_URL: str = "http://localhost:8000"


@lru_cache
def get_settings() -> Settings:
    """获取全局配置单例（带缓存）。"""
    return Settings()
