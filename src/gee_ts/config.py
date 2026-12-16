"""GEE 环境配置、代理注入与初始化工具。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# 默认占位符，用于校验用户是否已填写真实的 GCP Project ID
_PLACEHOLDER_PROJECT_ID = "your-gcp-project-id"


@dataclass(frozen=True)
class GeeSettings:
    """GEE 运行配置。"""

    project_id: str
    http_proxy: Optional[str] = None
    https_proxy: Optional[str] = None


def _find_project_root() -> Path:
    """定位项目根目录（优先查找包含 .env 或 pyproject.toml 的目录）。"""
    current = Path(__file__).resolve()
    for parent in [current.parent, *current.parents]:
        if (parent / "pyproject.toml").exists() or (parent / ".env").exists():
            return parent
    return Path.cwd()


def load_settings(env_path: Optional[Path] = None) -> GeeSettings:
    """从 .env 文件及环境变量中加载 GEE 配置。

    Args:
        env_path: 指定 .env 文件路径；为 None 时自动从项目根目录查找。

    Returns:
        GeeSettings 配置对象。
    """
    target_env = env_path if env_path is not None else _find_project_root() / ".env"
    if target_env.exists():
        # 允许已有环境变量优先，未设置时从 .env 补充
        load_dotenv(dotenv_path=target_env, override=False)

    project_id = os.environ.get("GEE_PROJECT_ID", "").strip()
    http_proxy = os.environ.get("HTTP_PROXY", "").strip() or os.environ.get("http_proxy", "").strip() or None
    https_proxy = os.environ.get("HTTPS_PROXY", "").strip() or os.environ.get("https_proxy", "").strip() or None

    return GeeSettings(
        project_id=project_id,
        http_proxy=http_proxy,
        https_proxy=https_proxy,
    )


def apply_proxy(settings: GeeSettings) -> None:
    """将配置中的代理地址写入进程环境变量。

    必须在任何 earthengine-api 网络请求发起前调用，且同时写入大小写键名以兼容不同底层库。
    """
    if settings.http_proxy:
        os.environ["HTTP_PROXY"] = settings.http_proxy
        os.environ["http_proxy"] = settings.http_proxy
    if settings.https_proxy:
        os.environ["HTTPS_PROXY"] = settings.https_proxy
        os.environ["https_proxy"] = settings.https_proxy


def init_gee(authenticate: bool = False, project_id: Optional[str] = None) -> GeeSettings:
    """加载配置、应用代理并初始化 Google Earth Engine。

    Args:
        authenticate: 是否先执行 OAuth 交互式认证（首次配置或凭证过期时设为 True）。
        project_id: 临时指定 GCP Project ID，传入时会覆盖 .env 中的 GEE_PROJECT_ID。

    Returns:
        实际生效的 GeeSettings 对象。

    Raises:
        ValueError: 未配置有效的 GCP Project ID。
        RuntimeError: GEE 认证或初始化失败。
    """
    settings = load_settings()
    resolved_project = (project_id if project_id is not None else settings.project_id).strip()

    if not resolved_project or resolved_project == _PLACEHOLDER_PROJECT_ID:
        raise ValueError(
            "未检测到有效的 GEE_PROJECT_ID。请先编辑项目根目录下的 .env 文件，"
            "将 GEE_PROJECT_ID 替换为你的真实 Google Cloud Project ID，"
            "或通过 --project 参数传入。"
        )

    effective_settings = GeeSettings(
        project_id=resolved_project,
        http_proxy=settings.http_proxy,
        https_proxy=settings.https_proxy,
    )
    # 在导入与初始化 ee 之前应用代理
    apply_proxy(effective_settings)

    import ee

    try:
        if authenticate:
            ee.Authenticate()
        ee.Initialize(project=resolved_project)
    except ee.EEException as exc:
        raise RuntimeError(
            f"GEE 初始化失败：{exc}\n"
            "排查建议：\n"
            "1. 如果是首次在本机使用，请运行：python scripts/test_connection.py --auth\n"
            "2. 请确认 .env 中的 HTTP_PROXY / HTTPS_PROXY 代理端口正确且代理软件正在运行\n"
            "3. 请确认已在 Google Cloud Console 为该 Project 启用 Earth Engine API"
        ) from exc

    return effective_settings
