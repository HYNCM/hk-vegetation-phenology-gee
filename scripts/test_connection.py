"""Google Earth Engine 本地环境连通性测试脚本。"""

from __future__ import annotations

import argparse
import sys

from gee_ts.config import init_gee, load_settings


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="测试本地 Python 与 GEE 的连通性及认证状态")
    parser.add_argument(
        "--auth",
        action="store_true",
        help="先执行浏览器 OAuth 认证（首次使用或凭证过期时启用）",
    )
    parser.add_argument(
        "--project",
        type=str,
        default=None,
        help="临时指定 GCP Project ID（优先级高于 .env 中的 GEE_PROJECT_ID）",
    )
    return parser.parse_args()


def main() -> int:
    """执行配置检查、GEE 初始化与基础数据集访问验证。"""
    args = parse_args()
    preview = load_settings()

    print("=== GEE 本地环境配置检查 ===")
    print(f"GEE_PROJECT_ID: {args.project or preview.project_id or '(未设置)'}")
    print(f"HTTP_PROXY:     {preview.http_proxy or '(未启用)'}")
    print(f"HTTPS_PROXY:    {preview.https_proxy or '(未启用)'}")

    try:
        effective = init_gee(authenticate=args.auth, project_id=args.project)
    except ValueError as exc:
        print(f"\n[配置错误] {exc}")
        return 1
    except Exception as exc:
        print(f"\n[初始化失败] {exc}")
        return 1

    print(f"\n已成功初始化 GEE（Project: {effective.project_id}），正在执行数据集连通性测试...")

    try:
        import ee

        # 1. 测试公共高程影像元数据读取
        dem = ee.Image("USGS/SRTMGL1_003")
        bands = dem.bandNames().getInfo()
        print(f"[测试 1 通过] SRTM DEM 波段列表：{bands}")

        # 2. 测试 Sentinel-2 影像集合查询（以北京某示例点周围区域为例）
        sample_point = ee.Geometry.Point([116.39, 39.91])
        s2_count = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(sample_point)
            .filterDate("2024-01-01", "2024-12-31")
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30))
            .size()
            .getInfo()
        )
        print(f"[测试 2 通过] 示例点 2024 年低云量 Sentinel-2 影像数：{s2_count} 景")
    except Exception as exc:
        print(f"\n[连通性测试失败] 无法完成 GEE 请求：{exc}")
        print(
            "排查建议：\n"
            "1. 检查本地代理软件是否开启，以及 .env 中的端口号是否正确\n"
            "2. 确认 GCP Project 已启用 Earth Engine API 且当前账号具备访问权限\n"
            "3. 若认证已失效，请添加 --auth 参数重新登录：python scripts/test_connection.py --auth"
        )
        return 1

    print("\n全部连通性测试通过，本地 GEE 开发环境已就绪！")
    return 0


if __name__ == "__main__":
    sys.exit(main())
