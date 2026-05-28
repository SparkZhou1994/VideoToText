import pytest
from pathlib import Path

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures"


@pytest.fixture(scope="session")
def fixture_dir() -> Path:
    return FIXTURE_DIR


def pytest_collection_modifyitems(config, items):
    required = ["sample_zh.mp4", "sample_en.mp4", "sample_ja.mp4"]
    missing = [f for f in required if not (FIXTURE_DIR / f).exists()]
    if missing:
        skip = pytest.mark.skip(reason=f"缺少 fixture: {missing}。运行 python tests/integration/_make_fixtures.py 生成。")
        for item in items:
            if "integration" in str(item.fspath):
                item.add_marker(skip)
