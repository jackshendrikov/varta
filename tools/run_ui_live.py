"""Запускає локальне браузерне приймання зі справжньою серверною сесією."""

import asyncio
import os
import subprocess
from pathlib import Path

import httpx
from tools.api_latency import BenchmarkError, local_session

UI_ROOT = Path(__file__).resolve().parents[1] / "src" / "ui"
BROWSER_TIMEOUT_S = 180
BROWSER_COMMAND = (
    "node",
    "node_modules/@playwright/test/cli.js",
    "test",
    "--config=playwright.live.config.ts",
    "--project=real-api",
)


def main() -> int:
    """Передає cookie браузерному процесу в пам'яті й повертає його код завершення."""
    try:
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            token = runner.run(local_session())
    except (BenchmarkError, httpx.HTTPError, TimeoutError):
        print("Локальний вхід не виконано; перевірте API, Mailpit і налаштування")
        return 1
    browser_env = os.environ.copy()
    browser_env.update(
        VARTA_LIVE_OPT_IN="1",
        VARTA_LIVE_SESSION_TOKEN=token,
        VARTA_UI_ACCEPTANCE_REPORT="../../reports/metrics/ui5_live_browser.json",
    )
    try:
        return subprocess.run(
            BROWSER_COMMAND, cwd=UI_ROOT, env=browser_env, check=False, timeout=BROWSER_TIMEOUT_S
        ).returncode
    except subprocess.TimeoutExpired:
        print("Браузерне приймання перевищило обмеження часу")
        return 1
    finally:
        browser_env.pop("VARTA_LIVE_SESSION_TOKEN", None)


if __name__ == "__main__":
    raise SystemExit(main())
