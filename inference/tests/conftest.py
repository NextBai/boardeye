"""WebAPP 測試需要 flask 與 flask-socketio;缺任一即整檔跳過。

CI 的 inference job 會安裝兩者,因此 5 項 webapp 測試在 CI 中實際執行;
本機只跑 torch-free 核心測試時會看到 8 passed + 5 skipped 的差異。
安裝方式:pip install -r inference/requirements_webapp.txt
"""
import importlib.util

if any(importlib.util.find_spec(m) is None for m in ("flask", "flask_socketio")):
    collect_ignore_glob = ["test_webapp.py"]
