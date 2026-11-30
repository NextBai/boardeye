"""WebAPP 測試需要 flask;未安裝時跳過,保持 torch-free 核心 CI 綠燈。

安裝方式:pip install -r inference/requirements_webapp.txt
"""
import importlib.util

if importlib.util.find_spec("flask") is None:
    collect_ignore_glob = ["test_webapp.py"]
