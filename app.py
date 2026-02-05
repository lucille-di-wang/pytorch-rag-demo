"""
Streamlit应用入口
运行: streamlit run app.py
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

# 导入UI模块
from src.ui import main

if __name__ == "__main__":
    main()
