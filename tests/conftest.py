"""
pytest runs this file automatically before the tests.

It adds the src/ folder to Python's search path, so the tests can
write `import interferometry` without installing the package.
"""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))
