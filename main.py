"""Start the Spend It Right app from the main folder:  python main.py"""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "assistant" / "app.py"), run_name="__main__")