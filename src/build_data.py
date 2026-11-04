"""
Run the whole data pipeline in one command:
    1. download every series        (src/fetch.py)
    2. build the point-in-time panel (src/panel.py)
    3. run the data-quality checks   (src/checks.py)

How to run (project root, PyCharm terminal):
    .venv/bin/python -m src.build_data
"""

from src import checks, fetch, panel

if __name__ == "__main__":
    fetch.main()
    print()
    panel.main()
    checks.main()
