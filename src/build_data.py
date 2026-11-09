"""
Run the whole data pipeline in one command:
    1. download every series                       (src/fetch.py)
    2. build the point-in-time panel                (src/panel.py)
    3. run the data contract (blocking checks)      (src/checks.py)
    4. build the model's features and target        (src/features.py)

If step 3 finds a critical problem, the pipeline STOPS before step 4 and exits with an
error code: nothing downstream (models, website) is updated with doubtful data.

How to run (project root, PyCharm terminal):
    .venv/bin/python -m src.build_data
"""

import sys

from src import checks, features, fetch, panel

if __name__ == "__main__":
    fetch.main()
    print()
    panel.main()
    status = checks.run_checks()
    if status["status"] != "OK":
        print("\nPipeline stopped: fix the critical problems above before using the data.")
        sys.exit(1)
    print()
    features.main()
