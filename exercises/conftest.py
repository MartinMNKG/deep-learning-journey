"""Make each exercise's modules importable from its tests (``import perceptron``, ...).

Module names must therefore be unique across exercises.
"""

import sys
from pathlib import Path

for exercise_dir in sorted(Path(__file__).parent.glob("[0-9][0-9]_*")):
    if str(exercise_dir) not in sys.path:
        sys.path.insert(0, str(exercise_dir))
