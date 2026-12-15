#!/usr/bin/env python3
import os
import runpy
import sys

os.environ["OMP_NUM_THREADS"] = "1"
script = sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
