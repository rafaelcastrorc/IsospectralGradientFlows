"""Run runtime and graph matching contract checks."""
import unittest
import os
import sys
from _bootstrap import ROOT
os.environ['PYTHONPATH'] = os.pathsep.join(p for p in sys.path if p)
suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
