import os
import unittest

os.chdir('c:/Users/CN2/Desktop/StockMarketProject V3')
suite = unittest.defaultTestLoader.discover('tests')
result = unittest.TextTestRunner(verbosity=2).run(suite)
raise SystemExit(0 if result.wasSuccessful() else 1)
