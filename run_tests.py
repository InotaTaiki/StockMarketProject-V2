from pathlib import Path
import subprocess
import sys

p = Path('tests/test_app.py')
text = p.read_text(encoding='utf-8')
text = text.replace(chr(0x15), '')
p.write_text(text, encoding='utf-8')

sys.exit(subprocess.call([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v']))
