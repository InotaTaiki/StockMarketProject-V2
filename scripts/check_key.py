import json
import sys
import urllib.request

# Load .env
key = None
try:
    with open('.env', 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip().startswith('POLYGON_API_KEY'):
                parts = line.strip().split('=', 1)
                if len(parts) == 2:
                    key = parts[1].strip()
                break
except Exception as e:
    print('ERROR reading .env:', e)
    sys.exit(2)

if not key:
    print('ERROR: POLYGON_API_KEY not found in .env')
    sys.exit(2)

url = f'https://api.massive.com/v3/reference/tickers/ORCL?apiKey={key}'
print('Probing:', url)
try:
    with urllib.request.urlopen(url, timeout=15) as resp:
        body = resp.read(8192)
        try:
            j = json.loads(body.decode('utf-8', errors='ignore'))
            results_present = 'results' in j
            name = j.get('results', {}).get('name') if isinstance(j.get('results'), dict) else None
        except Exception:
            results_present = False
            name = None
        print('HTTP', getattr(resp, 'status', 'N/A'), 'results_present=', results_present)
        if name:
            print('Sample name:', name)
except Exception as e:
    print('ERROR during request:', type(e).__name__, str(e))
    sys.exit(3)
