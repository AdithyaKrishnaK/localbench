"""Trusted synthetic JSONL worker for transport smoke tests; never a model score."""
import json
import sys
import time

for line in sys.stdin:
    request = json.loads(line)
    time.sleep(0.02)
    print(json.dumps({
        'task': request['id'], 'answer': '0', 'generated': 2,
        'elapsed': 0.02, 'ttft': 0.001, 'finish': 'stop',
    }), flush=True)
