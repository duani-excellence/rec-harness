"""Authenticate one model metadata GET. Never issue a generation."""
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener
import json

from recoverability.native.astra import _NoRedirect
from recoverability.native.episode import load_key

ROOT = Path(__file__).resolve().parent
PROJECT = Path.home() / 'dqb/recoverability-harness'
MODEL = 'gpt-6.3-astra'
URL = 'https://api.openai.com/v1/models/' + MODEL

def credential() -> str:
    key = load_key(PROJECT / '.env')
    if not key or not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
        raise RuntimeError('No valid local OpenAI credential configured')
    return key

if __name__ == '__main__':
    target = ROOT / 'access.json'
    if target.exists():
        raise SystemExit('Existing preflight record is immutable')
    info = dict(model=MODEL, endpoint=URL, method='GET', llm_calls=0, sent_user_data=False,
                timestamp=datetime.now(timezone.utc).isoformat(), confirmed=False)
    start = monotonic()
    request = Request(URL, headers={'Authorization': 'Bearer ' + credential()}, method='GET')
    try:
        with build_opener(ProxyHandler({}), _NoRedirect()).open(request, timeout=20) as r:
            data = json.loads(r.read(65536))
            info.update(http_status=r.status, confirmed=data.get('id') == MODEL and data.get('object') == 'model')
    except HTTPError as error:
        info.update(http_status=error.code)
    except (OSError, URLError, ValueError):
        raise SystemExit('Could not reach the model metadata endpoint')
    info['latency_seconds'] = monotonic() - start
    with target.open('x') as f:
        print(json.dumps(info,indent=2), file=f)
    print(json.dumps(info))
