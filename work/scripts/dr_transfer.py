"""Bounded retry, resumable range transfer for pinned public weights."""
import concurrent.futures
import hashlib
import os
import time
import requests

chunk = 8 * 1024**2

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def acquire(url, path, size):
    partial = path.with_suffix(path.suffix+'.partial')
    ledger = path.with_suffix(path.suffix+'.ranges')
    done = set(ledger.read_text().splitlines()) if ledger.exists() else set()
    if done and (not partial.exists() or partial.stat().st_size != size):
        raise ValueError('Invalid partial file')
    def get(start):
        end = min(size, start+chunk)-1
        for attempt in range(4):
            try:
                headers = {'Range': f'bytes={start}-{end}'} if size > chunk else {}
                with requests.get(url, headers=headers, timeout=(30,120), stream=True) as r:
                    r.raise_for_status()
                    if headers and (r.status_code != 206 or r.headers.get('Content-Range') != f'bytes {start}-{end}/{size}'):
                        raise ValueError('Unexpected server range response')
                    data = r.raw.read(end-start+2, decode_content=True)
                    if len(data) != end-start+1 or os.pwrite(fd, data, start) != len(data):
                        raise ValueError('Short transfer')
                    return start
            except (requests.RequestException, requests.packages.urllib3.exceptions.ProtocolError, OSError, ValueError) as e:
                if attempt == 3:
                    raise RuntimeError((path.name, start, type(e).__name__)) from None
                time.sleep(2**attempt)
    with partial.open('r+b' if partial.exists() else 'xb') as f, ledger.open('a') as log:
        fd = f.fileno()
        f.truncate(size)
        with concurrent.futures.ThreadPoolExecutor(56) as pool:
            fs = [pool.submit(get, s) for s in range(0,size,chunk) if str(s) not in done]
            errors = []
            for job in concurrent.futures.as_completed(fs):
                if job.exception():
                    errors.append(job.exception())
                    continue
                print(job.result(), file=log, flush=True)
            if errors:
                raise RuntimeError(errors)
    return partial
