"""Fetch pinned Hugging Face artifacts from a mirror, with resumable files."""

import argparse
import fcntl
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import subprocess
import time
from urllib.parse import quote


def digest(path, entry):
    if entry.get('lfs'):
        sha = hashlib.sha256()
        expected = entry['lfs']['sha256']
    else:
        sha = hashlib.sha1()
        sha.update(f"blob {entry['size']}\0".encode())
        expected = entry['blobId']
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest(), expected


def verify(path, entry):
    if path.stat().st_size != entry['size']:
        raise ValueError(f'Unexpected size for {path}')
    actual, expected = digest(path, entry)
    if actual != expected:
        raise ValueError(f'Digest mismatch for {path}: {actual} != {expected}')
    return actual


def fetch(entry, base_url, target):
    name, size = entry['rfilename'], entry['size']
    final = target / name
    partial = final.with_name(final.name + '.partial')
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.is_file():
        verify(final, entry)
        print(f'Existing {name}', flush=True)
        return
    for attempt in range(12):
        if partial.exists() and partial.stat().st_size == size:
            try:
                actual = verify(partial, entry)
            except ValueError:
                partial.rename(partial.with_name(f'{partial.name}.bad.{time.time_ns()}'))
                continue
            os.replace(partial, final)
            print(f'Verified {name} ({size} bytes, digest {actual})', flush=True)
            return
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > size:
            partial.rename(partial.with_name(f'{partial.name}.bad.{time.time_ns()}'))
            offset = 0
        # Distinguish resumed requests from an earlier cached CDN range.
        url = f'{base_url}/{quote(name)}?download=true&exp01_offset={offset}'
        rc = subprocess.run([
            'curl', '-fLsS', '--connect-timeout', '15', '--speed-time', '75',
            '--speed-limit', '8192', '--continue-at', '-', '--output', str(partial), url,
        ]).returncode
        if rc == 33 and offset and partial.exists():
            # Some mirrors serve small blobs without Range support. Preserve
            # the partial and start a fresh checksummed copy on the next attempt.
            partial.rename(partial.with_name(f'{partial.name}.no-range.{time.time_ns()}'))
        if rc:
            print(f'{name}: curl {rc}, attempt {attempt + 1}, initial offset {offset}', flush=True)
            time.sleep(min(60, 3 * (attempt + 1)))
    raise RuntimeError(f'Download did not verify: {name}')


def preserve_response(path, request, headers, start, stop, size):
    matches = re.findall(
        r'^content-range:\s*bytes (\d+)-(\d+)/(\d+)\s*$',
        headers.read_text(encoding='latin1') if headers.exists() else '', re.I | re.M,
    )
    if request.exists():
        received = request.stat().st_size
        if matches:
            reply_start, reply_end, reply_size = map(int, matches[-1])
            if (reply_start == start and reply_size == size and reply_end < stop
                    and 0 < received <= reply_end - reply_start + 1):
                with request.open('rb') as source, path.open('ab') as out:
                    shutil.copyfileobj(source, out, 4 * 1024 * 1024)
        request.unlink()
    if headers.exists():
        headers.unlink()


def fetch_range(url, path, first, stop, size):
    length = stop - first
    request = path.with_suffix('.request')
    headers = path.with_suffix('.headers')
    done = path.stat().st_size if path.exists() else 0
    preserve_response(path, request, headers, first + done, stop, size)
    for attempt in range(30):
        done = path.stat().st_size if path.exists() else 0
        if done == length:
            return
        start = first + done
        rc = subprocess.run([
            'curl', '-fLsS', '--connect-timeout', '12', '--speed-time', '30', '--speed-limit', '65536',
            '--max-time', '240', '--max-filesize', str(stop - start), '--range', f'{start}-{stop - 1}',
            '--dump-header', str(headers), '--output', str(request),
            f'{url}&exp01_range={start}-{stop - 1}&attempt={attempt}',
        ]).returncode
        preserve_response(path, request, headers, start, stop, size)
        done = path.stat().st_size if path.exists() else 0
        if done == length:
            return
        print(f'Retrying bytes {first + done}-{stop - 1} of {path.parent.name}, curl {rc}', flush=True)
        time.sleep(min(20, 2 + attempt))
    raise RuntimeError(f'Download did not finish range {first}-{stop - 1} of {path.parent.name}')


def fetch_segmented(entry, base_url, target, part_size, workers, alternate=None):
    name, size = entry['rfilename'], entry['size']
    final = target / name
    legacy = final.with_name(final.name + '.partial')
    if final.exists() or size <= part_size or (legacy.exists() and legacy.stat().st_size == size):
        fetch(entry, base_url, target)
        return
    parts = final.with_name(final.name + '.ranges')
    parts.mkdir(parents=True, exist_ok=True)
    index = parts / 'index.json'
    prefix = legacy.stat().st_size if legacy.exists() else 0
    if index.exists():
        plan = json.loads(index.read_text())
        if plan['prefix'] != prefix or plan['size'] != size:
            raise RuntimeError(f'Original partial file changed since range plan: {legacy}')
        part_size = plan['part_size']
    else:
        index.write_text(json.dumps({'prefix': prefix, 'part_size': part_size, 'size': size}))
    url = alternate.format(file=quote(name)) if alternate else f'{base_url}/{quote(name)}?download=true'
    ranges = [(first, min(first + part_size, size)) for first in range(prefix, size, part_size)]
    paths = [parts / f'{first}.part' for first, _ in ranges]
    print(f'Downloading {name} with {len(ranges)} ranges after {prefix} local bytes', flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in [pool.submit(fetch_range, url, path, *extent, size)
                       for path, extent in zip(paths, ranges)]:
            future.result()
    assembled = parts / 'assembled'
    sources = ([legacy] if prefix else []) + paths
    with assembled.open('wb') as out:
        for path in sources:
            with path.open('rb') as source:
                shutil.copyfileobj(source, out, 8 * 1024 * 1024)
    actual = verify(assembled, entry)
    os.replace(assembled, final)
    for path in sources:
        path.unlink()
    index.unlink()
    parts.rmdir()
    print(f'Verified {name} ({size} bytes, digest {actual})', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('metadata', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--dataset', action='store_true')
    parser.add_argument('--mirror', default='https://hf-mirror.com')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--file-workers', type=int, default=1, help='Number of large files to download concurrently')
    parser.add_argument('--range-mib', type=int, help='Use resumable parallel HTTP byte ranges of this size')
    parser.add_argument('--large-file-url-template', help='Alternate mirror URL for ranged files, with {file}')
    parser.add_argument('--processor-only', action='store_true', help='Fetch checkpoint configuration and code without weight shards')
    args = parser.parse_args()
    info = json.loads(args.metadata.read_text(encoding='utf-8-sig'))
    prefix = '/datasets/' if args.dataset else '/'
    url = f'{args.mirror.rstrip("/")}{prefix}{info["id"]}/resolve/{info["sha"]}'
    dest = args.destination / info['sha']
    entries = [e for e in info['siblings'] if (
        e['rfilename'].startswith('src_videos.tar.part') if args.dataset else
        e['rfilename'] not in ('.gitattributes', 'README.md')
    )]
    if args.processor_only:
        if args.dataset:
            parser.error('--processor-only requires a model manifest')
        entries = [e for e in entries if not e['rfilename'].endswith(('.safetensors', '.bin', '.pt', '.pth'))]
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / '.exp01-download.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.range_mib:
            # Fetch small files first so CPU processor audits can begin while checkpoint shards download.
            part_size = args.range_mib * 1024**2
            for entry in entries:
                if entry['size'] < part_size:
                    fetch(entry, url, dest)
            large = [entry for entry in entries if entry['size'] >= part_size]
            with ThreadPoolExecutor(max_workers=args.file_workers) as pool:
                list(pool.map(lambda e: fetch_segmented(e, url, dest, part_size, args.workers,
                                                        alternate=args.large_file_url_template), large))
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                list(pool.map(lambda e: fetch(e, url, dest), entries))


if __name__ == '__main__':
    main()
