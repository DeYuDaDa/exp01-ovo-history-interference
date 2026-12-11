"""Fetch one pinned public mirror file through the installed Hugging Face Xet client."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
from urllib.parse import quote

from fetch import verify


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('metadata', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('filename')
    parser.add_argument('--dataset', action='store_true')
    args = parser.parse_args()
    from huggingface_hub import get_hf_file_metadata
    from huggingface_hub.file_download import xet_get

    info = json.loads(args.metadata.read_text(encoding='utf-8-sig'))
    entry = next(e for e in info['siblings'] if e['rfilename'] == args.filename)
    repo = ('datasets/' if args.dataset else '') + info['id']
    endpoint = 'https://hf-mirror.com'
    url = f'{endpoint}/{repo}/resolve/{info["sha"]}/{quote(args.filename)}'
    meta = get_hf_file_metadata(url, token=False, timeout=15)
    if meta.size != entry['size'] or not meta.xet_file_data:
        raise RuntimeError('Mirror Xet metadata do not match the pinned file')
    auth = f'{endpoint}/api/{repo if args.dataset else "models/" + repo}/xet-read-token/{info["sha"]}'
    data = replace(meta.xet_file_data, refresh_route=auth)
    final = args.destination / info['sha'] / args.filename
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists():
        verify(final, entry)
        return
    partial = final.with_suffix(final.suffix + '.xet.partial')
    print(f'Beginning Xet transfer of {args.filename}', flush=True)
    xet_get(incomplete_path=partial, xet_file_data=data, headers={}, expected_size=entry['size'],
            displayed_filename=args.filename)
    actual = verify(partial, entry)
    if final.exists():
        verify(final, entry)
    else:
        os.replace(partial, final)
    print(f'Verified {args.filename} ({entry["size"]} bytes, SHA-256 {actual})', flush=True)


if __name__ == '__main__':
    main()
