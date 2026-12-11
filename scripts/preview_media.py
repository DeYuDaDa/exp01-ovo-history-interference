"""Recover complete tar members from available download ranges for CPU preflight only."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

from extract import TASKS


class ReadingSpan:
    def __init__(self, pieces):
        self.pieces = pieces
        self.starts = [piece[0] for piece in pieces]
        self.start = self.starts[0]
        self.end = pieces[-1][0] + pieces[-1][1]

    def read(self, offset, length):
        buf = bytearray()
        stop = min(offset + length, self.end)
        while offset < stop:
            start, size, path = self.pieces[bisect_right(self.starts, offset) - 1]
            take = min(stop, start + size) - offset
            with path.open('rb') as f:
                f.seek(offset - start)
                data = f.read(take)
            if len(data) != take:
                raise OSError(f'Archive download range changed while reading {path}')
            buf.extend(data)
            offset += take
        return bytes(buf)


def spans(root, entries):
    segments = []
    archive_offset = 0
    for entry in entries:
        file = root / entry['rfilename']
        if file.is_file():
            segments.append((archive_offset, entry['size'], file))
        else:
            prefix = file.with_name(file.name + '.partial')
            if prefix.is_file() and prefix.stat().st_size:
                segments.append((archive_offset, prefix.stat().st_size, prefix))
            ranges = file.with_name(file.name + '.ranges')
            plan_path = ranges / 'index.json'
            if plan_path.is_file():
                plan = json.loads(plan_path.read_text())
                for part in ranges.glob('*.part'):
                    start = int(part.stem)
                    expected = min(plan['part_size'], entry['size'] - start)
                    if part.stat().st_size == expected:
                        segments.append((archive_offset + start, expected, part))
        archive_offset += entry['size']
    pieces = []
    for item in sorted(segments):
        if pieces and pieces[-1][0] + pieces[-1][1] != item[0]:
            yield ReadingSpan(pieces)
            pieces = []
        pieces.append(item)
    if pieces:
        yield ReadingSpan(pieces)


def header(span, offset):
    data = span.read(offset, 512)
    if len(data) != 512:
        return None
    try:
        return tarfile.TarInfo.frombuf(data, 'utf-8', 'strict')
    except (tarfile.HeaderError, UnicodeDecodeError):
        return None


def aligned_headers(span):
    offset = (span.start + 511) // 512 * 512
    while offset + 512 <= span.end:
        member = header(span, offset)
        if member is None:
            # Skip video data quickly when a range begins inside a member.
            data = span.read(offset, 4 * 1024 * 1024)
            marker = data.find(b'ustar')
            while marker != -1 and (marker % 512 != 257 or not header(span, offset + marker - 257)):
                marker = data.find(b'ustar', marker + 5)
            offset += marker - 257 if marker >= 257 else len(data) // 512 * 512
            continue
        payload = offset + 512
        if member.isfile() and payload + member.size <= span.end:
            yield member, payload
        offset = payload + (member.size + 511) // 512 * 512


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset_metadata', type=Path)
    parser.add_argument('dataset_root', type=Path)
    parser.add_argument('annotations', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--per-task', type=int, default=5)
    args = parser.parse_args()
    metadata = json.loads(args.dataset_metadata.read_text(encoding='utf-8-sig'))
    root = args.dataset_root / metadata['sha']
    entries = sorted((e for e in metadata['siblings'] if e['rfilename'].startswith('src_videos.tar.part')),
                     key=lambda e: e['rfilename'])
    annotations = defaultdict(list)
    for row in json.loads(args.annotations.read_text(encoding='utf-8-sig')):
        if row['task'] in TASKS - {'EPM', 'ASI'} and row['realtime'] >= 8:
            annotations[row['video']].append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    out_videos = root / 'preview-extended'
    available, provenance = [], []
    counts = Counter()
    for span in spans(root, entries):
        for member, offset in aligned_headers(span):
            name = member.name.removeprefix('./').removeprefix('src_videos/')
            rows = annotations.get(name, ())
            tasks = {row['task'] for row in rows}
            if not any(counts[task] < args.per_task + 2 for task in tasks) or '..' in Path(name).parts:
                continue
            dest = out_videos / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            sha = hashlib.sha256()
            temp = dest.with_suffix('.mp4.extracting')
            with temp.open('wb') as out:
                for pos in range(offset, offset + member.size, 4 * 1024 * 1024):
                    data = span.read(pos, min(4 * 1024 * 1024, offset + member.size - pos))
                    sha.update(data)
                    out.write(data)
            temp.replace(dest)
            chosen = [row for row in sorted(rows, key=lambda r: r['id']) if counts[row['task']] < args.per_task + 2]
            counts.update(row['task'] for row in chosen)
            available.extend(chosen)
            provenance.append({'video_id': name, 'archive_offset': offset, 'bytes': member.size,
                               'sha256': sha.hexdigest(), 'archive_sha256_status': 'pending'})
            print(name, counts, flush=True)
    (args.out / 'preview_annotations.json').write_text(json.dumps(available, ensure_ascii=False), encoding='utf-8')
    (args.out / 'preview_provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print(json.dumps({'annotation_counts': counts, 'source': str(out_videos)}), flush=True)


if __name__ == '__main__':
    main()
