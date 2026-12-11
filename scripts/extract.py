"""Extract only the official source videos needed by the paired experiment."""

import argparse
from bisect import bisect_right
import hashlib
import io
import itertools
import json
import os
from pathlib import Path, PurePosixPath
import tarfile
import time


TASKS = {'OJR', 'OCR', 'ACR', 'ATR', 'STU', 'FPD', 'EPM', 'ASI'}


class SplitArchive(io.RawIOBase):
    """Seekable view spanning the original, uncompressed archive pieces."""

    def __init__(self, root, entries, wait_seconds):
        self.paths = [root / e['rfilename'] for e in entries]
        self.edges = [0, *itertools.accumulate(e['size'] for e in entries)]
        self.offset = 0
        self.parts = {}
        self.wait_seconds = wait_seconds

    def tell(self):
        return self.offset

    def seek(self, offset, whence=os.SEEK_SET):
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self.offset, os.SEEK_END: self.edges[-1]}
        self.offset = base[whence] + offset
        if self.offset < 0:
            raise ValueError('Negative archive offset')
        return self.offset

    def read(self, size=-1):
        end = self.edges[-1] if size < 0 else min(self.offset + size, self.edges[-1])
        blocks = []
        while self.offset < end:
            i = bisect_right(self.edges, self.offset) - 1
            if i not in self.parts:
                path = self.paths[i]
                if not path.is_file() and self.wait_seconds:
                    print(f'Waiting for verified archive part {path.name}', flush=True)
                    deadline = time.monotonic() + self.wait_seconds
                    while not path.is_file() and time.monotonic() < deadline:
                        time.sleep(15)
                self.parts[i] = path.open('rb')
            stream = self.parts[i]
            stream.seek(self.offset - self.edges[i])
            take = min(end, self.edges[i + 1]) - self.offset
            data = stream.read(take)
            if len(data) != take:
                raise OSError(f'Truncated verified archive part {self.paths[i]}')
            blocks.append(data)
            self.offset += take
        return b''.join(blocks)

    def close(self):
        for stream in self.parts.values():
            stream.close()
        super().close()


def copy_video(archive, member, target):
    temp = target.with_name(target.name + '.extracting')
    target.parent.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256()
    with archive.extractfile(member) as source, temp.open('wb') as out:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b''):
            sha.update(chunk)
            out.write(chunk)
        if out.tell() != member.size:
            raise OSError(f'Incomplete extraction of {member.name}')
    os.replace(temp, target)
    return sha.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('metadata', type=Path)
    parser.add_argument('annotations', type=Path)
    parser.add_argument('dataset_root', type=Path)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--wait-seconds', type=int, default=0, help='Maximum wait per archive part')
    args = parser.parse_args()
    info = json.loads(args.metadata.read_text(encoding='utf-8-sig'))
    entries = sorted(
        (e for e in info['siblings'] if e['rfilename'].startswith('src_videos.tar.part')),
        key=lambda e: e['rfilename'],
    )
    selected = {
        row['video'] for row in json.loads(args.annotations.read_text(encoding='utf-8-sig'))
        if row['task'] in TASKS
    }
    for name in selected:
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError(f'Invalid annotation video path {name}')
    root = args.dataset_root / info['sha']
    destination = root / 'src_videos'
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    previous = {}
    if args.manifest.exists():
        for line in args.manifest.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            if row['dataset_revision'] != info['sha']:
                raise ValueError('Extraction manifest is for a different dataset revision')
            previous[row['video_id']] = row
    seen = set()
    with SplitArchive(root, entries, args.wait_seconds) as stream, \
            tarfile.open(fileobj=stream, mode='r:') as archive, \
            args.manifest.open('a', encoding='utf-8') as log:
        for member in archive:
            if not member.isfile():
                continue
            name = PurePosixPath(member.name).as_posix()
            if name.startswith('src_videos/'):
                name = name.removeprefix('src_videos/') if hasattr(name, 'removeprefix') else name[len('src_videos/'):]
            if name not in selected or name in seen:
                continue
            target = destination / name
            seen.add(name)
            if name in previous and target.is_file() and target.stat().st_size == member.size:
                continue
            sha = copy_video(archive, member, target)
            print(f'Extracted {len(seen)}/{len(selected)} {name}', flush=True)
            log.write(json.dumps({
                'video_id': name, 'member': member.name, 'bytes': member.size, 'sha256': sha,
                'dataset_revision': info['sha'], 'archive_data_offset': member.offset_data,
            }) + '\n')
            log.flush()
    missing = sorted(selected - seen)
    print(json.dumps({'expected_video_count': len(selected), 'extracted_video_count': len(seen),
                      'missing_official_videos': missing}), flush=True)
    if missing:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
