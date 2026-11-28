"""Google Sketch-RNN NPZ -> packed arrays; causal prefix rasterization.

This module deliberately needs only NumPy and Pillow, so data checks can run
before configuring CUDA. Raw sequences are never truncated or re-split.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

CLASSES = [
    'cat', 'dog', 'rabbit', 'elephant', 'fish', 'car', 'bus', 'bicycle',
    'airplane', 'train', 'chair', 'table', 'clock', 'cup', 'umbrella',
    'tree', 'flower', 'mushroom', 'cloud', 'mountain',
]
COUNTS = {'train': 70000, 'valid': 2500, 'test': 2500}
BASE_URL = 'https://storage.googleapis.com/quickdraw_dataset/sketchrnn'
RENDER_VERSION = 'prefix_bbox_v1'


def prefix_count(n, step):
    """Exactly ceil(n * step / 10), without floating-point rounding artifacts."""
    if n < 1 or step not in range(1, 11):
        raise ValueError('Need n >= 1 and step in 1..10')
    return max(1, (int(n) * int(step) + 9) // 10)


def render_prefix(sequence, count, size=128, supersample=2):
    """White ink on black; ONLY observed points determine the bounding box.

    stroke[i, 2] is the pen state AFTER reaching point i. Thus the move from
    i-1 to i draws ink iff stroke[i-1, 2] == 0. No line crosses a pen lift.
    The first observed vertex is a starting point, not a line from (0, 0).
    """
    if not 1 <= count <= len(sequence):
        raise ValueError('Invalid prefix length')
    if size < 32 or supersample < 1:
        raise ValueError('size >= 32 and supersample >= 1 required')
    observed = np.asarray(sequence[:count])
    xy = np.cumsum(observed[:, :2], axis=0, dtype=np.float64)
    lower, upper = xy.min(0), xy.max(0)
    span = float((upper - lower).max())
    # 6.25% margin on each side, constant pen width relative to canvas size.
    center = (lower + upper) * 0.5
    scale = (size * 0.875 - 1) / max(span, 1.0)
    xy = ((xy - center) * scale + (size - 1) * 0.5) * supersample
    canvas = Image.new('L', (size * supersample,) * 2, 0)
    draw = ImageDraw.Draw(canvas)
    width = max(1, round(size / 64 * supersample))
    radius = width * 0.5
    for i, (x, y) in enumerate(xy):
        if i and observed[i - 1, 2] == 0:
            draw.line([tuple(xy[i - 1]), (x, y)], fill=255, width=width)
        # Rounded endpoints also retain a one-point observed prefix.
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
    if supersample != 1:
        canvas = canvas.resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(canvas, dtype=np.uint8).copy()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def prepare(root):
    root = Path(root)
    raw = root / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    manifest = {'classes': CLASSES, 'source': BASE_URL,
                'official_splits': True, 'truncation': False, 'files': {}}
    for label, name in enumerate(CLASSES):
        source = raw / (name + '.npz')
        if not source.exists():
            url = f'{BASE_URL}/{name}.npz'
            print('Downloading', url, flush=True)
            tmp = source.with_suffix('.npz.part')
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(source)
        info = {'sha256': sha256_file(source), 'label': label, 'splits': {}}
        # Google NPZs contain object arrays. Only load the trusted official files.
        with np.load(source, allow_pickle=True, encoding='latin1') as archive:
            for split, expected in COUNTS.items():
                sketches = archive[split]
                if len(sketches) != expected:
                    raise ValueError(f'{name}/{split}: {len(sketches)} != {expected}')
                lengths = np.asarray([len(s) for s in sketches], dtype=np.int64)
                if lengths.min() < 1:
                    raise ValueError(f'Empty sequence in {name}/{split}')
                for s in sketches:
                    s = np.asarray(s)
                    if s.ndim != 2 or s.shape[1] != 3 or not np.isfinite(s).all():
                        raise ValueError(f'Invalid stroke-3 in {name}/{split}')
                    if not np.isin(s[:, 2], [0, 1]).all():
                        raise ValueError(f'Invalid pen state in {name}/{split}')
                    if (s != np.rint(s)).any() or (s < -32768).any() or (s > 32767).any():
                        raise ValueError(f'Not losslessly storable as int16: {name}/{split}')
                dest = root / 'packed' / split / name
                dest.mkdir(parents=True, exist_ok=True)
                points = np.concatenate(sketches).astype(np.int16)
                offsets = np.r_[0, lengths.cumsum()]
                np.save(dest / 'points.npy', points)
                np.save(dest / 'offsets.npy', offsets)
                info['splits'][split] = {
                    'count': len(lengths), 'min_length': int(lengths.min()),
                    'max_length': int(lengths.max()), 'total_points': int(lengths.sum()),
                    'mean_length': float(lengths.mean()),
                }
        manifest['files'][name] = info
        print(f'[{label + 1}/20] {name}: official 70000/2500/2500 verified', flush=True)
    write_json(root / 'manifest.json', manifest)
    print('Data ready:', root.resolve(), flush=True)


class SketchStore:
    def __init__(self, root, split, limit_per_class=0):
        if split not in COUNTS:
            raise ValueError(split)
        self.root, self.split = Path(root), split
        self.manifest = json.loads((self.root / 'manifest.json').read_text())
        if self.manifest['classes'] != CLASSES:
            raise ValueError('Class label order differs')
        self.points, self.offsets, sizes = [], [], []
        self.total_points = 0
        for name in CLASSES:
            base = self.root / 'packed' / split / name
            pts = np.load(base / 'points.npy', mmap_mode='r')
            off = np.load(base / 'offsets.npy', mmap_mode='r')
            n = len(off) - 1
            if n != COUNTS[split]:
                raise ValueError(f'Incorrect split size: {name}/{split}')
            if limit_per_class:
                n = min(n, limit_per_class)
            self.points.append(pts)
            self.offsets.append(off)
            sizes.append(n)
            self.total_points += int(off[n])
        self.ends = np.cumsum(sizes)
        self.mean_length = self.total_points / len(self)

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        label = int(np.searchsorted(self.ends, index, side='right'))
        local = index - (int(self.ends[label - 1]) if label else 0)
        offsets = self.offsets[label]
        return self.points[label][offsets[local]:offsets[local + 1]], label


def preview(root, output, size=128):
    store = SketchStore(root, 'train', limit_per_class=1)
    sheet = Image.new('RGB', (10 * size, 20 * (size + 22)), 'white')
    draw = ImageDraw.Draw(sheet)
    for row in range(20):
        sequence, label = store[row]
        for step in range(1, 11):
            arr = render_prefix(sequence, prefix_count(len(sequence), step), size)
            y, x = row * (size + 22), (step - 1) * size
            sheet.paste(Image.fromarray(arr).convert('RGB'), (x, y + 22))
            draw.text((x + 3, y + 4), f'{CLASSES[label]} {step * 10}%', fill='black')
    sheet.save(output)
    print('Saved', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'preview'])
    parser.add_argument('--data', default='data')
    parser.add_argument('--output', default='preview.png')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.data)
    else:
        preview(args.data, args.output)
