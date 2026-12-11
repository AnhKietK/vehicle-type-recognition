"""Prepare a balanced four-class split from the official MIO-TCD tar archive."""

import argparse
import csv
import hashlib
import io
import random
import tarfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "motorcycle": "motorcycle",
    "car": "car",
    "single_unit_truck": "truck",
    "bus": "bus",
}
IMAGE_DIR = Path("data/processed/mio-tcd")
MANIFEST = Path("data/splits.csv")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def read_archive_index(archive):
    """Match source IDs in the ground truth to regular files in train/."""
    ground_truth = None
    train_members = {}
    for member in archive:
        path = PurePosixPath(member.name)
        if not member.isfile():
            continue
        if path.name == "gt_train.csv":
            with archive.extractfile(member) as source:
                ground_truth = source.read().decode("utf-8-sig")
        elif "train" in path.parts[:-1] and path.suffix.lower() in IMAGE_EXTENSIONS:
            if path.stem in train_members:
                raise ValueError(f"Duplicate image ID in train/: {path.stem}")
            train_members[path.stem] = member

    if ground_truth is None or not train_members:
        raise ValueError("Expected gt_train.csv and images in train/ in a Classification tar.")

    candidates = {label: [] for label in LABELS.values()}
    missing = Counter()
    for row in csv.reader(io.StringIO(ground_truth)):
        if not row:
            continue
        image_id, source_label = (cell.strip() for cell in row)
        if source_label not in LABELS:
            continue
        label = LABELS[source_label]
        member = train_members.get(PurePosixPath(image_id).stem)
        if member is None:
            missing[label] += 1
        else:
            candidates[label].append(member)
    return candidates, missing


def fingerprint(payload):
    with Image.open(io.BytesIO(payload)) as image:
        image.verify()
    with Image.open(io.BytesIO(payload)) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        digest = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes()).digest()
        gray = rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
        difference_hash = 0
        for row in range(8):
            for column in range(8):
                index = row * 9 + column
                difference_hash = (difference_hash << 1) | (gray[index] > gray[index + 1])
        thumbnail = rgb.resize((16, 16), Image.Resampling.LANCZOS).tobytes()
    return digest, difference_hash, thumbnail


class DuplicateFilter:
    def __init__(self):
        self.exact = set()
        self.buckets = defaultdict(list)

    def check(self, digest, difference_hash, thumbnail):
        if digest in self.exact:
            return "exact_duplicate"
        # Two hashes at distance <= 3 share at least one of four 16-bit bands.
        bands = [(i, (difference_hash >> (16 * i)) & 0xFFFF) for i in range(4)]
        for band in bands:
            for other_hash, other_thumbnail in self.buckets[band]:
                if (difference_hash ^ other_hash).bit_count() > 3:
                    continue
                error = sum(abs(a - b) for a, b in zip(thumbnail, other_thumbnail))
                if error <= 10 * len(thumbnail):
                    return "near_duplicate"
        self.exact.add(digest)
        for band in bands:
            self.buckets[band].append((difference_hash, thumbnail))
        return "accepted"


def select_images(archive, candidates, per_class, rng, stats):
    selected = {}
    duplicates = DuplicateFilter()
    # Give the smallest classes first choice when copies appear under multiple labels.
    for label in sorted(candidates, key=lambda label: (len(candidates[label]), label)):
        members = sorted(candidates[label], key=lambda member: member.name)
        rng.shuffle(members)
        selected[label] = []
        print(f"Checking {label} ({len(members):,} candidates)", flush=True)
        for member in members:
            if len(selected[label]) == per_class:
                break
            with archive.extractfile(member) as source:
                payload = source.read()
            try:
                image_fingerprint = fingerprint(payload)
            except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
                stats[label]["invalid"] += 1
                continue
            outcome = duplicates.check(*image_fingerprint)
            stats[label][outcome] += 1
            if outcome == "accepted":
                selected[label].append((member, payload))
    return selected


def atomic_write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        temp_path.write_bytes(payload)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def split_sizes(count):
    weights = (70, 15, 15)
    sizes = [count * weight // 100 for weight in weights]
    remaining = count - sum(sizes)
    by_remainder = sorted(range(3), key=lambda i: -(count * weights[i] % 100))
    for i in by_remainder[:remaining]:
        sizes[i] += 1
    return sizes


def publish(output_root, selected, count, rng):
    manifest = io.StringIO(newline="")
    writer = csv.writer(manifest, lineterminator="\n")
    writer.writerow(["image_path", "label", "split"])
    sizes = split_sizes(count)
    for label in LABELS.values():
        samples = selected[label][:count]
        rng.shuffle(samples)
        start = 0
        for split, size in zip(("train", "val", "test"), sizes):
            for member, payload in samples[start:start + size]:
                source_name = PurePosixPath(member.name)
                relative_path = IMAGE_DIR / label / source_name.name
                atomic_write(output_root / relative_path, payload)
                writer.writerow([relative_path.as_posix(), label, split])
            start += size
    atomic_write(output_root / MANIFEST, manifest.getvalue().encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/raw/MIO-TCD-Classification.tar")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--per-class", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(split_sizes(args.per_class)) < 1:
        parser.error("--per-class must allow at least one image in each split (minimum 5)")
    if not args.archive.is_file():
        parser.error(f"Classification archive not found: {args.archive}")

    stats = defaultdict(Counter)
    try:
        print(f"Indexing {args.archive.name}", flush=True)
        with tarfile.open(args.archive, "r:") as archive:
            candidates, missing = read_archive_index(archive)
            selected = select_images(archive, candidates, args.per_class, random.Random(args.seed), stats)
    except (tarfile.TarError, OSError, ValueError) as error:
        parser.exit(1, f"Could not prepare MIO-TCD: {error}\n")

    count = min(map(len, selected.values()))
    sizes = split_sizes(count)
    if min(sizes) < 1:
        parser.exit(1, f"Only {count} usable images in the smallest class. Cannot fill all splits.\n")
    if count < args.per_class:
        print(f"Using {count} per class to keep the four classes balanced.")
    publish(args.output_root, selected, count, random.Random(args.seed))
    for label in LABELS.values():
        print(
            f"{label}: candidates={len(candidates[label])}, missing={missing[label]}, "
            f"checked={sum(stats[label].values())}, invalid={stats[label]['invalid']}, "
            f"exact_duplicate={stats[label]['exact_duplicate']}, "
            f"near_duplicate={stats[label]['near_duplicate']}, "
            f"selected={count}, train/val/test={sizes[0]}/{sizes[1]}/{sizes[2]}"
        )
    print(f"Wrote {args.output_root / MANIFEST} ({count * len(LABELS)} images, seed={args.seed})")


if __name__ == "__main__":
    main()
