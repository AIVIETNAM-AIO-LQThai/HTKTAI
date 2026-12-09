"""Read independent visual reviews and inventory the original image folders."""
from pathlib import Path
from src.data_generation.normalization import strict_loads

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}


def inventory(raw):
    raw = Path(raw)
    images = {}
    for folder in ('train_images', 'val_images'):
        outer = raw / folder
        for directory in (outer, outer / folder):
            if directory.is_dir():
                for path in sorted(directory.iterdir()):
                    if path.is_file() and path.suffix.lower() in EXTENSIONS:
                        images[path.relative_to(raw).as_posix()] = path
    return images


def read_reviews(path):
    reviews = {}
    with Path(path).open(encoding='utf-8-sig') as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = strict_loads(line)
            name = row['image'].replace('\\', '/')
            parts = name.split('/')
            if (len(parts) not in (2, 3) or parts[0] not in ('train_images', 'val_images')
                or (len(parts) == 3 and parts[1] != parts[0])
                or any(p in ('', '.', '..') or ':' in p for p in parts)
                or Path(name).suffix.lower() not in EXTENSIONS):
                raise ValueError(f'Invalid image path at review line {number}: {name}')
            if name in reviews:
                raise ValueError(f'Duplicate review image: {name}')
            if not isinstance(row['nodes'], list) or not isinstance(row.get('issues', []), list):
                raise ValueError(f'Invalid nodes/issues at line {number}')
            reviews[name] = row
    return reviews
