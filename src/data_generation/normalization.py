import json
import re
import unicodedata


def normalize_key(text: str) -> str:
    text = text.strip().lower().replace('đ', 'd')
    text = ''.join(c for c in unicodedata.normalize('NFD', text) if unicodedata.category(c) != 'Mn')
    return re.sub(r'[^a-z0-9]+', '_', text).strip('_')


def strip_accents(text: str) -> str:
    return ''.join(c for c in unicodedata.normalize('NFD', text.replace('đ', 'd').replace('Đ', 'D')) if unicodedata.category(c) != 'Mn')


def compact(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def unique_object(pairs):
    result = {}
    for k, v in pairs:
        if not k or k in result:
            raise ValueError(f'Empty or duplicate key: {k!r}')
        result[k] = v
    return result


def strict_loads(text: str):
    def invalid(value):
        raise ValueError(f'Invalid JSON constant: {value}')
    obj = json.loads(text, object_pairs_hook=unique_object, parse_constant=invalid)
    if not isinstance(obj, dict):
        raise ValueError('Root must be a JSON object')
    return obj
