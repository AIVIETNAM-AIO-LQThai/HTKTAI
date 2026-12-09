"""Image-level annotations, with a separate explicitly reviewed override route."""
import random
from src.data_generation.normalization import compact, normalize_key, strict_loads

ALIASES = {
    'seller_name': ('ten_cua_hang', 'ten_don_vi_ban', 'ten_nguoi_ban', 'seller_name'),
    'seller_address': ('dia_chi_cua_hang', 'dia_chi_nguoi_ban', 'dc_cua_hang', 'seller_address'),
    'transaction_datetime': ('ngay_gio_giao_dich', 'thoi_gian_giao_dich', 'ngay_gio_ban', 'transaction_datetime'),
    'transaction_date': ('ngay_giao_dich', 'ngay_ban', 'transaction_date'),
    'total_amount': ('tong_tien', 'tong_thanh_toan', 'tong_so_tien', 'total_amount'),
}


def guided_annotations(fields, count, seed):
    rng = random.Random(seed)
    result, seen = [], set()
    if not fields:
        return result
    for attempt in range(count * 12):
        concepts = list(fields)
        if attempt:
            concepts = rng.sample(concepts, rng.randint(1, len(concepts)))
        target = {}
        for concept in concepts:
            aliases = ALIASES[concept]
            key = rng.choices(aliases, weights=[3]*(len(aliases)-1)+[1])[0]
            if attempt and concept in ('seller_name', 'seller_address') and attempt % 3 == 0:
                target.setdefault('cua_hang', {})['ten' if concept == 'seller_name' else 'dia_chi'] = fields[concept]
            else:
                target[key] = fields[concept]
        schema = {k: {x: 'string | null' for x in v} if isinstance(v, dict) else 'string | null' for k, v in target.items()}
        signature = compact(schema)
        if signature not in seen:
            result.append({'task': 'part1_schema_guided', 'schema': schema, 'ground_truth': target})
            seen.add(signature)
        if len(result) == count:
            break
    return result


def validate_guided(schema, target):
    if isinstance(schema, dict):
        if not schema or not isinstance(target, dict) or set(schema) != set(target):
            raise ValueError('schema_target_keys_mismatch')
        for key in schema:
            validate_guided(schema[key], target[key])
    elif isinstance(schema, list):
        if len(schema) != 1 or not isinstance(schema[0], dict) or not isinstance(target, list):
            raise ValueError('invalid_table_schema_or_target')
        for row in target:
            validate_guided(schema[0], row)
    elif schema in ('string', 'string | null'):
        if not isinstance(target, str) and not (target is None and schema == 'string | null'):
            raise ValueError('invalid_scalar_target')
    elif schema == 'boolean':
        if not isinstance(target, bool):
            raise ValueError('invalid_boolean_target')
    else:
        raise ValueError('unsupported_schema_type')


def validate_induction(target):
    if not isinstance(target, dict):
        raise ValueError('induction_root_not_object')
    for key, value in target.items():
        if not key or normalize_key(key) != key:
            raise ValueError('unnormalized_induction_key')
        if isinstance(value, dict):
            validate_induction(value)
        elif isinstance(value, list):
            for row in value:
                validate_induction(row)
        elif not (value is None or isinstance(value, str)):
            raise ValueError('invalid_induction_scalar')


def read_reviews(path):
    if path is None:
        return {}
    reviews = {}
    with path.open(encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip():
                continue
            row = strict_loads(line)
            image_id = row['source_image_id']
            if image_id in reviews:
                raise ValueError(f'Duplicate review: {image_id}')
            reviews[image_id] = row
    return reviews


def apply_review(fields, review):
    if not review:
        return fields, []
    if review.get('verified') is not True:
        return fields, []
    # Explicitly supplied fields replace all source candidates; omitted fields are unknown.
    fields = review.get('fields', fields)
    if not isinstance(fields, dict) or any(k not in ALIASES or not isinstance(v, str) or not v.strip() for k, v in fields.items()):
        raise ValueError('invalid_reviewed_fields')
    extra = []
    for ann in review.get('guided', []):
        if not isinstance(ann['schema'], dict):
            raise ValueError('guided_schema_root_not_object')
        validate_guided(ann['schema'], ann['ground_truth'])
        extra.append({'task': 'part1_schema_guided', 'schema': ann['schema'], 'ground_truth': ann['ground_truth']})
    if review.get('induction_complete') is True:
        target = review['induction']
        validate_induction(target)
        extra.append({'task': 'part2_schema_induction', 'schema': None, 'ground_truth': target})
    return fields, extra
