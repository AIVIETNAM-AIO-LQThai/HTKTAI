"""Compile semantic schema requests and literal induction from the same review."""
import json
import random
from pathlib import Path
from src.data_generation.normalization import compact
from .conversion import REGIONS, children, induction, key, scalar, table_data, prepare_nodes

PART1 = 'part1_schema_guided'
PART2 = 'part2_schema_induction'
STRING = 'string | null'

# Explicit semantic aliases; do not equate prices, payment, change and totals.
ALIASES = {
    'seller_name': 'ten_cua_hang ten_don_vi_ban ten_nguoi_ban',
    'seller_address': 'dia_chi_cua_hang dc_cua_hang dia_chi_nguoi_ban',
    'seller_branch': 'chi_nhanh ten_chi_nhanh',
    'branch_phone': 'sdt_chi_nhanh dien_thoai_chi_nhanh',
    'transaction_datetime': 'ngay_gio_giao_dich thoi_gian_giao_dich ngay_gio_ban',
    'transaction_date': 'ngay_giao_dich ngay_ban',
    'transaction_time': 'gio_giao_dich gio_ban',
    'receipt_number': 'so_hoa_don so_hd',
    'checkout_counter': 'quay_thanh_toan quay',
    'sales_employee_id': 'ma_nhan_vien_ban_hang ma_nvbh',
    'sales_employee_name': 'ten_nhan_vien_ban_hang',
    'cashier_id': 'ma_thu_ngan', 'cashier_name': 'ten_thu_ngan nhan_vien_thu_ngan',
    'employee_name': 'ten_nhan_vien', 'customer_name': 'ten_khach_hang ho_ten_khach',
    'customer_address': 'dia_chi_khach_hang', 'membership_id': 'ma_the_thanh_vien id_thanh_vien',
    'product_description': 'mo_ta_hang_hoa mo_ta_san_pham',
    'product_name': 'ten_san_pham ten_hang', 'product_code': 'ma_san_pham ma_hang',
    'quantity': 'so_luong sl', 'unit_of_measure': 'don_vi_tinh dvt',
    'quantity_with_unit': 'so_luong_kem_don_vi', 'unit_price': 'don_gia gia_mot_don_vi',
    'line_amount': 'thanh_tien tien_dong_hang', 'registered_price': 'gia_dang_ky',
    'selling_price': 'gia_ban', 'original_price': 'gia_goc', 'listed_price': 'gia_niem_yet',
    'row_number': 'stt so_thu_tu', 'subtotal': 'tong_tien_hang cong_tien_hang',
    'total_amount': 'tong_thanh_toan tong_tien tong_cong', 'total_quantity': 'tong_so_luong tong_sl',
    'discount_amount': 'tien_giam_gia so_tien_chiet_khau', 'discount_rate': 'ty_le_chiet_khau phan_tram_giam_gia',
    'customer_payment': 'tien_khach_tra', 'cash_tendered': 'tien_mat_khach_dua tien_khach_dua',
    'cash_payment': 'thanh_toan_tien_mat tien_mat', 'change_amount': 'tien_tra_lai tien_thua',
    'card_payment': 'thanh_toan_the tien_the', 'loyalty_payment': 'thanh_toan_diem',
    'points_earned': 'diem_tich_luy diem_tich', 'current_points': 'diem_hien_tai',
    'redeemed_points': 'diem_da_dung', 'membership_tier': 'hang_thanh_vien',
    'fax_number': 'fax so_fax', 'tax_amount': 'tien_thue', 'tax_rate': 'thue_suat',
    'amount_in_words': 'so_tien_bang_chu tien_bang_chu', 'table_number': 'so_ban ban',
    'product_table': 'hang_hoa danh_sach_san_pham chi_tiet_hang',
    'service_table': 'danh_sach_dich_vu', 'payment_summary': 'chi_tiet_thanh_toan',
    'cash_denominations': 'menh_gia_tien_mat', 'cash_denomination_table': 'menh_gia_tien_mat',
}
# Only explicitly reviewed equivalent concepts are canonicalized; roles remain separate.
EQUIVALENT = {'merchant_name': 'seller_name', 'merchant_address': 'seller_address',
              'fax': 'fax_number', 'tax_id': 'tax_code', 'subtotal_amount': 'subtotal',
              'unit': 'unit_of_measure'}


def load_aliases(path=None):
    aliases = {k: v.split() for k, v in ALIASES.items()}
    if path and Path(path).is_file():
        for concept, spec in json.loads(Path(path).read_text(encoding='utf-8')).items():
            canonical = EQUIVALENT.get(concept, concept)
            aliases.setdefault(canonical, []).extend(spec.get('schema_expressions', []))
    return aliases


def candidates(node, aliases, label=None):
    concept = node.get('concept')
    if not concept or not isinstance(concept, str):
        return [key(label)] if key(label) else []
    concept = EQUIVALENT.get(concept, concept)
    role = node.get('role')
    if concept == 'phone_number' and role in ('seller', 'customer', 'agent', 'cardholder'):
        qualifier = {'seller':'cua_hang', 'customer':'khach_hang', 'agent':'dai_ly', 'cardholder':'chu_the'}[role]
        return [f'sdt_{qualifier}', f'dien_thoai_{qualifier}', f'{role}_phone_number']
    if role and role.startswith('product_row_'):
        # A row-specific field must not masquerade as a bill-wide scalar.
        return []
    options = aliases.get(concept, []) + [concept]
    if not aliases.get(concept) and key(label):
        options.insert(0, key(label))
    return list(dict.fromkeys(key(v) for v in options if key(v)))


def guided(nodes, aliases, rng, subset=False):
    target, schema = {}, {}
    def add(options, spec, value):
        available = [a for a in options if a not in target]
        if not available:
            return
        name = rng.choice(available)
        schema[name], target[name] = spec, value
    entries = []
    for node in nodes:
        kind = node['type']
        if kind == 'header':
            entries.extend(('scalar', p) for p in node['parts'] if p.get('state') != 'absent')
        elif kind == 'field' and node.get('state') != 'absent':
            entries.append(('scalar', node))
        elif kind in ('table', 'section', 'title', 'footer'):
            entries.append((kind, node))
    groups = {}
    for kind, node in entries:
        if kind == 'scalar':
            identity = (EQUIVALENT.get(node.get('concept'), node.get('concept')), node.get('role'))
            groups.setdefault(identity, []).append(node)
    if subset and len(entries) > 1:
        entries = rng.sample(entries, rng.randint(1, max(1, len(entries)-1)))
    for kind, node in entries:
        if kind == 'scalar':
            identity = (EQUIVALENT.get(node.get('concept'), node.get('concept')), node.get('role'))
            group = groups[identity]
            if len(group) > 1:
                label = key(node.get('label'))
                if label and sum(key(n.get('label')) == label for n in group) == 1:
                    add([label], STRING, scalar(node))
                elif len({scalar(n) for n in group}) == 1:
                    if node is group[0]:
                        add(candidates(node, aliases, node.get('label')), STRING, scalar(node))
                continue
            add(candidates(node, aliases, node.get('label')), STRING, scalar(node))
        elif kind in ('title', 'footer'):
            value = scalar(node)
            if value is not None:
                add([REGIONS[kind]], STRING, value)
        elif kind == 'section':
            sub_schema, sub_target = guided(children(node), aliases, rng, subset)
            if sub_schema:
                add([key(node.get('label', node.get('title')))], sub_schema, sub_target) if key(node.get('label', node.get('title'))) else None
        elif kind == 'table':
            columns, rows = table_data(node)
            selected = list(range(len(columns)))
            if subset and len(selected) > 1:
                selected = sorted(rng.sample(selected, rng.randint(1, len(selected))))
            row_schema, bindings = {}, {}
            for i in selected:
                options = [a for a in candidates(columns[i], aliases, columns[i].get('label')) if a not in row_schema]
                if options:
                    name = rng.choice(options)
                    row_schema[name], bindings[name] = STRING, i
            if row_schema:
                options = candidates(node, aliases, node.get('title'))
                add(options, [row_schema], [{name: row[i] for name, i in bindings.items()} for row in rows])
    return schema, target


def validate_guided(schema, target):
    if isinstance(schema, dict):
        if not schema or not isinstance(target, dict) or set(schema) != set(target):
            raise ValueError('Schema/target keys mismatch')
        for k in schema:
            validate_guided(schema[k], target[k])
    elif isinstance(schema, list):
        if len(schema) != 1 or not isinstance(target, list):
            raise ValueError('Invalid table schema or target')
        for row in target:
            validate_guided(schema[0], row)
    elif schema == STRING:
        if target is not None and not isinstance(target, str):
            raise ValueError('Invalid scalar target')
    else:
        raise ValueError('Unsupported schema type')


def compile_review(review, aliases, count=2, seed=42, unnamed_product_key='hang_hoa'):
    rng = random.Random(f'{seed}:{review["image"]}')
    diagnostics = []
    nodes = prepare_nodes(review['nodes'], diagnostics)
    target = induction(nodes, diagnostics, unnamed_product_key)
    annotations = [{'id': 1, 'task': PART2, 'schema': None, 'ground_truth': target}]
    seen = set()
    for attempt in range(count * 20):
        if len(annotations) == count + 1:
            break
        schema, target = guided(nodes, aliases, rng, subset=bool(attempt % 2))
        if not schema:
            if nodes:
                continue
            name = rng.choice(['tong_thanh_toan', 'so_hoa_don', 'ten_cua_hang'])
            schema, target = {name: STRING}, {name: None}
        validate_guided(schema, target)
        signature = json.dumps(schema, sort_keys=True, ensure_ascii=False)
        if signature in seen:
            continue
        seen.add(signature)
        annotations.append({'id': len(annotations)+1, 'task': PART1, 'schema': schema, 'ground_truth': target})
    return annotations, diagnostics
