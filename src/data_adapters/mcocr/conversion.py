"""Conservative source-derived candidates, not visually verified labels."""
import re
from collections import defaultdict
from src.data_generation.normalization import strip_accents

DATE = r'\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}'
TIME = r'\d{1,2}:\d{2}(?::\d{2})?'
DATETIME = rf'(?:{DATE}(?:[ \t]*[-–]?[ \t]*{TIME}(?:\s*(?:AM|PM|SA|CH))?)?|{TIME}[ \t]*[-–]?[ \t]*{DATE})'
MONEY = r'(?:[0-9]+(?:[., ]\d+)*)(?:\s*(?:VND|VNĐ|đ|₫|d))?'
TOTAL_LABEL = r'(?:tong\s+(?:tien\s+phai\s+t\.?\s*toan|tien\s+phai\s+thanh\s+toan|so\s+tien\s+thanh\s+toan|so\s+thanh\s+toan|thanh\s+toan|tien\s+thanh\s+toan|tien|cong(?:\s*\(da gom vat\))?)|tien\s+thanh\s+toan|khach\s+phai\s+tra|thanh\s+toan|tong)'


def fold(text):
    return strip_accents(text).lower()


def strip_prefix(text, pattern):
    # Accent folding preserves indices for the NFC strings in the original CSV.
    m = re.match(pattern, fold(text))
    return text[m.end():].strip() if m else text


def joined(segments, prefix):
    parts = [(s, strip_prefix(s.text, prefix)) for s in segments]
    parts = [(s, t) for s, t in parts if t and not re.fullmatch(r'[:.\- ]+', t)]
    if not parts:
        return None
    parts.sort(key=lambda st: (st[0].cy, st[0].bbox[0]))
    for (a, _), (b, _) in zip(parts, parts[1:]):
        ax, ay, aw, ah = a.bbox
        bx, by, bw, bh = b.bbox
        # Do not concatenate separated blocks or competing same-line values.
        if not (0.45 * min(ah, bh) <= b.cy-a.cy <= 2.5 * max(ah, bh) and min(ax+aw, bx+bw) > max(ax, bx)):
            return None
    return ' '.join(t for _, t in parts)


def timestamp(segments):
    values = []
    for s in segments:
        t = s.text
        if re.search(r'\b(?:vao|ra|den|bat dau|ket thuc)\b', fold(t)):
            return None, 'ambiguous_temporal_role'
        t = strip_prefix(t, r'^(?:ngay\s+(?:ban|giao dich)|ngay\s*[/ ]\s*gio|ngay|thoi gian(?: giao dich)?|date|time)\s*[:：]?\s*')
        if not t:
            continue
        if not re.fullmatch(DATETIME, t, re.I):
            return None, 'unrecognized_timestamp'
        values.append(t)
    if len(set(values)) != 1:
        return None, 'missing_or_multiple_timestamps'
    t = values[0]
    return (('transaction_datetime' if re.search(TIME, t) else 'transaction_date', t), None)


def total(segments):
    values, anchors, unknown = [], [], []
    for s in segments:
        t = s.text.strip()
        label = re.match(rf'^{TOTAL_LABEL}(?:\s*[:：]\s*|\s+|$)', fold(t))
        if label:
            rest = t[label.end():].strip()
            if not rest:
                anchors.append(s)
            elif re.fullmatch(MONEY, rest, re.I):
                values.append((s, rest, True))
            else:
                unknown.append(t)
        elif re.fullmatch(MONEY, t, re.I):
            values.append((s, t, False))
        elif t:
            unknown.append(t)
    # An explicit final-total label can resolve competing standalone payment amounts.
    matched = []
    for s, value, inline in values:
        if inline or any(abs(s.cy-a.cy) <= 0.75*max(s.bbox[3], a.bbox[3]) and s.bbox[0] >= a.bbox[0]+a.bbox[2]*0.8 for a in anchors):
            matched.append(value)
    if len(set(matched)) == 1:
        return matched[0], None
    if matched or anchors or unknown or len(set(v for _, v, _ in values)) != 1:
        return None, 'ambiguous_or_unsupported_total'
    return values[0][1], None


def extract(segments):
    grouped = defaultdict(list)
    for s in segments:
        grouped[s.category].append(s)
    fields, issues = {}, {}
    for category, concept, prefix in [
        ('SELLER', 'seller_name', r'^(?:ten\s+(?:cua hang|dai ly|nguoi ban)|seller)\s*(?::\s*|$)'),
        ('ADDRESS', 'seller_address', r'^(?:dia chi(?: dai ly| cua hang)?|d\s*[/\.]?\s*c|address)\s*(?::\s*|$)')]:
        if category not in grouped:
            continue
        value = joined(grouped[category], prefix)
        if value:
            fields[concept] = value
        else:
            issues[concept] = 'missing_or_ambiguous_lines'
    if grouped['TIMESTAMP']:
        result, issue = timestamp(grouped['TIMESTAMP'])
        if result:
            fields[result[0]] = result[1]
        else:
            issues['timestamp'] = issue
    if grouped['TOTAL_COST']:
        value, issue = total(grouped['TOTAL_COST'])
        if value:
            fields['total_amount'] = value
        else:
            issues['total_amount'] = issue
    return fields, issues
