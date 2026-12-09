"""Project literal, visible document structure into Part 2."""
from copy import deepcopy
import re
from src.data_generation.normalization import normalize_key

REGIONS = {'title': 'document_title', 'header': 'header_info', 'footer': 'footer_note'}


def key(label):
    return normalize_key(label) if isinstance(label, str) else ''


def scalar(node):
    state = node.get('state', 'present')
    if state not in ('present', 'empty', 'unreadable', 'uncertain', 'absent'):
        raise ValueError(f'Unknown field state: {state}')
    value = node.get('value')
    if value is not None and not isinstance(value, str):
        raise ValueError(f'Expected string or null: {value!r}')
    return value if state == 'present' and value and value.strip() else None


def children(node):
    return node.get('children', node.get('nodes', []))


def table_data(node):
    columns, rows = node['columns'], node['rows']
    if not isinstance(columns, list) or not isinstance(rows, list):
        raise ValueError('Invalid table columns or rows')
    for row in rows:
        if not isinstance(row, list) or len(row) != len(columns):
            raise ValueError('Table dimension mismatch')
        if any(v is not None and not isinstance(v, str) for v in row):
            raise ValueError('Table cells must be strings or null')
    return columns, rows


def put(target, name, value, diagnostics, path):
    if name not in target:
        target[name] = value
    elif target[name] != value:
        # A flat JSON object cannot represent two distinct values under one key.
        target[name] = None
        diagnostics.append(f'conflicting_literal_key: {path}{name}')


def induction(nodes, diagnostics, unnamed_product_key='hang_hoa', path='', root=True):
    target = {}
    for node in nodes:
        kind = node['type']
        if kind in REGIONS:
            if not root:
                diagnostics.append(f'nested_reserved_region: {path}{kind}')
                continue
            if kind == 'header':
                parts = [scalar(p) for p in node['parts']]
                value = ' '.join(p for p in parts if p is not None)
            else:
                value = scalar(node)
            if value:
                name = REGIONS[kind]
                target[name] = ' '.join(filter(None, (target.get(name), value)))
        elif kind == 'field':
            name = key(node.get('label'))
            if name and node.get('state') != 'absent':
                if name in REGIONS.values():
                    diagnostics.append(f'reserved_key_collision: {path}{name}')
                    continue
                put(target, name, scalar(node), diagnostics, path)
        elif kind == 'section':
            name = key(node.get('label', node.get('title')))
            if name and name not in REGIONS.values():
                put(target, name, induction(children(node), diagnostics, unnamed_product_key, path+name+'.', False), diagnostics, path)
            else:
                diagnostics.append(f'unlabelled_or_reserved_section: {path}')
        elif kind == 'table':
            columns, rows = table_data(node)
            name = key(node.get('title'))
            named_columns = [(i, key(c.get('label'))) for i, c in enumerate(columns) if key(c.get('label'))]
            if not name and node.get('concept') == 'product_table' and named_columns:
                name = unnamed_product_key or ''
            if not name or name in REGIONS.values():
                diagnostics.append(f'unnamed_or_reserved_table: {path}{node.get("concept")}')
                continue
            result = []
            for i, row in enumerate(rows):
                item = {}
                for j, label in named_columns:
                    put(item, label, row[j], diagnostics, f'{path}{name}[{i}].')
                if item:
                    result.append(item)
            put(target, name, result, diagnostics, path)
        else:
            raise ValueError(f'Unsupported node type: {kind}')
    return target


def prepare_nodes(nodes, diagnostics):
    """Attach explicitly indexed supplemental fields to their logical product rows."""
    nodes = deepcopy(nodes)
    for node in nodes:
        if node['type'] == 'section':
            node['children'] = prepare_nodes(children(node), diagnostics)
        elif node['type'] == 'table' and node.get('state') == 'uncertain':
            diagnostics.append('table_uncertainty_not_cell_localized')
    tables = [n for n in nodes if n['type'] == 'table' and n.get('concept') == 'product_table']
    result = []
    for node in nodes:
        match = re.fullmatch(r'product_row_(\d+)', node.get('role') or '')
        if node['type'] != 'field' or not match:
            result.append(node)
            continue
        i = int(match[1]) - 1
        if len(tables) != 1 or not 0 <= i < len(tables[0]['rows']):
            diagnostics.append('unresolved_product_row_association')
            continue
        table = tables[0]
        columns, rows = table_data(table)
        spec = {'label': node.get('label'), 'concept': node.get('concept')}
        if spec not in columns:
            columns.append(spec)
            for row in rows:
                row.append(None)
        j = columns.index(spec)
        value = scalar(node)
        if rows[i][j] is not None and rows[i][j] != value:
            rows[i][j] = None
            diagnostics.append('conflicting_supplemental_value')
        else:
            rows[i][j] = value
    return result
