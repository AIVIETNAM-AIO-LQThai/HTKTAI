"""Canonical source contracts. JSON-safe dataclasses; IDs are private, never model input."""
from dataclasses import dataclass, field, asdict
from typing import Literal

State = Literal['present', 'empty']

@dataclass
class Value:
    state: State
    display_value: str | None
    raw_value: str | int | None = None
    empty_style: str = 'blank'

@dataclass
class Label:
    text: str
    expression_id: str = ''
    transforms: list[str] = field(default_factory=list)
    sense_id: str = ''

@dataclass
class Entity:
    entity_id: str
    concept_id: str
    roles: list[str]
    attributes: dict[str, str | int] = field(default_factory=dict)

@dataclass
class Field:
    node_id: str
    concept_id: str
    entity_ref: str
    label: Label
    value: Value
    qualifiers: list[str] = field(default_factory=list)
    type: Literal['field'] = 'field'

@dataclass
class Region:
    node_id: str
    region_type: str
    lines: list[str]
    type: Literal['region'] = 'region'

@dataclass
class Decoration:
    node_id: str
    decoration_type: str
    text: str
    type: Literal['decoration'] = 'decoration'

@dataclass
class Column:
    column_id: str
    concept_id: str
    label: Label

@dataclass
class Row:
    row_id: str
    entity_ref: str
    cells: dict[str, Value]

@dataclass
class Table:
    node_id: str
    concept_id: str
    title: Label
    columns: list[Column]
    rows: list[Row]
    type: Literal['table'] = 'table'

@dataclass
class Section:
    node_id: str
    heading: Label
    entity_ref: str
    role: str
    children: list['Node']
    type: Literal['section'] = 'section'

Node = Field | Region | Decoration | Table | Section

@dataclass
class Computation:
    computation_id: str
    left_node: str
    table_node: str
    column_id: str
    operation: str = 'equals_sum'

@dataclass
class Document:
    document_id: str
    base_doc_id: str
    family_id: str
    domain: str
    profile: str
    register: str
    seed: int
    entities: list[Entity]
    nodes: list[Node]
    relationships: list[dict] = field(default_factory=list)
    computations: list[Computation] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    schema_version: str = '1.0'
    language: str = 'vi'

    def to_dict(self) -> dict:
        return asdict(self)

@dataclass
class Request:
    request_id: str
    mode: str
    schema: dict
    bindings: list[dict]

@dataclass
class Annotation:
    target: dict
    groundings: list[dict]


def walk(nodes: list[Node]):
    for node in nodes:
        yield node
        if isinstance(node, Section):
            yield from walk(node.children)


def from_dict(data: dict) -> Document:
    """Restore exported canonical documents, including typed node trees."""
    def parse_node(n: dict) -> Node:
        n = dict(n)
        kind = n.pop('type')
        if kind == 'field':
            return Field(**{**n, 'label': Label(**n['label']), 'value': Value(**n['value'])})
        if kind == 'region':
            return Region(**n)
        if kind == 'decoration':
            return Decoration(**n)
        if kind == 'section':
            return Section(**{**n, 'heading': Label(**n['heading']), 'children': [parse_node(x) for x in n['children']]})
        if kind == 'table':
            columns = [Column(**{**x, 'label': Label(**x['label'])}) for x in n['columns']]
            rows = [Row(**{**x, 'cells': {k: Value(**v) for k, v in x['cells'].items()}}) for x in n['rows']]
            return Table(**{**n, 'title': Label(**n['title']), 'columns': columns, 'rows': rows})
        raise ValueError(f'Unsupported node type: {kind}')
    return Document(**{**data, 'entities': [Entity(**x) for x in data['entities']], 'nodes': [parse_node(x) for x in data['nodes']], 'computations': [Computation(**x) for x in data['computations']]})
