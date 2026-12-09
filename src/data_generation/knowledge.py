import json
from pathlib import Path
from .models import Label
from .normalization import normalize_key, strip_accents

class Knowledge:
    def __init__(self, root: Path):
        def load(name):
            return json.loads((root / f'{name}.json').read_text(encoding='utf-8'))
        self.concepts = load('concepts')
        self.lexicon = load('lexicon')
        self.relationships = load('relationships')
        self.patterns = load('expression_patterns')
        self.families = load('document_families')
        self.pools = load('value_pools')
        self.by_concept = {}
        for entry in self.lexicon:
            for sense in entry['senses']:
                if sense['concept_id'] not in self.concepts:
                    raise ValueError(f'Unknown sense: {sense}')
                self.by_concept.setdefault(sense['concept_id'], []).append((entry, sense))
        for family in self.families:
            ids = family['root_fields'] + family['absent_candidates']
            ids += [c for s in family['sections'] for c in s['fields']]
            ids += family['table']['columns'] if family['table'] else []
            for cid in ids:
                if cid not in self.concepts or 'value_type' not in self.concepts[cid]:
                    raise ValueError(f'Invalid field concept {cid}')
        for rel in self.relationships:
            if rel['source'] not in self.concepts or rel['target'] not in self.concepts:
                raise ValueError(f'Unknown concept in relation {rel}')

    def label(self, cid, rng, register, placement='field_label', forbidden=()):
        choices = [(e,s) for e,s in self.by_concept[cid] if placement in s['placements'] and normalize_key(e['surface']) not in forbidden]
        preferred = [(e,s) for e,s in choices if register in s['registers']]
        if not choices:
            raise ValueError(f'No distinct label for {cid}')
        e,s = rng.choice(preferred or choices)
        text, transforms = e['surface'], []
        if cid == 'phone_number' and placement == 'field_label' and text in ('Điện thoại','SĐT','SDT') and rng.random()<.12:
            text = rng.choice(self.patterns['field_label'][cid]).format(attribute=text)
            transforms.append('qualify_contact')
        if 'remove_diacritics' in s['transforms'] and rng.random()<.12:
            text=strip_accents(text); transforms.append('remove_diacritics')
        if 'uppercase' in s['transforms'] and rng.random()<.13:
            text=text.upper(); transforms.append('uppercase')
        if normalize_key(text) in forbidden: text, transforms=e['surface'], []
        return Label(text,e['expression_id'],transforms,cid)

    def alias(self,cid,rng,forbidden=(),prefer_different=None):
        choices=[a for a in self.concepts[cid]['schema_expressions'] if a not in forbidden]
        if prefer_different: choices=[a for a in choices if a!=prefer_different] or choices
        if not choices: raise ValueError(f'No distinct schema alias for {cid}')
        return rng.choice(choices)
