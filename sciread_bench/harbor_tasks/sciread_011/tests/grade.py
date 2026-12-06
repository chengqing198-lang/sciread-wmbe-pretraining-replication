"""Offline verifier. Inputs are plain text; the protected ledger is built from source facts."""
from collections import Counter
import json
from pathlib import Path
import re
import sys
import numpy as np

from wmbe import WorkingMemoryBottleneckEvaluator
from wmbe.classical_baselines import WORD, sentences
from wmbe.wmbe_evaluator import entities

READER=WorkingMemoryBottleneckEvaluator()
QUANTITY=re.compile(r'(?<![\w.])[−-]?\d+(?:[,.]\d+)*(?:\s*(?:[%‰]|°[CF]\b|(?:kg|mg|µm|μm|nm|mm|cm|km|mV|Hz|kHz|MHz|GHz|mL|ms|kPa|MPa|m/s|km/h)\b))?(?!\w)',re.I)
CITE=re.compile(r'\[\s*\d+(?:\s*[,–−-]\s*\d+)*\s*\]|\b[A-Z][A-Za-zÀ-ž-]+\s+et\s+al\.,?\s*\(?\d{4}[a-z]?')
UNIT_BINDING=re.compile(r'(?<![\w.])([+−-]?\d+(?:[,.]\d+)*(?:[eE][+−-]?\d+)?)\s*'
    r'(kilomet(?:er|re)s?|met(?:er|re)s?|centimet(?:er|re)s?|millimet(?:er|re)s?|'
    r'kilograms?|grams?|feet|foot|ft|miles?|pounds?|lbs?|hours?|minutes?|seconds?|'
    r'years?|days?|degrees?|percent|MHz|GHz|kHz|Hz|MPa|kPa|Pa|mV|mL|mg|kg|'
    r'km|cm|mm|nm|[µμ]m|m|s|h)(?![A-Za-z])'
    r'((?:[/·](?:s|m|h|kg|cm|km)|[²³]|\^[23])*)',re.I)
STAT_SIGN=re.compile(r'\bp\s*(<=|>=|≤|≥|=|<|>)\s*(0?\.\d+)',re.I)
AUTHOR_CITE=re.compile(r'\((?:[A-Z][^()\n]{0,65}?,?\s+(?:19|20)\d{2}[a-z]?)(?:;\s*[^()\n]{2,65}?(?:19|20)\d{2}[a-z]?)*\)')


def bindings(text):
    out={standard(n+' '+u+s) for n,u,s in UNIT_BINDING.findall(text)}
    for op,n in STAT_SIGN.findall(text):
        out.add('p'+op.replace('≤','<=').replace('≥','>=')+str(float(n)))
    return out


def standard(value):
    return re.sub(r'\s+','',value.lower()).replace('−','-').replace('μ','µ')


def measurements(text):
    return {standard(v) for v in QUANTITY.findall(text)}


def ledger(draft,gold,explicit=(),adapt=False):
    gs=list(sentences(gold))
    allowed=measurements(draft)|measurements(gold)
    required=sorted(measurements(gold) if not adapt else set())
    facts=[]
    for q in required:
        choices=[sorted(entities(s)) for s in gs if q in measurements(s)]
        facts.append({'quantity':q,'contexts':choices})
    return dict(facts=facts,allowed=sorted(allowed),bindings=sorted(bindings(gold)&bindings(draft)),
                citations=sorted(set(CITE.findall(gold))|set(AUTHOR_CITE.findall(gold))),
                explicit=list(explicit))


def conservation(text,book):
    sents=list(sentences(text))
    indexed=[(measurements(s),entities(s)) for s in sents]
    missing=[]
    for fact in book['facts']:
        if not any(fact['quantity'] in q and any(not keys or bool(set(keys)&terms) for keys in fact['contexts'])
                   for q,terms in indexed):
            missing.append(fact['quantity'])
    for fact in book['explicit']:
        if not any(all(re.search(p,s,re.I) for p in fact['patterns']) for s in sents):
            missing.append(fact['name'])
    absent=sorted(set(book['citations'])-(set(CITE.findall(text))|set(AUTHOR_CITE.findall(text))))
    missing.extend(sorted(set(book['bindings'])-bindings(text)))
    novel=sorted(measurements(text)-set(book['allowed']))
    return not (missing or absent or novel),{'missing':missing,'citations_missing':absent,'new_quantities':novel}


def terminal(text):
    nodes=[entities(s) for s in sentences(text)]
    # Edges point from an earlier mention to a later mention of the same entity.
    if len(nodes)<2 or not nodes[-1]:
        return 0
    return sum(bool(terms & nodes[-1]) for terms in nodes[:-1])


def grade(text,config):
    facts,details=conservation(text,config['ledger'])
    m=READER.evaluate(text)
    delta=config['draft_friction']-m['wmbe_friction_load']
    slots=m['slot_retention_rate']
    capacity=(not m['boundaries'] or slots+1e-9>=config['retention_floor'])
    incoming=terminal(text)
    lengths=[len(WORD.findall(s)) for s in sentences(text)]
    document_iqr=float(np.ptp(np.quantile(lengths,[.25,.75]))) if lengths else 0.
    counts=len(WORD.findall(text))
    gates=dict(gate0=facts and counts>=30,working_memory=bool(delta>1e-5 and capacity),
               cadence=bool(document_iqr>=4 and m['staccato_noise_penalty']<.45),
               terminal_dag=bool(incoming>=1 and not m['recency_slot_pollution']))
    return dict(reward=float(all(gates.values())),gates=gates,friction_reduction=delta,
                retention_floor=config['retention_floor'],terminal_incoming=incoming,
                words=counts,document_sent_len_iqr=document_iqr,conservation=details,**m)


def main():
    import os
    tests=Path(__file__).resolve().parent
    native=len(sys.argv)==1
    submission=Path('/workspace/submission/revised.md') if native else Path(sys.argv[1])
    out=Path('/logs/verifier') if native else Path(sys.argv[2])
    out.mkdir(parents=True,exist_ok=True)
    valid=submission.is_file() and not submission.is_symlink() and submission.stat().st_size<=160000
    try:
        txt=submission.read_text(encoding='utf-8') if valid else ''
    except UnicodeError:
        txt=''
    result=grade(txt,json.loads((tests/'ledger.json').read_bytes()))
    (out/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (out/'reward.txt').write_text(str(result['reward']),encoding='ascii')


if __name__=='__main__':
    main()
