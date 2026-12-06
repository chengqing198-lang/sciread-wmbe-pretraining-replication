"""Dual-scale structural reader with train-only calibration for two behavioral outcomes."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
import re
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wmbe.classical_baselines import WORD, sentences, syllables
from wmbe.wmbe_evaluator import EXCLUDED, HOLLOW, VOCAB, channels, sentence_states

GRID = tuple(product((0.30, 0.80), (0.45, 0.85), (3, 4, 5)))
BRIDGE = re.compile(r"^(?:(?:and|but|yet|so|because|although|though|while|whereas|however|therefore|thus|hence|moreover|nevertheless|furthermore|consequently|instead|similarly|conversely|meanwhile|also)\b|for (?:example|instance|this reason)\b|as a result\b|in (?:contrast|addition|particular)\b|on the other hand\b|that is\b)", re.I)
PRONOUN = re.compile(r"^(?:this|these|those|it|such|they|that|he|she)\b", re.I)
FEATURES = ("unbridged_transition_rate","anaphoric_ambiguity_rate","micro_staccato_burst",
            "micro_rhythm_alternation","intra_sentence_decoding_load","macro_retrieval_surprise",
            "recency_slot_pollution","macro_block_continuity","dag_sink_grounding")
SIGNS = np.array([1,1,1,-1,1,1,1,-1,-1])
HEADS = {"regressions":"wmbe_v1_regression_risk","gaze_ms_word":"wmbe_v1_gaze_duration_load"}
count_syllables = lru_cache(maxsize=32768)(syllables)

@dataclass
class Document:
    terms: list
    bridges: list
    pronouns: list
    hollow: list
    stable: dict

def prepare(text):
    """Encode paragraphs once. Only recurrence, closed classes and shape enter the model."""
    terms, bridges, pronouns, hollow, lengths, decoding, slices, sequence = [], [], [], [], [], [], [], []
    for paragraph in re.split(r"\n\s*\n",text):
        start=len(sequence)
        for sent in sentences(paragraph):
            words=WORD.findall(sent.lower())
            if not words:
                continue
            possible=[w for w in words if len(w)>=3 and w not in EXCLUDED and any(c.isalpha() for c in w)]
            unique=tuple(dict.fromkeys(possible))
            first=sent.lstrip(" \t\n\"'“‘([")
            sequence.append(sent)
            terms.append(unique)
            bridges.append(bool(BRIDGE.match(first)))
            pronouns.append(bool(PRONOUN.match(first)))
            hollow.append(bool(HOLLOW.match(first)) and not unique)
            n=len(words)
            lengths.append(n)
            c=channels(sent)
            cost=sum(w in VOCAB["SUBORDINATE"] for w in words)
            depth=peak=0
            for token in re.findall(r"\w+|[(),;]",sent.lower()):
                if token=="(" or token in VOCAB["SUBORDINATE"]:
                    depth+=1
                    peak=max(peak,depth)
                elif token in (")",",",";"):
                    depth=max(0,depth-1)
            content=possible or words
            char=np.mean([len(w) for w in content])
            syl=np.mean([count_syllables(w) for w in content])
            decoding.append(np.mean([min(1,c[4]/2), min(1,peak/3),min(1,cost*6/n),
                min(1,char/10),min(1,syl/4),min(1,n/45)]))
        if start<len(sequence):
            slices.append((start,len(sequence)))
    n=len(lengths)
    size=np.array(lengths,dtype=float)
    staccato=alternation=0.
    if n>1:
        states=sentence_states(sequence)
        change=np.abs(np.diff(states,axis=1)).mean()
        learned=change/(change+np.abs(states).mean()+1e-8)
        small=size<=12
        staccato=float(np.mean(small[1:] & small[:-1]))
        axis=(size<=16).astype(int)-((size>=20)&(size<=32)).astype(int)
        switches=np.mean(axis[1:]*axis[:-1]==-1)
        contrast=np.mean(np.abs(np.diff(size))/(size[:-1]+size[1:]))
        alternation=float((contrast+switches+learned)/3)
    grounding=[]
    for a,b in slices:
        if b-a<2:
            continue
        reachable=set(terms[a])
        connected=False
        for item in terms[a+1:b]:
            connected=bool(reachable.intersection(item))
            if connected:
                reachable.update(item)
        grounding.append(connected)
    blocks=[]
    if n:
        shapes=np.column_stack([np.minimum(size/45,1),decoding,size<=16])
        blocks=[v.mean(axis=0) for v in np.array_split(shapes,min(n,16))]
    continuity=1-float(np.abs(np.diff(blocks,axis=0)).mean()) if len(blocks)>1 else 0.
    fixed=dict(sentences=n,paragraphs=len(slices),micro_boundaries=max(0,n-1),macro_boundaries=max(0,(n-1)//6),
        block_count=len(blocks),grounding_opportunities=len(grounding),
        micro_staccato_burst=staccato,micro_rhythm_alternation=alternation,
        intra_sentence_decoding_load=float(np.mean(decoding)) if n else 0.,
        macro_block_continuity=continuity,dag_sink_grounding=float(np.mean(grounding)) if grounding else 0.)
    return Document(terms,bridges,pronouns,hollow,fixed)

def measure(doc,micro_decay=.3,macro_decay=.45,slots=4,rho=1.65):
    if slots not in (3,4,5) or not 0<micro_decay<=1 or not 0<macro_decay<=1 or rho<=0:
        raise ValueError("Invalid memory parameters")
    missed=ambiguous=polluted=0
    surprise=[]
    macro={}
    previous=[]
    for t,terms in enumerate(doc.terms):
        if t:
            scores=Counter()
            for age,items in enumerate(reversed(previous)):
                for j,w in enumerate(items):
                    scores[w]+=micro_decay**age*(2 if j==0 else 1)/(1+j/12)
            hits=bool(set(terms).intersection(w for w,_ in scores.most_common(slots)))
            missed+=not(hits or doc.bridges[t])
            ambiguous+=doc.pronouns[t] and (len(previous[-1])>=3 or not hits)
        previous=(previous+[terms])[-2:]
        if t%6==0:
            if t:
                remembered=[w for w in macro if w]
                surprise.append(1-len(set(terms).intersection(remembered))/max(1,min(4,len(terms))))
            episode=Counter({w:s for w,s in macro.items() if w})
        closing=t%6==5 or t==len(doc.terms)-1
        for w in list(episode):
            episode[w]*=macro_decay
        for w in terms:
            episode[w]+=rho if closing else 1
        if closing:
            if doc.hollow[t]:
                polluted+=1
                episode[""]=max(episode.values(),default=0)+1
            macro=dict(episode.most_common(4))
    f=dict(doc.stable)
    denom=max(1,f["micro_boundaries"])
    f.update(unbridged_transition_rate=missed/denom,anaphoric_ambiguity_rate=ambiguous/denom,
        macro_retrieval_surprise=float(np.mean(surprise)) if surprise else 0.,
        recency_slot_pollution=polluted/max(1,(f["sentences"]+5)//6))
    # Normalize only over observed opportunities, with equal domain weighting.
    domains=[]
    if f["micro_boundaries"]:
        # Bounded cadence SNR, S/(S+N). Signal is burst-free transitions plus
        # alternation. Noise is their complements, so S+N is exactly two.
        cadence_signal_share=(1-f["micro_staccato_burst"]+f["micro_rhythm_alternation"])/2
        domains.extend([(2-f["unbridged_transition_rate"]-f["anaphoric_ambiguity_rate"])/2,
                        cadence_signal_share])
    if f["macro_boundaries"]:
        domains.append((2-f["macro_retrieval_surprise"]-f["recency_slot_pollution"]+f["macro_block_continuity"])/3)
    if f["grounding_opportunities"]:
        domains.append(f["dag_sink_grounding"])
    if f["sentences"]:
        domains.append(1-f["intra_sentence_decoding_load"])
    f["wmbe_v1_clarity_score"]=float(np.mean(domains)) if domains else 0.
    return f

class DualScaleWMBE:
    def __init__(self, calibration=None):
        p=ROOT/"eye_tracking/calibration.json"
        self.calibration=json.loads(p.read_text(encoding="utf8")) if calibration is None else calibration
        if set(self.calibration)!=set(HEADS):
            raise ValueError("Both fitted behavioral heads are required")

    def evaluate(self,text):
        doc=prepare(text)
        selected={}
        features=[]
        result={}
        for target,name in HEADS.items():
            model=self.calibration[target]
            cfg=tuple(model["memory"])
            if cfg not in selected:
                selected[cfg]=measure(doc,*cfg)
            f=selected[cfg]
            values=np.array([f[k] for k in FEATURES])
            y=float(model["intercept"]+np.dot(values,model["weights"]))
            result[name]=float(np.clip(y,0,1)) if target=="regressions" else max(0.,y)
            features.append(f)
        return {**{k:float(np.mean([v[k] for v in features])) for k in features[0]},**result}
