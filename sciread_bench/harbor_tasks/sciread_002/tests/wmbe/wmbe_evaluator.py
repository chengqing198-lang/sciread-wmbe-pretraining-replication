"""Six-sentence sequential reader with four persistent, recency-weighted entities."""
from collections import Counter
from functools import lru_cache
from itertools import islice
from pathlib import Path
import json
import math
import re

import numpy as np
from .classical_baselines import WORD, sentences

HERE = Path(__file__).resolve().parent
VOCAB = {k: frozenset(v) for k, v in json.loads((HERE/'vocab.json').read_text()).items()}
GENERIC = frozenset("""overall these findings highlight highlights highlighted importance important
broader broad implications insights insight future research work collectively together results
finding findings conclusion study studies demonstrates significant significance framework approach
contributes understanding further avenues potential notable interesting context evidenceTaken
provide provides suggest suggests observations reported illustrate illustrates valuable remarkable
observed obtained given using used revealed showed significant general overall understanding""".lower().split())
EXCLUDED = VOCAB['CLOSED'] | VOCAB['VERBS'] | VOCAB['STOP'] | GENERIC
TOKEN = re.compile(WORD.pattern + r'|[^\s]')
NUMBER = re.compile(r'(?<!\d)[+−-]?\d+(?:[.,]\d+)*(?:[eE][+−-]?\d+)?(?:\s*[%‰])?')
NOMINAL = re.compile(r'(?:tion|sion|ment|ness|ity|ance|ence)$')
PARTICIPLE = re.compile(r'''(?:^|[,;:—–])\s*["'“‘(]*\b[a-z]+ing\b''', re.I)
HOLLOW = re.compile(r'^(?:overall|collectively|taken together|in conclusion|together[, ]|these (?:results|findings))', re.I)
ERF = np.vectorize(math.erf, otypes=[float])


def entities(sentence):
    return {w for w in WORD.findall(sentence.lower()) if len(w) >= 3 and
            any(c.isalpha() for c in w) and w not in EXCLUDED}


def channels(s):
    words = WORD.findall(s)
    n = len(words)
    lower = [w.lower() for w in words]
    chain = run = pairs = depth = 0
    for t in TOKEN.findall(s.lower()):
        noun = (any(c.isalpha() for c in t) and t not in VOCAB['CLOSED'] and
                t not in VOCAB['VERBS'] and not t.endswith('ed') and
                (not t.endswith('es') or t in VOCAB['ES_NOUNS']))
        run = run + 1 if noun else 0
        chain = max(chain, run)
        if t == '(':
            depth += 1
        if t == ')' and depth:
            pairs += 1
            depth -= 1
    nom = sum(len(w)>=7 and bool(NOMINAL.search(w)) for w in lower) + len(PARTICIPLE.findall(s))
    acr = sum(w.isupper() and sum(c.isalpha() for c in w)>=2 for w in words)
    return [n/25, n<=16, 0, sum(map(len, words))/(7*n), chain/5, nom/n,
            20*len(re.findall('[,;—–]',s))/n, 20*(len(NUMBER.findall(s))+pairs)/n,
            20*acr/n, 20*sum(w in VOCAB['SUBORDINATE'] for w in lower)/n,
            20*sum(w in VOCAB['PREPOSITIONS'] for w in lower)/n, 0]


@lru_cache(maxsize=1)
def weights():
    with np.load(HERE/'encoder.npz', allow_pickle=False) as file:
        return {k:file[k] for k in file}


def sentence_states(chunk):
    w = weights()
    x = np.asarray([channels(s) for s in chunk], dtype=np.float32).T.copy()
    n = np.rint(25*x[0])
    x[2,1:] = np.diff(n)/(n[1:]+n[:-1]+1)
    x[11] = np.linspace(0,1,len(chunk))
    x = (x-w['mean'])/w['scale']
    h = w['projection.weight'][:,:,0] @ x + w['projection.bias'][:,None]
    for i, dilation in enumerate((1,2,4,8,16)):
        key = f'blocks.{i}.'
        filt = w[key+'conv.weight']
        z = filt[:,:,1] @ h + w[key+'conv.bias'][:,None]
        if dilation < h.shape[1]:
            z[:,dilation:] += filt[:,:,0] @ h[:,:-dilation]
            z[:,:-dilation] += filt[:,:,2] @ h[:,dilation:]
        scale = w[key+'norm.weight']/np.sqrt(w[key+'norm.running_var']+1e-5)
        z = (z-w[key+'norm.running_mean'][:,None])*scale[:,None] + w[key+'norm.bias'][:,None]
        h = h + (.5*z*(1+ERF(z/math.sqrt(2)))).astype(np.float32)
    return h


def rhythm(chunk):
    sizes = np.array([len(WORD.findall(s)) for s in chunk])
    iqr = float(np.ptp(np.quantile(sizes,[.25,.75])))
    anchor = np.mean(sizes<=16)
    elaboration = (sizes>=20)&(sizes<=28)
    steps = np.abs(np.diff(sizes))
    contrast = min(1.,2*math.sqrt(anchor*elaboration.mean()))
    transitions = np.mean(np.abs(np.diff(elaboration.astype(int)))) if steps.size else 0.
    states = sentence_states(chunk)
    variation = float(np.abs(np.diff(states,axis=1)).mean()) if steps.size else 0.
    learned = variation/(variation+float(np.abs(states).mean())+1e-8)
    run = longest = 0
    for size in sizes:
        run = run+1 if 20<=size<=32 else 0
        longest = max(longest,run)
    blur = (.55*max(0.,1-iqr/8) + .45*max(0.,longest-2)/4) if steps.size else 0.
    short = np.mean(sizes<=16)
    noise = float(short*(1-min(iqr/10,1))) if len(sizes)>=3 and short>.72 else 0.
    signal = .48*contrast + .24*transitions + .28*learned
    return float(signal/(1+blur+noise)), float(blur), noise, iqr


class WorkingMemoryBottleneckEvaluator:
    W = 6
    K = 4

    def evaluate(self, text):
        return self.evaluate_sentences(sentences(text))

    def evaluate_sentences(self, stream):
        reader = (s for s in stream if WORD.search(s))
        memory = {}
        snr = blur = noise = iqr = misses = retention = polluted = 0.
        count = boundaries = total_sent = 0
        for chunk in iter(lambda: list(islice(reader,self.W)), []):
            sets = [entities(s) for s in chunk]
            if count:
                opening = sets[0]
                hits = len(opening & memory.keys())
                retention += hits/max(1,sum(k!='' for k in memory))
                misses += 1-hits/max(1,min(self.K,len(opening)))
                boundaries += 1
            a,b,c,d = rhythm(chunk)
            snr += a*len(chunk)
            blur += b*len(chunk)
            noise += c*len(chunk)
            iqr += d*len(chunk)
            total_sent += len(chunk)
            salience = Counter({k:v*math.exp(-len(chunk)/3) for k,v in memory.items() if k})
            for i, words in enumerate(sets):
                value = math.exp((i+1-len(chunk))/3) * (1.65 if i==len(chunk)-1 else 1.)
                for w in sorted(words):
                    salience[w] += value
            hollow = bool(HOLLOW.search(chunk[-1])) and not sets[-1]
            if hollow:
                salience[''] = max(salience.values(),default=0.)+1.
            memory = dict(sorted(salience.items(),key=lambda kv:(-kv[1],kv[0]))[:self.K])
            polluted += hollow
            count += 1
        n = max(total_sent,1)
        surprise = misses/max(1,boundaries)
        retention /= max(1,boundaries)
        poll = polluted/max(1,count)
        snr,blur,noise = snr/n,blur/n,noise/n
        friction = min(1.,.30*(1-snr)+.22*blur+.26*noise+.13*surprise+.09*poll) if count else 1.
        return dict(wmbe_ease_score=1-friction, wmbe_friction_load=friction,
                    chunk_integration_surprise=surprise,slot_retention_rate=retention,
                    recency_pollution_rate=poll,recency_slot_pollution=int(polluted),
                    rhythm_snr=snr,staccato_noise_penalty=noise,blur_penalty=blur,
                    sent_len_iqr=iqr/n,chunk_count=count,boundaries=boundaries)


if __name__ == '__main__':
    import sys
    print(json.dumps(WorkingMemoryBottleneckEvaluator().evaluate(sys.stdin.read()),indent=2))
