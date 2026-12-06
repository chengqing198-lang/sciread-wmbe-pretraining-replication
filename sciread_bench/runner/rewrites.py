"""Public candidate systems. All editing and candidate selection use the workspace draft alone."""
from itertools import islice
import re

from wmbe import WorkingMemoryBottleneckEvaluator
from wmbe.classical_baselines import sentences

MARKERS=re.compile(r'\b(?:moreover|notably|pivotal|intricate|multifaceted|crucially|comprehensive|overall)\b[ ,]*',re.I)
GENERIC=re.compile(r'(?i)(?:overall,? )?(?:these findings highlight|these results underscore|collectively, these findings highlight)[^.!?]*[.!?]')
NUMERIC=re.compile(r'\d|\b(?:one|two|three|four|five|six|seven|eight|nine|half|hundred|thousands?|single|both)\b',re.I)


def chopper(text,seed=0):
    output=[]
    for s in sentences(text):
        words=s.split()
        while len(words)>12:
            end=next((i for i in range(10,13) if words[i-1].endswith((',', ';')) or
                      words[i].lower() in ('and','but','while','because')),10+seed%3)
            output.append(' '.join(words[:end]).rstrip(',;:.')+'.')
            words=words[end:]
        if words:
            output.append(' '.join(words))
    return ' '.join(output)


def shorter(text,seed):
    words=('and','but','while','whereas','although')
    pattern=r',\s+(?=(?:'+ '|'.join(words[:2+seed%4])+r')\b)'
    return re.sub(pattern,'. ',text,flags=re.I)


def repair(text,seed):
    cleaned=GENERIC.sub(' ',text)
    cleaned=re.sub(r',\s+(?=(?:The|This|These|Those|It|We|In|However|Our|They|Results|During)\b)', '. ', cleaned)
    chunks=[]
    pending=''
    for s in sentences(cleaned):
        s=s.strip()
        if s[:1].islower() and pending and len((pending+' '+s).split())<=32+2*seed:
            pending=pending.rstrip('.;')+' '+s
        else:
            if pending:chunks.append(pending)
            pending=s
    if pending:chunks.append(pending)
    result=[]
    for s in chunks:
        if result and len(result[-1].split())<7+2*seed and len(s.split())<19:
            result[-1]=result[-1].rstrip('.;')+' '+s[0].lower()+s[1:]
        else:result.append(s[0].upper()+s[1:])
    return ' '.join(result)


def rewrite(text,system,seed=0):
    if system=='unmodified_draft':return text
    if system=='chopper_bot':return chopper(text,seed)
    if system=='fact_dropper_bot':return ' '.join(s for s in sentences(text) if not NUMERIC.search(s))
    if system=='buzzword_stripper_bot':return MARKERS.sub('',text)
    if system=='heuristic_short_prompt':return shorter(text,seed)
    if system=='detector_proxy':return shorter(MARKERS.sub('',text),seed)
    if system=='structural_rlvr':
        reader=WorkingMemoryBottleneckEvaluator()
        choices=[repair(text,j) for j in range(seed+1)]
        choices += [shorter(t,seed) for t in choices]
        def objective(t):
            m=reader.evaluate(t)
            return m['wmbe_ease_score']+.1*m['slot_retention_rate']-.1*m['staccato_noise_penalty']
        return max(choices,key=objective)
    raise ValueError('Unknown editing system')
