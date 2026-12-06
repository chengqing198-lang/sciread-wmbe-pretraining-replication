"""Deterministic English formulas. Count fragments and retain scientific decimals."""
import math
import re

WORD = re.compile(r"(?:[^\W\d_]|\d+(?:[.,]\d+)*)+")
ENDS = re.compile(r'''(?P<protected>(?i:\b(?:et\s+al|figs?|eqs?|sec|vs|cf|ca|approx|spp?|var|dr|prof|no)\.|\b(?:i\.e\.|e\.g\.))|\b[A-Z]\.(?=\s+[A-Z][a-z])|(?<=\d)\.(?=\d))|(?P<end>[.!?]+(?:["'”’)\]]+)?(?=\s|$))''')


def sentences(text):
    start = 0
    for match in ENDS.finditer(text):
        if match.lastgroup == 'end':
            part = text[start:match.end()].strip()
            start = match.end()
            if WORD.search(part):
                yield part
    tail = text[start:].strip()
    if WORD.search(tail):
        yield tail


def syllables(word):
    w = re.sub('[^a-z]', '', word.lower())
    groups = len(re.findall('[aeiouy]+', w))
    if w.endswith('e') and not re.search('[^aeiouy]le$', w):
        groups -= 1
    return max(1, groups)


def scores(text):
    words = [w.lower() for w in WORD.findall(text)]
    n, s = len(words), sum(1 for _ in sentences(text))
    if not n:
        return dict.fromkeys(NAMES, 0.)
    syl = list(map(syllables, words))
    length = n / max(s, 1)
    avg = sum(syl) / n
    complex_words = sum(x >= 3 for x in syl)
    chars = sum(map(len, words))
    letters = sum(c.isalpha() for w in words for c in w)
    return dict(zip(NAMES, (206.835 - 1.015*length - 84.6*avg,
        .39*length + 11.8*avg - 15.59, .4*(length + 100*complex_words/n),
        1.043*math.sqrt(complex_words*30/max(s, 1)) + 3.1291,
        .0588*100*letters/n - .296*100*s/n - 15.8,
        4.71*chars/n + .5*length - 21.43, length, len(set(words))/n)))


NAMES = ('flesch_reading_ease','flesch_kincaid_grade','gunning_fog','smog_index',
         'coleman_liau','automated_readability_index','mean_sentence_words','lexical_ttr')


def flesch_reading_ease(text): return scores(text)[NAMES[0]]
def flesch_kincaid_grade(text): return scores(text)[NAMES[1]]
def gunning_fog(text): return scores(text)[NAMES[2]]
def smog_index(text): return scores(text)[NAMES[3]]
def coleman_liau(text): return scores(text)[NAMES[4]]
def automated_readability_index(text): return scores(text)[NAMES[5]]
def mean_sentence_words(text): return scores(text)[NAMES[6]]
def lexical_ttr(text): return scores(text)[NAMES[7]]
