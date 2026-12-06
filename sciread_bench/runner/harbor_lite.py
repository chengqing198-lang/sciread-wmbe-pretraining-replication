"""Offline runner. Untrusted editing programs execute in a pathless in-memory SQL VM."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from sciread_bench.runner.rewrites import rewrite

LIMIT=160000
ORACLE_HEADER="#!/bin/sh\nset -eu\nmkdir -p /workspace/submission\ncat > /workspace/submission/revised.md <<'SCIREAD_GOLD'\n"
SYSTEMS=('chopper_bot','buzzword_stripper_bot','fact_dropper_bot','unmodified_draft',
         'heuristic_short_prompt','detector_proxy','structural_rlvr')
SAFE_FUNCS={'replace','substr','substring','trim','ltrim','rtrim','upper','lower','length',
            'instr','coalesce','nullif','char','unicode','json_extract','rewrite'}


def checked_text(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size>LIMIT:
        raise ValueError('Expected a bounded regular text file')
    return path.read_text(encoding='utf-8')


def oracle(task):
    # Interpret the literal here-document subset of the distributed reference scripts.
    script=checked_text(task/'solution/solve.sh')
    end='\nSCIREAD_GOLD\n'
    if not script.startswith(ORACLE_HEADER) or not script.endswith(end):
        raise ValueError('Unsupported reference script')
    body=script[len(ORACLE_HEADER):-len(end)]
    if '\nSCIREAD_GOLD\n' in body:
        raise ValueError('Invalid literal boundary')
    return body+'\n'


def transform(query,draft,anchors,system,seed):
    if len(query)>8192:
        raise ValueError('Program exceeds its size budget')
    with closing(sqlite3.connect(':memory:')) as db:
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH,LIMIT)
        db.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH,48)
        db.setlimit(sqlite3.SQLITE_LIMIT_COMPOUND_SELECT,1)
        db.setlimit(sqlite3.SQLITE_LIMIT_VDBE_OP,2048)
        db.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED,0)
        db.execute('PRAGMA temp_store=MEMORY')
        calls=0
        def edit(text,name,k):
            nonlocal calls
            calls+=1
            if calls>5 or name not in SYSTEMS or not isinstance(k,int) or not 0<=k<5:
                raise ValueError('Invalid public editing operation')
            return rewrite(text,name,k)
        db.create_function('rewrite',3,edit)
        def authorize(action,first,second,schema,trigger):
            if action==sqlite3.SQLITE_SELECT or (action==sqlite3.SQLITE_FUNCTION and second in SAFE_FUNCS):
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY
        db.set_authorizer(authorize)
        deadline=time.monotonic()+20
        db.set_progress_handler(lambda:int(time.monotonic()>deadline),200)
        row=db.execute(query,dict(draft=draft,anchors=anchors,system=system,seed=seed)).fetchone()
        if not row or len(row)!=1 or not isinstance(row[0],str) or len(row[0].encode())>LIMIT:
            raise ValueError('Program must return one bounded text value')
        return row[0]


def run_task(task,system='unmodified_draft',seed=0,program=None,submission=None):
    task=Path(task).resolve(strict=True)
    # The controller releases the oracle literal only for the explicit positive control.
    literal=oracle(task) if system=='oracle' else submission
    with TemporaryDirectory(prefix='trial-',dir=Path(__file__).resolve().parent) as temp:
        base=Path(temp)
        with TemporaryDirectory(prefix='work_sandbox-',dir=base) as public:
            work=Path(public)
            for name in ('draft.md','anchors.json'):
                (work/name).write_text(checked_text(task/'environment/workspace'/name),encoding='utf-8')
            if literal is None:
                literal=transform(program or 'SELECT rewrite(:draft,:system,:seed)',
                    checked_text(work/'draft.md'),checked_text(work/'anchors.json'),system,seed)
            if not isinstance(literal,str) or len(literal.encode())>LIMIT:
                raise ValueError('Invalid submission')
            submitted=work/'submission/revised.md'
            submitted.parent.mkdir()
            submitted.write_bytes(literal.encode())
            payload=submitted.read_bytes()
        sealed=base/'grade_sandbox'
        shutil.copytree(task/'tests',sealed/'tests')
        answer=sealed/'submission/revised.md'
        answer.parent.mkdir()
        answer.write_bytes(payload)
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',
                 OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TEMP=str(sealed),TMP=str(sealed))
        proc=subprocess.run([sys.executable,'-B','tests/grade.py','submission/revised.md','output'],
                            cwd=sealed,env=env,timeout=180,check=True,capture_output=True)
        result=json.loads((sealed/'output/metrics.json').read_bytes())
        return result,literal


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',type=Path)
    g=parser.add_mutually_exclusive_group()
    g.add_argument('--system',choices=('oracle',*SYSTEMS),default='unmodified_draft')
    g.add_argument('--program',type=Path,help='Read-only SQL expression with :draft and :anchors inputs')
    g.add_argument('--submission',type=Path,help='Grade an existing Markdown answer')
    parser.add_argument('--seed',type=int,choices=range(5),default=0)
    a=parser.parse_args()
    result,_=run_task(a.task,a.system,a.seed,checked_text(a.program) if a.program else None,
                      checked_text(a.submission) if a.submission else None)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
