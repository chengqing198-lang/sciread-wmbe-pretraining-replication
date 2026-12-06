"""Apply the same conservation, memory, cadence and grounding gates to submitted text."""
import hashlib
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
os.environ["CUDA_VISIBLE_DEVICES"]=""
sys.path.insert(0,str(ROOT))
from wmbe_v1.dualscale_wmbe import DualScaleWMBE
from sciread_bench.runner.grading import grade as grade_legacy
READER=DualScaleWMBE()
def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()
def measure_submission(draft,text,config,start=None):
    old=grade_legacy(text,config)
    ref=READER.evaluate(draft) if start is None else start
    result=READER.evaluate(text)
    delta=result["wmbe_v1_clarity_score"]-ref["wmbe_v1_clarity_score"]
    capacity=not old["boundaries"] or old["slot_retention_rate"]+1e-9>=config["retention_floor"]
    return dict(gate0=old["gates"]["gate0"],cadence=old["gates"]["cadence"],terminal_dag=old["gates"]["terminal_dag"],
        capacity=capacity,changed=" ".join(draft.split())!=" ".join(text.split()),clarity_gain=delta,
        regression_change=result["wmbe_v1_regression_risk"]-ref["wmbe_v1_regression_risk"],
        gaze_change=result["wmbe_v1_gaze_duration_load"]-ref["wmbe_v1_gaze_duration_load"],
        source_sha256=sha(draft),submission_sha256=sha(text),**result)
def apply_gates(row,threshold):
    memory=bool(row["changed"] and row["capacity"] and row["clarity_gain"]>threshold)
    return dict(working_memory=memory,reward=int(memory and row["gate0"] and row["cadence"] and row["terminal_dag"]))
if __name__=="__main__":
    payload=json.load(sys.stdin)
    result=measure_submission(payload["draft"],payload["text"],payload["config"])
    result.update(apply_gates(result,payload["threshold"]))
    print(json.dumps(result))
