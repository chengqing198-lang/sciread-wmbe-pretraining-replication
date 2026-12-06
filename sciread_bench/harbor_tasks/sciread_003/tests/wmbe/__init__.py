import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

from .wmbe_evaluator import WorkingMemoryBottleneckEvaluator
