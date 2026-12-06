#!/bin/sh
set -eu
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
python -B /tests/grade.py
