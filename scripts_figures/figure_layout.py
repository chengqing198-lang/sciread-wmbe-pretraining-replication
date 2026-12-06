"""Fixed-width journal figure canvas and deterministic export helpers."""
import hashlib
import io
import json
import os
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

PUB = Path(__file__).resolve().parents[1]
_cache = tempfile.TemporaryDirectory(prefix=".render-",dir=PUB)
for _setting in ("MPLCONFIGDIR","TMP","TEMP","TMPDIR"):
    os.environ[_setting] = _cache.name
tempfile.tempdir = _cache.name
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

WIDTH = 159.20 * 72 / 25.4
HEIGHT = dict(Fig1=468, Fig2=468, Fig3=468, Fig4=468, FigS1=540, FigS2=468)
COLORS = {"A":("#0072B2","#D55E00","#4A6572","#222222"),
          "B":("#1B6B63","#C45A3B","#3B6E9C","#7A8694"),
          "C":("#377EB8","#E66101","#2B8CBE","#636363")}
AUTHOR = "Chenchen Wang"
CONTACT = "0009-0005-4884-3861 | wangchengzhi22@mails.ucas.ac.cn"

FONT = "Arial" if any(f.name == "Arial" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"

plt.rcParams.update({"font.family":FONT,"pdf.fonttype":42,"ps.fonttype":42,"font.size":8.5,
    "axes.labelsize":10.5,"xtick.labelsize":9,"ytick.labelsize":9,"axes.labelpad":5,
    "font.weight":"normal","figure.facecolor":"#FFFFFF","axes.facecolor":"#FFFFFF",
    "text.color":"#222222","axes.labelcolor":"#222222","axes.edgecolor":"#222222",
    "axes.linewidth":.75,"axes.spines.top":False,"axes.spines.right":False,
    "xtick.color":"#222222","ytick.color":"#222222","xtick.major.size":3,
    "ytick.major.size":3,"xtick.major.width":.65,"ytick.major.width":.65,
    "xtick.major.pad":3,"ytick.major.pad":4,"savefig.bbox":None,"axes.formatter.useoffset":False})


@lru_cache(maxsize=None)
def table(num):
    folder = PUB/"tables"
    path, = folder.glob(f"table{num}_*.csv")
    receipt = json.loads((folder/"TABLES_AUDIT_RECEIPT.json").read_bytes())
    if hashlib.sha256(path.read_bytes()).hexdigest() != receipt["tables"][path.name]["sha256"]:
        raise ValueError(f"Table digest differs for {path.name}")
    return pd.read_csv(path)


def one(frame, **filters):
    for k,v in filters.items():
        frame = frame[frame[k].eq(v)]
    if len(frame) != 1:
        raise ValueError(f"Expected one estimate for {filters}, found {len(frame)}")
    return frame.iloc[0]


class Page:
    def __init__(self,name,style):
        self.h, self.style, self.colors = HEIGHT[name], style, COLORS[style]
        self.fig = plt.figure(figsize=(WIDTH/72,self.h/72),dpi=144)

    def text(self,x,y,s,size=8.5,**kw):
        return self.fig.text(x/WIDTH,1-y/self.h,s,fontsize=size,va="center",**kw)

    def header(self,y,letter,title,detail):
        self.text(10,y,letter if self.style=="B" else f"({letter})",12,weight="bold",gid="panel-tag")
        self.text(33,y,title,10.5,weight="bold",gid="panel-title")
        self.text(33,y+16,detail,color="#454B51")

    def ax(self,x,y,w,h):
        return self.fig.add_axes([x/WIDTH,1-(y+h)/self.h,w/WIDTH,h/self.h])

def pdf_bytes(fig):
    stream = io.BytesIO()
    fig.savefig(stream,format="pdf",facecolor="white",bbox_inches=None,
                metadata={"Author":AUTHOR,"Subject":CONTACT,"CreationDate":None})
    return stream.getvalue()


def rgb_image(fig):
    inches, dpi = fig.get_size_inches().copy(),fig.dpi
    try:
        fig.set_size_inches((np.rint(inches*600)+.001)/600)
        fig.set_dpi(600)
        fig.canvas.draw()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy())
    finally:
        fig.set_dpi(dpi)
        fig.set_size_inches(inches)


