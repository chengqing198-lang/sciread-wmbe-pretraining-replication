import itertools
from math import floor, ceil
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.colors import to_rgb
from matplotlib.text import Text
from matplotlib.transforms import Bbox
import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pairs(boxes):
    return [(a, b) for (a, x), (b, y) in itertools.combinations(boxes, 2)
            if x.fully_overlaps(y)]


def geometry_mask(fig, artists):
    w, h = fig.canvas.get_width_height()
    target = RendererAgg(w, h, fig.dpi)
    for artist in artists:
        if artist.get_visible():
            artist.draw(target)
    return np.asarray(target.buffer_rgba())[:, :, 3].copy()


def ink_in_box(mask, bbox):
    h, w = mask.shape
    # Round outwards to include boundary pixels as a conservative clearance test.
    x0, x1 = max(0, floor(bbox.x0)), min(w, ceil(bbox.x1))
    y0, y1 = max(0, floor(h-bbox.y1)), min(h, ceil(h-bbox.y0))
    return bool(np.any(mask[y0:y1, x0:x1]))


def check_renderer(fig, name, style, dpi):
    if dpi == 600:
        fig.set_size_inches((np.rint(fig.get_size_inches()*dpi)+.001)/dpi)
    fig.set_dpi(dpi)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    texts = [a for a in fig.findobj(Text) if a.get_visible() and a.get_text().strip()]
    boxes = [(t.get_text(), t.get_window_extent(rend)) for t in texts]
    tags = [t for t in texts if t.get_gid() == "panel-tag"]
    titles = [t for t in texts if t.get_gid() == "panel-title"]
    letters = "ab"
    require([t.get_text() for t in tags] == [i if style == "B" else f"({i})" for i in letters], "Panel tags")
    require(all(t.get_fontsize()==12 and t.get_weight()=="bold" for t in tags), "Panel tag ladder")
    require(len(titles) == len(letters) and all(len(t.get_text().split())<=4 and
            t.get_fontsize()==10.5 and t.get_weight()=="bold" and
            t.get_text().strip() for t in titles), "Panel titles")
    require(min(t.get_fontsize() for t in texts) >= 8.5, "Type floor")
    require(to_rgb(fig.get_facecolor()) == (1, 1, 1), "Page color")
    graphics = list(fig.artists)
    axes_ink = []
    for ax in fig.axes:
        require(not any(ax.spines[k].get_visible() for k in ("top", "right")), "Boxed axis")
        require(to_rgb(ax.get_facecolor()) == (1, 1, 1), "Axis background")
        graphics.extend(ax.lines)
        graphics.extend(ax.collections)
        graphics.extend(ax.patches)
        graphics.extend(ax.artists)
        axes_ink.extend(ax.spines.values())
        for axis in (ax.xaxis, ax.yaxis):
            if axis.label.get_text():
                require(axis.label.get_fontsize()==10.5, "Axis label size")
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if tick.label1.get_text():
                    require(tick.label1.get_fontsize()==9, "Tick size")
                axes_ink.extend([tick.tick1line, tick.tick2line, tick.gridline])
    for t in texts:
        if t.get_gid() == "axis-label":
            require(t.get_fontsize()==10.5, "Shared axis label size")
    mark_mask = geometry_mask(fig, graphics)
    axis_mask = geometry_mask(fig, axes_ink)
    trouble = {
        "text_text": pairs(boxes),
        "text_marker_or_line": [s for s,b in boxes if ink_in_box(mark_mask, b)],
        "text_axis": [s for s,b in boxes if ink_in_box(axis_mask, b)],
        "out_of_canvas": [s for s,b in boxes if not fig.bbox.contains(b.x0,b.y0)
                          or not fig.bbox.contains(b.x1,b.y1)],
    }
    require(not any(trouble.values()), f"{dpi} DPI geometry: {trouble}")
    return {"dpi": dpi, "text_boxes": len(boxes), **{k:len(v) for k,v in trouble.items()}}


