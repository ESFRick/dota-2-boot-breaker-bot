"""Exact axis-aligned collision core for a replacement Boot Bash predictor.

This module deliberately does *not* use a distance-transform gradient. Boot Bash
tiles are axis-aligned.  A route predictor must therefore reflect only from a
horizontal face, a vertical face, or an explicit corner tie.

The module is offline/testable. It is the physical core that a future visual
tile extractor will feed; it is not wired into the live bot yet.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import inf
from typing import Iterable, Optional


@dataclass(frozen=True)
class Rect:
    left: float
    top: float
    right: float
    bottom: float
    tag: str = "tile"

    def expanded(self, radius: float) -> "Rect":
        return Rect(self.left-radius, self.top-radius, self.right+radius, self.bottom+radius, self.tag)


@dataclass(frozen=True)
class Hit:
    t: float
    x: float
    y: float
    nx: int
    ny: int
    rect: Rect


@dataclass(frozen=True)
class Route:
    landing_x: float
    seconds: float
    hits: tuple[Hit, ...]


def _axis_times(origin: float, velocity: float, low: float, high: float) -> tuple[float, float]:
    if abs(velocity) < 1e-12:
        if low <= origin <= high:
            return -inf, inf
        return inf, -inf
    a=(low-origin)/velocity
    b=(high-origin)/velocity
    return (a,b) if a<=b else (b,a)


def first_hit(x: float, y: float, vx: float, vy: float, rects: Iterable[Rect], max_t: float) -> Optional[Hit]:
    """Return the first swept-point hit against axis-aligned expanded rectangles."""
    best: Optional[Hit]=None
    for rect in rects:
        tx_in,tx_out=_axis_times(x,vx,rect.left,rect.right)
        ty_in,ty_out=_axis_times(y,vy,rect.top,rect.bottom)
        enter=max(tx_in,ty_in)
        leave=min(tx_out,ty_out)
        if leave < max(enter,0.0) or enter > max_t:
            continue
        t=max(0.0,enter)
        # Identify the face. Ties are real geometric corner impacts; flip both.
        eps=1e-8
        if abs(tx_in-ty_in)<=eps:
            nx=-1 if vx>0 else 1
            ny=-1 if vy>0 else 1
        elif tx_in>ty_in:
            nx=-1 if vx>0 else 1
            ny=0
        else:
            nx=0
            ny=-1 if vy>0 else 1
        hit=Hit(t=t,x=x+vx*t,y=y+vy*t,nx=nx,ny=ny,rect=rect)
        if best is None or hit.t<best.t:
            best=hit
    return best


def trace_to_roof(
    *,
    x: float,
    y: float,
    vx: float,
    vy: float,
    roof_y: float,
    rects: Iterable[Rect],
    max_time: float=2.5,
    max_hits: int=16,
) -> Optional[Route]:
    """Trace a constant-speed route through rectangles until descending roof crossing."""
    rects=tuple(rects)
    t_total=0.0
    hits: list[Hit]=[]
    px,py,pvx,pvy=float(x),float(y),float(vx),float(vy)
    while t_total<max_time and len(hits)<max_hits:
        remaining=max_time-t_total
        roof_t=inf
        if pvy>1e-12:
            candidate=(roof_y-py)/pvy
            if 0.0<=candidate<=remaining:
                roof_t=candidate
        hit=first_hit(px,py,pvx,pvy,rects,min(remaining,roof_t))
        if hit is None:
            if roof_t<inf:
                return Route(landing_x=px+pvx*roof_t,seconds=t_total+roof_t,hits=tuple(hits))
            return None

        # A roof crossing that ties a collision resolves as a roof terminal:
        # the cart contact happens before any speculative post-roof bounce.
        if roof_t<=hit.t+1e-9:
            return Route(landing_x=px+pvx*roof_t,seconds=t_total+roof_t,hits=tuple(hits))

        hits.append(Hit(t=t_total+hit.t,x=hit.x,y=hit.y,nx=hit.nx,ny=hit.ny,rect=hit.rect))
        # Exact specular reflection on the selected face(s).
        if hit.nx:
            pvx=-pvx
        if hit.ny:
            pvy=-pvy
        # Move outside the face before the next sweep to avoid re-hitting.
        eps=1e-4
        px=hit.x+hit.nx*eps
        py=hit.y+hit.ny*eps
        t_total += hit.t + 1e-7
    return None
