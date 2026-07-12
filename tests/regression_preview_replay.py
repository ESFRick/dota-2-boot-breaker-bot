"""Regression for the v0.73b L2 post-catch preview failure.

The recorded run caught the boot at 94586.437.  While the next arc was still
ascending and no contact time existed, terminal MPC treated a 48px preview as
a real roof corridor and sent D -> release -> A.  A short visual gap then held
A through the actual next descent.  This replay asserts that preview mode can
pre-position right, but coasts rather than counter-steers and releases as soon
as the meaningful 78ms hold is over.
"""
from __future__ import annotations
import argparse, csv
from pathlib import Path
from boot_bot import BootBot, ScreenGeometry, LEFT_KEY

START=94586.562
END=94586.765

def f(v):
    try: return float(v)
    except (TypeError, ValueError): return None

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--trace', type=Path, default=Path(__file__).resolve().parent / 'fixtures/v074/boot_trace_L02_20260706_000918.csv')
    args=ap.parse_args()
    rows=[]
    with args.trace.open(newline='',encoding='utf-8-sig') as s:
        for r in csv.DictReader(s):
            t=f(r.get('t_s'))
            if t is not None and START <= t <= END:
                rows.append(r)
    assert rows, 'no L2 preview rows found'
    bot=BootBot(ScreenGeometry(2560,1440),dry_run=True)
    history=[]
    for r in rows:
        t=f(r['t_s']); cart=f(r['cart_x']); low=f(r['window_low']); high=f(r['window_high'])
        assert t is not None and cart is not None and low is not None and high is not None
        bot.update_cart_track(cart,t)
        bot.last_prediction_source='preview'
        bot.last_time_to_catch=None
        bot.steer_prediction_window(low,high,cart,t)
        history.append((round(t,3),bot.current_move,bot.last_decision,cart))
    assert all(move != LEFT_KEY for _,move,_,_ in history), history
    at656=next(x for x in history if x[0] == round(94586.656,3))
    assert at656[1] is None and at656[2].startswith('preview_coast'), at656
    at734=next(x for x in history if x[0] == round(94586.734,3))
    assert at734[1] is None, at734

    # Counterfactual reachability: releasing at 94586.656 from the observed
    # cart state leaves the next real rightward interception physically viable.
    c=bot.predictive_controller
    x,v=c._simulate(x=1399.0,v=571.012,current_move=None,candidate_move=None,total_seconds=0.328)
    x,v=c._simulate(x=x,v=v,current_move=None,candidate_move='d',total_seconds=0.11107)
    assert 1417.983 <= x <= 1524.649, (x,v)
    print('PASS: v0.74 preview guard prevents the L2 false A reversal; early coast keeps the next direct catch reachable:', round(x,1))

if __name__=='__main__':
    main()
