"""Record real encode_pass inputs+outputs from a fitq conversion into dump_*.pt files.

Monkey-patches fitq's extension loader so the first extension exposing encode_pass records
the first WANT_SMALL small calls plus the first WANT_MID mid-size and WANT_BIG big calls:
each dump is a dict {module, call, args, kwargs, out} saved with torch.save. Pass-through
otherwise; the conversion runs to normal completion, so its output still verifies.

Usage (in an environment where the fitq source and its CUDA extensions are built):

    python enc-dump.py --fitq-src <path-to-fitq-source> --dump-dir <dir> -- \
        <fitq convert arguments...>

Everything after `--` is passed to fitq.convert.driver.main unchanged, so the recorded
inputs are exactly what production calls. The dump files feed the racecheck repro
(repro-racecheck.py) and old-vs-new identity checks.
"""
import argparse
import os
import sys
import threading

ap = argparse.ArgumentParser()
ap.add_argument("--fitq-src", required=True, help="path to the fitq source tree")
ap.add_argument("--dump-dir", default="enc-dump")
ap.add_argument("--want-small", type=int, default=40)
ap.add_argument("--want-mid", type=int, default=3)
ap.add_argument("--want-big", type=int, default=3)
args, fitq_args = ap.parse_known_args()

if __name__ == "__main__":
    sys.path.insert(0, args.fitq_src)
    sys.argv = ["fitq"] + [a for a in fitq_args if a != "--"]

    import torch
    from fitq.convert.enc import pmvit

    DUMP_DIR = args.dump_dir
    WANT_SMALL, WANT_MID, WANT_BIG = args.want_small, args.want_mid, args.want_big
    os.makedirs(DUMP_DIR, exist_ok=True)
    LOCK = threading.Lock()
    STATE = {"n": 0, "saved": 0, "mid": 0, "big": 0, "mod": "?"}
    SEEN = set()

    _orig_load = pmvit.load

    def dumping_load(name):
        m = _orig_load(name)
        with LOCK:
            newly = name not in SEEN
            SEEN.add(name)
        if newly and not getattr(m, "_fitq_dump", False) and hasattr(m, "encode_pass"):
            orig_ep = m.encode_pass
            STATE["mod"] = name

            def dumping_ep(*a, **kw):
                save = False
                B = int(a[0].shape[0]) if hasattr(a[0], "shape") else -1
                with LOCK:
                    STATE["n"] += 1
                    if STATE["saved"] < WANT_SMALL:
                        save = True
                    elif B >= 512 and STATE["big"] < WANT_BIG:
                        save = True
                        STATE["big"] += 1
                    elif 256 <= B < 512 and STATE["mid"] < WANT_MID:
                        save = True
                        STATE["mid"] += 1
                    if save:
                        idx = STATE["saved"]
                        STATE["saved"] += 1
                r = orig_ep(*a, **kw)
                if save:
                    torch.save({"module": STATE["mod"], "call": STATE["n"], "args": list(a),
                                "kwargs": kw, "out": r},
                               os.path.join(DUMP_DIR, f"dump_{idx:04d}.pt"))
                    print(f"ENCDUMP saved {idx} B={B} call={STATE['n']}", file=sys.stderr, flush=True)
                return r

            m.encode_pass = dumping_ep
            m._fitq_dump = True
            print(f"ENCDUMP patch applied to {name}", file=sys.stderr, flush=True)
        return m

    pmvit.load = dumping_load

    from fitq.convert.driver import main

    main()
