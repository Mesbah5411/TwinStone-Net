"""Weights, multiply-accumulate operations and time per slice. Run on an idle computer.

For systems that look at kidney windows, the cost of the kidney detector is added, because they cannot run without it.
One slice at a time (batch of 1), 32-bit numbers on the CPU, automatic mixed precision on the GPU.
"""
import json
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

import systems as S
from systems import B, D, T


def flops(f, *x):
    c = FlopCounterMode(display=False)
    with c, torch.no_grad():
        f(*x)
    return c.get_total_flops() / 2                            # the counter gives two operations per multiply-accumulate


def clock(f, gpu, n):
    for _ in range(max(5, n // 5)):
        f()
    t = []
    for _ in range(n):
        if gpu:
            torch.cuda.synchronize()
        a = time.perf_counter()
        f()
        if gpu:
            torch.cuda.synchronize()
        t.append(time.perf_counter() - a)
    return 1000 * float(np.median(t))


def main():
    from ultralytics import YOLO
    rows = []
    x1 = torch.randint(0, 255, (1, 448, 448), dtype=torch.uint8)
    x2 = torch.randint(0, 255, (2, 448, 448), dtype=torch.uint8)
    sup = torch.zeros((2, 448, 448), dtype=torch.uint8)
    sup[:, 100:300, 100:300] = 255
    torch.set_num_threads(8)
    det = {}
    for name, run in (("YOLO11s", S.HERE.parent / "kidney_detector/runs/kidney_final"), ("YOLO11n", S.HERE / "runs_detector/kidney_nano")):
        if not (run / "settings.json").exists():
            continue
        m = YOLO(str(run / "weights/best.pt")).model.float().eval()
        m.fuse(verbose=False)
        p = sum(q.numel() for q in m.parameters())
        z = torch.rand(1, 3, 480, 640)                        # body pictures are about 3:4; 640 pixels on the long side
        macs = flops(m, z)
        cpu = clock(lambda: m(z), False, 20)
        m.to(T.DEV)
        zg = z.to(T.DEV)
        with torch.inference_mode():
            gpu = clock(lambda: m(zg), True, 100)
        det[name] = dict(params=p, macs=macs, gpu_ms=gpu, cpu_ms=cpu)
        rows.append(dict(system=name, key=name, family="detector", params=p, macs=macs, gpu_ms=gpu, cpu_ms=cpu))
        print(rows[-1], flush=True)
    for s in S.TWIN + S.STANDARD:
        if s.family == "twinstone":
            net = S.M.TwinStoneNet(s.o["size"], pretrained=False).eval()
            f = lambda net, d: S.M.slice_score(net(x2.to(d), sup.to(d), sup.to(d))[0].view(1, 2))
        else:
            net = B.Net(s.o["net"], False).eval()
            x = x2 if s.windows else x1
            f = lambda net, d, x=x: B.slice_scores(net, x[None].to(d))
        net = net.to(memory_format=torch.channels_last)
        with torch.inference_mode():
            macs = flops(lambda: f(net, "cpu"))
            cpu = clock(lambda: f(net, "cpu"), False, 20)
            net.to(T.DEV)
            with T.amp():
                gpu = clock(lambda: f(net, T.DEV), True, 100)
        rows.append(dict(system=s.name, key=s.key, family=s.family, windows=s.windows, params=S.M.count(net), macs=macs, gpu_ms=gpu, cpu_ms=cpu))
        print(rows[-1], flush=True)
        del net
    r = pd.DataFrame(rows)
    r.to_csv(S.OUT / "cost.csv", index=False)
    json.dump(dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cpu_threads=8), open(S.OUT / "cost_setup.json", "w"))


if __name__ == "__main__":
    main()
