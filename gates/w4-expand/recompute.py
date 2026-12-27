"""Recompute paired model timings, not the standalone launch benchmark."""
import json
import math
from pathlib import Path
from statistics import mean


def require(valid, label):
    if not valid:
        raise ValueError(label)


def check(data, gate):
    runs = data["runs"]
    require(data["image"] == gate["image"], "image")
    require([r["variant"] for r in runs] == ["serial", "candidate", "candidate", "serial"], "order")
    require(len({r["log"] for r in runs}) == 4, "duplicated run")
    diag = data["diagnostics"]
    for variant in ("serial", "candidate"):
        require([r["n"] for r in diag[variant]["rows"]] == [4095, 4096, 7936], "lengths")
    for old, new in zip(diag["serial"]["rows"], diag["candidate"]["rows"]):
        n = new["n"]
        require(new["libraries"] == gate["libraries"], "device build")
        for row in (old, new):
            require(row["prompt"] == new["prompt"], "diagnostic prompt")
            off, on = row["arms"]
            require(not off["enabled"] and on["enabled"] and not off["calls"], "dispatch")
            require(on["calls"] == ({} if n < 4096 else {"1024": 40, "2048": 40}), "calls")
            require((off["logits"] == on["logits"]) == (n < 4096), "threshold")
        require([a["logits"] for a in old["arms"]] == [a["logits"] for a in new["arms"]], "drift")
        for run in runs:
            result = run["results"][str(n)]
            require(result["prompt"] == new["prompt"] and result["same_tokens"], "timed prompt or output")
            require(run["strict"] == [3, 3], "strict score")
        if n < 4096:
            continue
        rates = {}
        for name in ("serial", "candidate"):
            for mode in ("off", "on"):
                key = name + "_" + mode
                arms = [r["results"][str(n)][mode] for r in runs if r["variant"] == name]
                samples = [t for arm in arms for t in arm["samples"]]
                require(len(samples) == 4 and all(t > 0 for t in samples), "TTFT samples")
                ttft = mean(samples)
                rates[key] = n / ttft
                fields = dict(ttft=ttft, effective=rates[key], decode=31 / mean(a["span"] for a in arms),
                              generate_s=mean(a["wall"] for a in arms))
                for field, value in fields.items():
                    require(math.isclose(value, data["table"][str(n)][key][field]), field)
                print(n, key, f"input/s={rates[key]:.2f} decode/s={fields['decode']:.2f} TTFT={ttft:.3f}s")
        print(f"expansion={rates['candidate_on']/rates['candidate_off']-1:+.2%}",
              f"pipeline only={rates['candidate_on']/rates['serial_on']-1:+.2%}",
              f"relative L2 (off/on)={new['relative_l2']:.4f}")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    check(json.loads((here / "prefill.json").read_text()), json.loads((here / "310p3-20261227.json").read_text()))
