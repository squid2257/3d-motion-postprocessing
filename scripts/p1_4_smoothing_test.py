import os, sys
import numpy as np
import matplotlib.pyplot as plt
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from scripts.p1_2_post_processing import moving_average, savgol_smooth
from scripts.p1_3_evaluate_motion import get_jitter, get_torso_lean, get_fast_keep

PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
FIG_DIR = os.path.join(ROOT, "outputs", "motion")

os.makedirs(FIG_DIR, exist_ok=True)

LEFT_WRIST = 15
RIGHT_WRIST = 16
FPS = 30


def one_euro(seq, min_cutoff=1.0, beta=1.0, d_cutoff=1.0):
    def alpha(cutoff):
        tau = 1 / (2 * np.pi * cutoff)
        return 1 / (1 + tau * FPS)

    out = np.zeros_like(seq)
    out[0] = seq[0]
    speed = np.zeros_like(seq[0])

    for t in range(1, len(seq)):
        raw_speed = (seq[t] - out[t - 1]) * FPS
        speed = alpha(d_cutoff) * raw_speed + (1 - alpha(d_cutoff)) * speed

        cutoff = min_cutoff + beta * np.linalg.norm(speed, axis=1, keepdims=True)
        a = alpha(cutoff)
        out[t] = a * seq[t] + (1 - a) * out[t - 1]

    return out


def get_range_keep(raw, smooth):
    wrists = [LEFT_WRIST, RIGHT_WRIST]
    raw_range = raw[:, wrists].max(axis=0) - raw[:, wrists].min(axis=0)
    smooth_range = smooth[:, wrists].max(axis=0) - smooth[:, wrists].min(axis=0)
    return (smooth_range / raw_range).mean() * 100


def get_delay(raw, smooth):
    a, b = get_torso_lean(raw), get_torso_lean(smooth)
    T = len(a)
    scores = [np.corrcoef(a[:T - k], b[k:])[0, 1] for k in range(6)]
    return int(np.argmax(scores))


def main():
    paths = glob(f"{PROCESSED_DIR}/*_raw.npy")

    for path in paths:
        base = os.path.basename(path).replace("_raw.npy", "")
        raw = np.load(path)

        tests = [("raw", raw)]
        for w in [3, 5, 9, 15]:
            tests.append((f"moving average {w}", moving_average(raw, w)))
        for c, b in [(1.0, 1.0), (1.0, 4.0), (2.0, 2.0)]:
            tests.append((f"one euro {c}/{b}", one_euro(raw, c, b)))
        for w in [7, 11, 15]:
            tests.append((f"savgol {w}", savgol_smooth(raw, w)))

        print(f"\n{base}")
        print(f"  {'method':20s} {'jitter':>8s} {'fast move':>10s} {'wrist':>7s} {'delay':>6s}")
        for name, s in tests:
            print(f"  {name:20s} {get_jitter(s):6.2f}mm {get_fast_keep(raw, s):8.1f} % "
                  f"{get_range_keep(raw, s):5.1f} % {get_delay(raw, s):4d}f")

        start, end = 500, 560
        frames = np.arange(start, end)
        lean_raw = get_torso_lean(raw)

        plt.figure(figsize=(10, 4))
        plt.plot(frames, lean_raw[start:end], label="raw", color="gray", linewidth=3)
        for name, color in [("moving average 5", "tab:blue"),
                            ("one euro 2.0/2.0", "tab:green"),
                            ("savgol 11", "tab:red")]:
            s = dict(tests)[name]
            plt.plot(frames, get_torso_lean(s)[start:end], label=name, color=color)

        plt.title("Torso lean (smoothing test, fast upper-body move, frame 500~560)")
        plt.xlabel("frame")
        plt.ylabel("lean (deg)")
        plt.legend()
        plt.tight_layout()

        out_path = os.path.join(FIG_DIR, f"{base}_smoothing_test.png")
        plt.savefig(out_path, dpi=120)
        plt.close()
        print(f"Saved graph → {out_path}")


if __name__ == "__main__":
    main()
