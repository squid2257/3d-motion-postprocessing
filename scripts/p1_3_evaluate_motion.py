import os
import numpy as np
import matplotlib.pyplot as plt
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
FIG_DIR = os.path.join(ROOT, "outputs", "motion")

os.makedirs(FIG_DIR, exist_ok=True)

POSE_CONNECTIONS = [
    (11, 12), (12, 14), (14, 16), (11, 13), (13, 15),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30), (30, 32),
]

LEFT_HIP = 23
RIGHT_HIP = 24
FOOT_JOINTS = [29, 30, 31, 32]

STAGES = ["raw", "target", "step1_smooth", "step2_bone", "step3_pop", "refined"]


def get_jitter(seq):
    acc = seq[2:] - 2 * seq[1:-1] + seq[:-2]
    return np.linalg.norm(acc, axis=2).mean() * 1000


def get_bone_lengths(seq):
    lengths = []
    for a, b in POSE_CONNECTIONS:
        lengths.append(np.linalg.norm(seq[:, a] - seq[:, b], axis=1))
    return np.array(lengths).T


TORSO_SIDES = [(11, 23), (12, 24)]


def get_bone_change(seq):
    lengths = get_bone_lengths(seq)
    change = lengths.std(axis=0) / lengths.mean(axis=0) * 100
    rigid = [i for i, c in enumerate(POSE_CONNECTIONS) if c not in TORSO_SIDES]
    return change[rigid].mean()


def get_torso_vector(seq):
    shoulder = (seq[:, 11] + seq[:, 12]) / 2
    hip = (seq[:, 23] + seq[:, 24]) / 2
    return shoulder - hip


def get_torso_length(seq):
    return np.linalg.norm(get_torso_vector(seq), axis=1)


def get_torso_lean(seq):
    v = get_torso_vector(seq)
    return np.degrees(np.arctan2(-v[:, 2], v[:, 1]))


def get_chest_forward(seq):
    right = seq[:, 24] - seq[:, 23]
    right[:, 1] = 0
    right = right / np.linalg.norm(right, axis=1, keepdims=True)
    forward = np.cross(right, [0, 1, 0])
    return (get_torso_vector(seq) * forward).sum(axis=1)


POP_START, POP_END = 640, 760


def get_pop_frames(raw, start=POP_START, end=POP_END):
    c = get_chest_forward(raw)
    frames = []
    for i in range(start, end):
        is_peak = c[i] == c[i - 8:i + 9].max()
        rise = c[i] - c[i - 12:i + 1].min()
        if is_peak and rise > 0.015:
            frames.append(i)
    return frames


def get_pop_size(raw, seq, start=POP_START, end=POP_END):
    c_raw = get_chest_forward(raw)
    c = get_chest_forward(seq)

    sizes = []
    for i in get_pop_frames(raw, start, end):
        rise = c_raw[i] - c_raw[i - 12:i + 1].min()
        sizes.append((c[i] - c[i - 12:i + 1].min()) / rise)
    return np.mean(sizes) * 100


def get_fast_keep(raw, seq):
    lean_raw = get_torso_lean(raw)
    lean = get_torso_lean(seq)
    speed = np.abs(np.diff(lean_raw))
    fast = np.where(speed > np.percentile(speed, 98))[0]

    keep = []
    for f in fast:
        a, b = max(0, f - 6), f + 7
        keep.append((lean[a:b].max() - lean[a:b].min()) / (lean_raw[a:b].max() - lean_raw[a:b].min()))
    return np.mean(keep) * 100


def get_foot_y(seq):
    return seq[:, FOOT_JOINTS, 1].min(axis=1)


def get_hip_y(seq):
    return (seq[:, LEFT_HIP, 1] + seq[:, RIGHT_HIP, 1]) / 2


def get_hip_shake(seq):
    hip_y = get_hip_y(seq)
    acc = hip_y[2:] - 2 * hip_y[1:-1] + hip_y[:-2]
    return np.abs(acc).mean() * 1000


def print_result(name, seq, raw):
    foot_y = get_foot_y(seq)
    hip_y = get_hip_y(seq)
    torso = get_torso_length(seq)

    print(f"[{name}]")
    print(f"  jitter              : {get_jitter(seq):.2f} mm")
    print(f"  bone length change  : {get_bone_change(seq):.2f} %")
    print(f"  foot below ground   : {(foot_y < -0.01).mean() * 100:.1f} % of frames")
    print(f"  foot above ground   : {(foot_y > 0.01).mean() * 100:.1f} % of frames")
    print(f"  hip y range         : {hip_y.max() - hip_y.min():.3f} m")
    print(f"  hip shake           : {get_hip_shake(seq):.2f} mm")
    print(f"  torso length        : {torso.min():.3f} ~ {torso.max():.3f} m")
    print(f"  fast move kept      : {get_fast_keep(raw, seq):.1f} %")
    print(f"  chest pop size      : {get_pop_size(raw, seq):.1f} % of raw")


def print_visibility(npz_path):
    data = np.load(npz_path, allow_pickle=True)["data"].astype(float)
    landmark = data[:, 1].astype(int)
    vis = data[:, 5]

    print(f"  low visibility      : {(vis < 0.5).mean() * 100:.1f} % of all points")

    low = []
    for j in range(33):
        low.append((vis[landmark == j] < 0.5).mean() * 100)
    worst = np.argsort(low)[::-1][:3]
    for j in worst:
        print(f"    landmark {j} : {low[j]:.0f} %")


def save_graph(base, seqs, start=0, end=None, tag="all"):
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False

    colors = {"raw": "gray", "target": "blue", "refined": "red"}
    widths = {"raw": 3, "target": 1.5, "refined": 1.5}
    forearm = POSE_CONNECTIONS.index((13, 15))

    if end is None:
        end = len(seqs["raw"])
    frames = np.arange(start, end)

    fig, axes = plt.subplots(5, 1, figsize=(10, 13), sharex=True)

    for name, seq in seqs.items():
        c, w = colors[name], widths[name]
        axes[0].plot(frames, get_foot_y(seq)[start:end], label=name, color=c, linewidth=w)
        axes[1].plot(frames, get_hip_y(seq)[start:end], label=name, color=c, linewidth=w)
        axes[2].plot(frames, get_chest_forward(seq)[start:end] * 100, label=name, color=c, linewidth=w)
        axes[3].plot(frames, get_torso_length(seq)[start:end], label=name, color=c, linewidth=w)
        axes[4].plot(frames, get_bone_lengths(seq)[start:end, forearm], label=name, color=c, linewidth=w)

    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("Foot height (0 = ground)")
    axes[0].set_ylabel("y (m)")
    axes[1].set_title("Hip height")
    axes[1].set_ylabel("y (m)")
    axes[2].set_title("Chest forward from hip (chest pop shows here)")
    axes[2].set_ylabel("cm")
    axes[3].set_title("Torso length (hip center - shoulder center)")
    axes[3].set_ylabel("length (m)")
    axes[4].set_title("Left forearm length")
    axes[4].set_ylabel("length (m)")
    axes[4].set_xlabel("frame")
    for ax in axes:
        ax.legend(loc="upper right")

    fig.tight_layout()

    out_path = os.path.join(FIG_DIR, f"{base}_compare_{tag}.png")
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Saved graph → {out_path}")


def save_problem_graph(base, raw):
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False

    forearm = POSE_CONNECTIONS.index((13, 15))

    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)

    axes[0].plot(get_foot_y(raw), color="gray")
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("Foot height (0 = ground)")
    axes[0].set_ylabel("y (m)")

    axes[1].plot(get_bone_lengths(raw)[:, forearm], color="gray")
    axes[1].set_title("Left forearm length")
    axes[1].set_ylabel("length (m)")
    axes[1].set_xlabel("frame")

    fig.tight_layout()
    out_path = os.path.join(FIG_DIR, f"{base}_problem.png")
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Saved graph → {out_path}")


def save_height_graph(base, seqs):
    colors = {"raw": "gray", "target": "blue", "refined": "red"}
    widths = {"raw": 2.5, "target": 1.2, "refined": 1.2}

    fig, axes = plt.subplots(2, 1, figsize=(8, 4), sharex=True)
    for name, seq in seqs.items():
        axes[0].plot(get_foot_y(seq), label=name, color=colors[name], linewidth=widths[name])
        axes[1].plot(get_hip_y(seq), label=name, color=colors[name], linewidth=widths[name])

    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("Foot height (0 = ground)", fontsize=10)
    axes[0].set_ylabel("m")
    axes[1].set_title("Hip height", fontsize=10)
    axes[1].set_ylabel("m")
    axes[1].set_xlabel("frame")
    for ax in axes:
        ax.legend(loc="upper right", fontsize=7)

    fig.tight_layout()
    out_path = os.path.join(FIG_DIR, f"{base}_height.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved graph → {out_path}")


def save_pop_graph(base, seqs, start=620, end=770):
    colors = {"raw": "gray", "target": "blue", "refined": "red"}
    widths = {"raw": 2.5, "target": 1.2, "refined": 1.2}
    frames = np.arange(start, end)

    fig = plt.figure(figsize=(10, 2.5))
    for name, seq in seqs.items():
        plt.plot(frames, get_chest_forward(seq)[start:end] * 100, label=name, color=colors[name], linewidth=widths[name])
    for f in get_pop_frames(seqs["raw"]):
        plt.axvline(f, color="orange", linewidth=0.8, linestyle="--")

    plt.title(f"Chest forward from hip (frame {start}~{end}, dashed = chest pops)")
    plt.ylabel("cm")
    plt.xlabel("frame")
    plt.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    out_path = os.path.join(FIG_DIR, f"{base}_pop_chest.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved graph → {out_path}")


def save_pose_image(base, seqs, names, frame, tag):
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False

    gap = 1.2
    fig, ax = plt.subplots(figsize=(3.2 * len(seqs), 4.5))

    for i, seq in enumerate(seqs):
        pts = seq[frame]
        shift = i * gap

        for a, b in POSE_CONNECTIONS:
            ax.plot([pts[a, 0] + shift, pts[b, 0] + shift], [pts[a, 1], pts[b, 1]],
                    color="orange", linewidth=2)
        ax.scatter(pts[:, 0] + shift, pts[:, 1], s=12, color="dodgerblue", zorder=3)
        ax.text(shift, 1.85, names[i], ha="center", fontsize=12)

    ax.axhline(0, color="black", linewidth=1)
    ax.text((len(seqs) - 1) * gap + 0.55, 0.03, "ground", ha="right", fontsize=8)
    ax.set_xlim(-0.6, (len(seqs) - 1) * gap + 0.6)
    ax.set_ylim(-1.0, 2.0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_ylabel("y (m)")
    ax.set_title(f"frame {frame}", fontsize=9)

    fig.tight_layout()
    out_path = os.path.join(FIG_DIR, f"{base}_pose_{tag}.png")
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved image → {out_path}")


def main():
    paths = glob(f"{PROCESSED_DIR}/*_raw.npy")
    print(f"Found {len(paths)} processed files")

    for path in paths:
        base = os.path.basename(path).replace("_raw.npy", "")
        print(f"\n{base}")

        seqs = {}
        for stage in STAGES:
            stage_path = os.path.join(PROCESSED_DIR, f"{base}_{stage}.npy")
            if os.path.exists(stage_path):
                seqs[stage] = np.load(stage_path)

        print(f"  frames              : {len(seqs['raw'])}")
        print_visibility(os.path.join(RAW_KEYPOINTS_DIR, f"{base}.npz"))

        for stage, seq in seqs.items():
            print_result(stage, seq, seqs["raw"])

        graph_seqs = {k: seqs[k] for k in ["raw", "target", "refined"] if k in seqs}
        save_graph(base, graph_seqs)
        save_graph(base, graph_seqs, start=620, end=770, tag="zoom")

        save_height_graph(base, graph_seqs)
        save_pop_graph(base, graph_seqs)

        save_problem_graph(base, seqs["raw"])
        save_graph(base, {k: seqs[k] for k in ["raw", "target"]}, tag="provided")

        save_pose_image(base, [seqs["raw"]], ["원본"], frame=52, tag="raw")
        save_pose_image(base, [seqs["raw"], seqs["target"], seqs["refined"]],
                        ["원본", "제공된 후처리", "추가 후처리"], frame=52, tag="compare")


if __name__ == "__main__":
    main()
