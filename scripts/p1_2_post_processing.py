import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

# ---------------- 추가 후처리 (Bonus) ----------------

def moving_average(data, window):
    half = window // 2
    T = len(data)
    out = np.zeros_like(data)

    for t in range(T):
        start = max(0, t - half)
        end = min(T, t + half + 1)
        out[t] = data[start:end].mean(axis=0)

    return out


def savgol_smooth(data, window, order=2):
    half = window // 2
    x = np.arange(-half, half + 1)
    A = np.vander(x, order + 1, increasing=True)
    weight = np.linalg.pinv(A)[0]

    pad = [(half, half)] + [(0, 0)] * (data.ndim - 1)
    padded = np.pad(data, pad, mode="edge")

    out = np.zeros_like(data)
    for i in range(window):
        out += weight[i] * padded[i:i + len(data)]
    return out


def smooth_motion(seq, window=11):
    return savgol_smooth(seq, window, order=2)


LIMB_BONES = [
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (23, 25), (25, 27), (27, 29), (29, 31),
    (24, 26), (26, 28), (28, 30), (30, 32),
]

def set_length(new_parent, old_parent, old_child):
    direction = old_child - old_parent
    length = np.linalg.norm(direction, axis=1, keepdims=True)
    target_length = np.median(length)

    return new_parent + direction / length * target_length


def fix_bone_length(seq):
    out = seq.copy()

    hip_center = (seq[:, 23] + seq[:, 24]) / 2
    shoulder_center = (seq[:, 11] + seq[:, 12]) / 2

    out[:, 23] = set_length(hip_center, hip_center, seq[:, 23])
    out[:, 24] = set_length(hip_center, hip_center, seq[:, 24])

    out[:, 11] = set_length(shoulder_center, shoulder_center, seq[:, 11])
    out[:, 12] = set_length(shoulder_center, shoulder_center, seq[:, 12])

    for parent, child in LIMB_BONES:
        out[:, child] = set_length(out[:, parent], seq[:, parent], seq[:, child])

    for wrist, fingers in [(15, [17, 19, 21]), (16, [18, 20, 22])]:
        move = out[:, wrist] - seq[:, wrist]
        for f in fingers:
            out[:, f] = seq[:, f] + move


    return out


def get_forward_axis(seq):
    right = seq[:, 24] - seq[:, 23]
    right[:, 1] = 0
    right = right / np.linalg.norm(right, axis=1, keepdims=True)
    return np.cross(right, [0, 1, 0])


def restore_chest_pop(seq, strength=0.25, window=21):
    out = seq.copy()

    forward = get_forward_axis(seq)
    hip = (seq[:, 23] + seq[:, 24]) / 2
    chest = (seq[:, 11] + seq[:, 12]) / 2
    chest_forward = ((chest - hip) * forward).sum(axis=1)

    pop = chest_forward - moving_average(chest_forward, window)

    UPPER_BODY = list(range(0, 23))
    out[:, UPPER_BODY] += (strength * pop)[:, None, None] * forward[:, None, :]

    return out


def fix_ground(seq):
    out = seq.copy()

    FOOT_JOINTS = [29, 30, 31, 32]
    foot_y = seq[:, FOOT_JOINTS, 1].min(axis=1)

    out[:, :, 1] -= foot_y[:, None]

    return out


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def main():
    paths = glob(f"{RAW_KEYPOINTS_DIR}/*.npz")
    print(f"Found {len(paths)} raw keypoint files")

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")
        export_unity_csv(raw_seq, os.path.join(OUT_DIR, f"{base}_raw.csv"))

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        target_seq = create_height_corrected_target(raw_seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        OUTPUT_PATH = (
                os.path.join(OUT_DIR,
                f"{base}_target.csv")
            )
        export_unity_csv(target_seq,OUTPUT_PATH)

        # ---------------------------------------
        # 3) 추가 후처리 (Bonus)
        # ---------------------------------------
        smooth_seq = smooth_motion(raw_seq, window=11)
        np.save(os.path.join(OUT_DIR, f"{base}_step1_smooth.npy"), smooth_seq)

        bone_seq = fix_bone_length(smooth_seq)
        np.save(os.path.join(OUT_DIR, f"{base}_step2_bone.npy"), bone_seq)

        pop_seq = restore_chest_pop(bone_seq, strength=0.25, window=21)
        np.save(os.path.join(OUT_DIR, f"{base}_step3_pop.npy"), pop_seq)

        refined_seq = fix_ground(pop_seq)
        refined_out_path = os.path.join(OUT_DIR, f"{base}_refined.npy")
        np.save(refined_out_path, refined_seq)
        print(f"Saved refined → {refined_out_path}")

        export_unity_csv(refined_seq, os.path.join(OUT_DIR, f"{base}_refined.csv"))

    print("\nDone processing all keypoint files.")

    # IF you want to visualize the output
    vis = PoseViser(fps=30)
    raw = np.load(os.path.join(OUT_DIR, f"{base}_raw.npy"))
    target = np.load(os.path.join(OUT_DIR, f"{base}_target.npy"))
    refined = np.load(os.path.join(OUT_DIR, f"{base}_refined.npy"))
    print(raw.shape, target.shape, refined.shape)
    vis.play_three_sequences([raw, target, refined], ["원본", "제공된 후처리", "추가 후처리"])


if __name__ == "__main__":
    main()
