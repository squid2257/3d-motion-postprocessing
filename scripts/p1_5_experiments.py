import os, sys
import numpy as np
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from scripts.p1_2_post_processing import (load_raw_keypoints, create_height_corrected_target, moving_average,
                                          smooth_motion, fix_bone_length, set_length, restore_chest_pop, fix_ground)
import scripts.p1_3_evaluate_motion as ev

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")

HANDS = list(range(17, 23))
HEELS = [29, 30]
FOOT_BONES = [(27, 29), (29, 31), (28, 30), (30, 32)]


def joint_jitter(seq):
    acc = seq[2:] - 2 * seq[1:-1] + seq[:-2]
    return np.linalg.norm(acc, axis=2).mean(axis=0) * 1000


def foot_bone_change(seq):
    change = []
    for a, b in FOOT_BONES:
        length = np.linalg.norm(seq[:, a] - seq[:, b], axis=1)
        change.append(length.std() / length.mean() * 100)
    return np.mean(change)


def pop_heights(raw):
    c = ev.get_chest_forward(raw)
    return [(i, (c[i] - c[i - 12:i + 1].min()) * 100) for i in ev.get_pop_frames(raw)]


def fix_bone_length_with_torso(seq):
    out = fix_bone_length(seq)
    hip_center = (seq[:, 23] + seq[:, 24]) / 2
    shoulder_center = (seq[:, 11] + seq[:, 12]) / 2
    move = set_length(hip_center, hip_center, shoulder_center) - shoulder_center
    out[:, :23] += move[:, None, :]
    return out


def fix_ground_average(seq, window=5):
    out = seq.copy()
    foot_y = moving_average(seq[:, ev.FOOT_JOINTS, 1].min(axis=1), window)
    out[:, :, 1] -= foot_y[:, None]
    return out


def main():
    paths = glob(f"{RAW_KEYPOINTS_DIR}/*.npz")

    for path in paths:
        raw = load_raw_keypoints(path)
        smooth = smooth_motion(raw, window=11)
        bone = fix_bone_length(smooth)
        pop = restore_chest_pop(bone, strength=0.25, window=21)
        refined = fix_ground(pop)

        print(f"\n{os.path.basename(path)}")

        print("\n[1] problems in raw data")
        foot = ev.get_foot_y(raw)
        forearm = np.linalg.norm(raw[:, 13] - raw[:, 15], axis=1)
        print(f"  foot height          : {foot.min():.2f} ~ {foot.max():.2f} m")
        print(f"  jitter (all / hands) : {ev.get_jitter(raw):.2f} mm / {joint_jitter(raw)[HANDS].min():.0f} ~ {joint_jitter(raw)[HANDS].max():.0f} mm")
        print(f"  left forearm length  : {forearm.min() * 100:.0f} ~ {forearm.max() * 100:.0f} cm")
        print("  chest pops (640~760) : " + ", ".join(f"frame {i} {h:.1f}cm" for i, h in pop_heights(raw)))

        print("\n[2] provided ground fix")
        lowest = np.minimum(raw[:, 31, 1], raw[:, 32, 1])
        heel = raw[:, HEELS, 1].min(axis=1) - lowest
        print(f"  heel below ground before clamp : {(heel < 0).mean() * 100:.1f} % of frames")

        print("\n[3] chest pop restore (strength / window)")
        print(f"  {'setting':12s} {'pop 640~760':>12s} {'pop 640~700':>12s} {'pop 700~760':>12s} {'jitter':>8s}")
        tests = [("none", fix_ground(bone))]
        for s, w in [(0.5, 15), (0.25, 21), (1.0, 15)]:
            tests.append((f"{s} / {w}", fix_ground(restore_chest_pop(bone, s, w))))
        for name, seq in tests:
            print(f"  {name:12s} {ev.get_pop_size(raw, seq, 640, 760):10.1f} % {ev.get_pop_size(raw, seq, 640, 700):10.1f} % "
                  f"{ev.get_pop_size(raw, seq, 700, 760):10.1f} % {ev.get_jitter(seq):6.2f}mm")

        print("\n[4] bone length fix including torso")
        torso = ev.get_torso_length(smooth)
        torso_fixed = ev.get_torso_length(fix_bone_length_with_torso(smooth))
        print(f"  torso length (torso not fixed) : {torso.min():.2f} ~ {torso.max():.2f} m")
        print(f"  torso length (torso fixed)     : {torso_fixed.min():.2f} ~ {torso_fixed.max():.2f} m")

        print("\n[5] order: bone length fix before smoothing")
        print(f"  smooth -> bone : {ev.get_bone_change(refined):.2f} %")
        print(f"  bone -> smooth : {ev.get_bone_change(fix_ground(smooth_motion(fix_bone_length(raw), 11))):.2f} %")

        print("\n[6] ground fix on the refined pipeline")
        print(f"  {'method':20s} {'foot bone':>10s} {'foot off 1cm':>13s} {'max off':>8s} {'hip shake':>10s}")
        for name, seq in [("provided (clamp)", create_height_corrected_target(pop)),
                          ("heels, no clamp", fix_ground(pop)),
                          ("heels, average 5", fix_ground_average(pop))]:
            foot_y = ev.get_foot_y(seq)
            print(f"  {name:20s} {foot_bone_change(seq):8.2f} % {(np.abs(foot_y) > 0.01).mean() * 100:11.2f} % "
                  f"{np.abs(foot_y).max() * 100:6.1f}cm {ev.get_hip_shake(seq):8.2f}mm")


if __name__ == "__main__":
    main()
