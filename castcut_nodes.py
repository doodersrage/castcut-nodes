"""
Castcut nodes for ComfyUI: the checks Castcut runs after a still lands, inside the job itself.

One file on purpose: ComfyUI-Manager's "copy" install drops single .py files into custom_nodes/,
and a symlinked / cloned folder loads it through this folder's __init__.py.

- CastcutPoseScore    DWPose keypoints (POSE_KEYPOINT) vs the pose guide's keypoints -> score,
                      posture and limb deltas per image. A port of src/lib/pose-score.ts,
                      pose-limb-score.ts and pose-posture.ts; tests/vectors/pose-score.json is
                      checked by both the TypeScript and the Python tests so they stay in step.
- CastcutPickBest     image batch + scores -> best image, the other take, its index, a report.
- CastcutFaceDistance cosine distance of each image's face to a reference (ComfyUI_FaceAnalysis'
                      ANALYSIS_MODELS; optional — needs that pack with insightface).
- CastcutMaskRepair   matte repair (src/lib/isolate-mask.ts) + the original pixels composited
                      onto a fill colour; tests/vectors/mask-repair.json keeps it in step.
- CastcutReport       writes the scores into the job's UI output (`castcut`) so the app reads them
                      from /history, and saves the alternate take next to the still.

Only numpy (and PIL for the alternate save) is needed beyond ComfyUI itself; torch, cv2,
folder_paths are imported lazily so the pure functions run (and are tested) without ComfyUI.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import OrderedDict, deque
from contextlib import contextmanager

try:  # numpy ships with ComfyUI; the pose functions below don't need it.
    import numpy as np
except ImportError:  # pragma: no cover - only without numpy
    np = None

CASTCUT_VERSION = "1.12.0"

# Every node's object_info `description` ends with this marker, so the app can tell which version
# is installed without running anything (src/lib/castcut-nodes-setup.ts parses it). Keep the
# format. Bump CASTCUT_VERSION together with pyproject.toml and the app's
# CASTCUT_NODES_BUNDLED_VERSION whenever a node's inputs, outputs or results change.
VERSION_MARKER = f"[castcut-nodes {CASTCUT_VERSION}]"


def _describe(text):
    return f"{text} {VERSION_MARKER}"

# --------------------------------------------------------------------------------------------
# JS-compatible number helpers (the TS code runs on JS numbers)
# --------------------------------------------------------------------------------------------


def _js_number(value):
    """`Number(value)` for the JSON values a keypoint list can hold."""
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if value is None:
        return 0.0
    if isinstance(value, str):
        text = value.strip()
        if text == "":
            return 0.0
        try:
            return float(text)
        except ValueError:
            return float("nan")
    return float("nan")


def _finite(value):
    return isinstance(value, float) and math.isfinite(value)


def _js_round(value):
    """`Math.round`: halves go up."""
    return math.floor(value + 0.5)


def _round2(value):
    return _js_round(value * 100) / 100


def _hypot(x, y):
    return math.hypot(x, y)


# --------------------------------------------------------------------------------------------
# pose-posture.ts
# --------------------------------------------------------------------------------------------

LYING_TILT_DEG = 50
SEATED_KNEE_DROP = 0.45
KNEELING_SHIN_DROP = 0.35

NOSE, NECK, R_SHOULDER, L_SHOULDER = 0, 1, 2, 5
R_HIP, R_KNEE, R_ANKLE, L_HIP, L_KNEE, L_ANKLE = 8, 9, 10, 11, 12, 13
R_EYE, L_EYE = 14, 15

INVERTED_TILT_DEG = 150
TILT_MARGIN_DEG = 10
FORESHORTENED_TORSO = 0.6
BEND_FEET_DROP = 0.9
BEND_LEG_FROM_VERTICAL_DEG = 35
ALL_FOURS_KNEE_DROP = 0.5
PIKE_NECK_DROP = 0.4
PIKE_FEET_DROP = 0.7
SEAT_THIGH_TO_SHIN = 0.85
SIDE_SHOULDER_SHARE = 0.35
CROUCH_KNEE_ANGLE_DEG = 115
DROP_MARGIN = 0.12
FRAME_EDGE = 0.015

GROUP = {
    "standing": "upright",
    "bending": "bent",
    "sitting": "seated",
    "kneeling": "low",
    "crouching": "low",
    "all-fours": "low",
    "lying-back": "lying",
    "lying-side": "lying",
    "lying-front": "lying",
    "upside-down": "inverted",
    "unknown": "unknown",
}

POSTURE_WORD = {
    "standing": "standing",
    "sitting": "sitting",
    "kneeling": "kneeling",
    "crouching": "crouching",
    "lying-back": "lying on the back",
    "lying-side": "lying on the side",
    "lying-front": "lying on the front",
    "bending": "bending over",
    "all-fours": "on all fours",
    "upside-down": "upside down",
    "unknown": "unclear",
}


def _at(body, index):
    return body[index] if 0 <= index < len(body) else None


def without_edge_joints(body):
    return [
        point
        if point
        and FRAME_EDGE < point["x"] < 1 - FRAME_EDGE
        and FRAME_EDGE < point["y"] < 1 - FRAME_EDGE
        else None
        for point in body
    ]


def _mean(points):
    found = [p for p in points if p is not None]
    if not found:
        return None
    sx = 0.0
    sy = 0.0
    for p in found:
        sx += p["x"]
    for p in found:
        sy += p["y"]
    return {"x": sx / len(found), "y": sy / len(found)}


def _dist(a, b):
    return _hypot(a["x"] - b["x"], a["y"] - b["y"])


def _from_down_deg(a, b):
    length = _dist(a, b)
    if length < 1e-9:
        return 0.0
    return (math.acos(max(-1.0, min(1.0, (b["y"] - a["y"]) / length))) * 180) / math.pi


def _knee_angle_deg(hip, knee, ankle):
    a = {"x": hip["x"] - knee["x"], "y": hip["y"] - knee["y"]}
    b = {"x": ankle["x"] - knee["x"], "y": ankle["y"] - knee["y"]}
    lengths = _hypot(a["x"], a["y"]) * _hypot(b["x"], b["y"])
    if lengths == 0:
        return 180.0
    cos = max(-1.0, min(1.0, (a["x"] * b["x"] + a["y"] * b["y"]) / lengths))
    return (math.acos(cos) * 180) / math.pi


def _scaled(body, aspect):
    def p(index):
        point = _at(body, index)
        return {"x": point["x"] * aspect, "y": point["y"]} if point else None

    return p


def body_reference_length(body, aspect):
    p = _scaled(body, aspect)
    neck = p(NECK)
    hip = _mean([p(R_HIP), p(L_HIP)])
    candidates = []
    if neck and hip:
        candidates.append(_dist(neck, hip))
    for h, k in ((R_HIP, R_KNEE), (L_HIP, L_KNEE)):
        a = p(h)
        b = p(k)
        if a and b:
            candidates.append(_dist(a, b) * 1.1)
    rs = p(R_SHOULDER)
    ls = p(L_SHOULDER)
    if rs and ls:
        candidates.append(_dist(rs, ls) * 1.4)
    return max(candidates) if candidates else 0.0


def _facing_of(body, aspect, ref):
    rs = _at(body, R_SHOULDER)
    ls = _at(body, L_SHOULDER)
    if not rs or not ls or ref <= 0:
        return "unknown"
    dx = (ls["x"] - rs["x"]) * aspect
    if abs(dx) < 0.35 * ref:
        return "unknown"
    face = bool(_at(body, NOSE) and (_at(body, R_EYE) or _at(body, L_EYE)))
    if dx > 0:
        return "camera" if face else "unknown"
    return "unknown" if face else "away"


def _read(posture, confident, facing, tilt_deg):
    return {
        "posture": posture,
        "group": GROUP[posture],
        "confident": posture != "unknown" and bool(confident),
        "facing": facing,
        "tiltDeg": None if tilt_deg is None else _js_round(tilt_deg),
    }


def _avg(values):
    total = 0.0
    for v in values:
        total += v
    return total / len(values)


def classify_posture(body, aspect):
    p = _scaled(body, aspect)
    ref = body_reference_length(body, aspect)
    facing = _facing_of(body, aspect, ref)
    neck = p(NECK) or p(NOSE)
    hip = _mean([p(R_HIP), p(L_HIP)])
    if not neck or not hip or ref <= 0:
        return _read("unknown", False, facing, None)
    torso = _dist(neck, hip)
    tilt = 180 - _from_down_deg(hip, neck)
    foreshortened = torso < FORESHORTENED_TORSO * ref
    legs = [
        {"hip": p(R_HIP) or hip, "knee": p(R_KNEE), "ankle": p(R_ANKLE)},
        {"hip": p(L_HIP) or hip, "knee": p(L_KNEE), "ankle": p(L_ANKLE)},
    ]
    with_knee = [leg for leg in legs if leg["knee"] is not None]
    full = [leg for leg in with_knee if leg["ankle"] is not None]

    if tilt >= INVERTED_TILT_DEG and not foreshortened:
        return _read("upside-down", tilt >= INVERTED_TILT_DEG + TILT_MARGIN_DEG, facing, tilt)

    if tilt > LYING_TILT_DEG and not foreshortened:
        confident_tilt = tilt > LYING_TILT_DEG + TILT_MARGIN_DEG
        if full:
            feet_drop = _avg([leg["ankle"]["y"] - hip["y"] for leg in full]) / ref
            leg_from_vertical = _avg([_from_down_deg(leg["hip"], leg["ankle"]) for leg in full])
            if feet_drop >= BEND_FEET_DROP and leg_from_vertical <= BEND_LEG_FROM_VERTICAL_DEG:
                return _read("bending", confident_tilt, facing, tilt)
            # Hips well above both the neck and the feet (a downward dog): not lying.
            if feet_drop >= PIKE_FEET_DROP and (neck["y"] - hip["y"]) / ref >= PIKE_NECK_DROP:
                return _read("bending", False, facing, tilt)
            knee_drop = _avg([leg["knee"]["y"] - leg["hip"]["y"] for leg in full]) / ref
            shin_from_vertical = _avg([_from_down_deg(leg["knee"], leg["ankle"]) for leg in full])
            if knee_drop >= ALL_FOURS_KNEE_DROP and shin_from_vertical >= 55:
                return _read(
                    "all-fours",
                    confident_tilt and knee_drop >= ALL_FOURS_KNEE_DROP + DROP_MARGIN,
                    facing,
                    tilt,
                )
        return _read(_lying_kind(body, aspect, ref), confident_tilt, facing, tilt)

    if not with_knee:
        return _read("unknown" if foreshortened else "standing", False, facing, tilt)
    knee_drop = max(leg["knee"]["y"] - leg["hip"]["y"] for leg in with_knee) / ref
    support = None
    for leg in full:
        if support is None or leg["ankle"]["y"] > support["ankle"]["y"]:
            support = leg
    feet_drop = (support["ankle"]["y"] - hip["y"]) / ref if support else None
    if foreshortened:
        if feet_drop is not None and feet_drop >= 1.4 and knee_drop >= 0.6:
            return _read("standing", False, facing, tilt)
        # Feet well under the hips, knees below them, the torso short: leaning toward the camera.
        if feet_drop is not None and feet_drop >= 0.9 and knee_drop >= 0.25:
            return _read("bending", False, facing, tilt)
        return _read("unknown", False, facing, tilt)
    near_tilt = tilt > LYING_TILT_DEG - TILT_MARGIN_DEG
    if knee_drop < SEATED_KNEE_DROP:
        if support and feet_drop is not None:
            angle = _knee_angle_deg(support["hip"], support["knee"], support["ankle"])
            if 0.25 < feet_drop < 0.75 and angle < 80:
                return _read("crouching", False, facing, tilt)
            if _is_squat(full, hip, ref):
                return _read("crouching", not near_tilt, facing, tilt)
        return _read(
            "sitting", (not near_tilt) and knee_drop < SEATED_KNEE_DROP - DROP_MARGIN, facing, tilt
        )
    if not support:
        return _read("bending" if tilt > 25 else "standing", False, facing, tilt)
    lowest_knee = max(leg["knee"]["y"] for leg in with_knee)
    shin_drop = (support["ankle"]["y"] - lowest_knee) / ref
    # A straight leg standing upright under the hip, longer than the other thigh: not kneeling.
    down_knee = None
    for leg in with_knee:
        if down_knee is None or leg["knee"]["y"] > down_knee["knee"]["y"]:
            down_knee = leg
    standing_leg = any(
        leg is not down_knee
        and leg["knee"]["y"] < down_knee["knee"]["y"] - 0.1 * ref
        and leg["ankle"]["y"] >= support["ankle"]["y"] - 0.1 * ref
        and _knee_angle_deg(leg["hip"], leg["knee"], leg["ankle"]) > 155
        and _from_down_deg(leg["hip"], leg["ankle"]) < 25
        and _dist(leg["hip"], leg["ankle"]) > 1.15 * _dist(down_knee["hip"], down_knee["knee"])
        for leg in full
    )
    if shin_drop < KNEELING_SHIN_DROP and not standing_leg:
        return _read(
            "kneeling",
            (not near_tilt) and shin_drop < KNEELING_SHIN_DROP - DROP_MARGIN,
            facing,
            tilt,
        )
    angle = _knee_angle_deg(support["hip"], support["knee"], support["ankle"])
    if angle < CROUCH_KNEE_ANGLE_DEG:
        return _read("crouching", angle < CROUCH_KNEE_ANGLE_DEG - 15, facing, tilt)
    confident_stand = (
        (not near_tilt)
        and knee_drop >= SEATED_KNEE_DROP + DROP_MARGIN
        and shin_drop >= KNEELING_SHIN_DROP + DROP_MARGIN
    )
    if tilt > 25:
        return _read("bending", False, facing, tilt)
    return _read("standing", confident_stand and tilt <= 20, facing, tilt)


SQUAT_SHIN_DEG = 30
SQUAT_KNEE_DEG = 80
SQUAT_HIP_OVER_FEET = 0.45
FACE_UP = 0.08
FACE_DOWN = 0.1
STACKED_SHOULDERS = 0.3


def _is_squat(legs, hip, ref):
    """Knees folded tight, a shin tipped forward, the hips over the feet: a squat, not a seat."""
    if not legs:
        return False
    knees = [_knee_angle_deg(leg["hip"], leg["knee"], leg["ankle"]) for leg in legs]
    shins = [180 - _from_down_deg(leg["ankle"], leg["knee"]) for leg in legs]
    feet_x = 0.0
    for leg in legs:
        feet_x += leg["ankle"]["x"]
    feet_x /= len(legs)
    return (
        min(knees) < SQUAT_KNEE_DEG
        and max(shins) > SQUAT_SHIN_DEG
        and abs(hip["x"] - feet_x) < SQUAT_HIP_OVER_FEET * ref
    )


def _lying_kind(body, aspect, ref):
    """On the back, side or front: a knee bent up, feet kicked up behind, propped on the
    forearms, the face against the ears, then the shoulder line (posture.ts lyingKind)."""
    p = _scaled(body, aspect)
    rs = p(R_SHOULDER)
    ls = p(L_SHOULDER)
    neck = p(NECK)
    hip = _mean([p(R_HIP), p(L_HIP)])
    legs = []
    for h, k, a in ((R_HIP, R_KNEE, R_ANKLE), (L_HIP, L_KNEE, L_ANKLE)):
        leg_hip = p(h) or hip
        knee = p(k)
        ankle = p(a)
        if knee and ankle and leg_hip:
            legs.append({"hip": leg_hip, "knee": knee, "ankle": ankle})
    if any(leg["knee"]["y"] < min(leg["hip"]["y"], leg["ankle"]["y"]) - 0.18 * ref for leg in legs):
        return "lying-back"
    if (
        legs
        and all(leg["knee"]["y"] > leg["hip"]["y"] - 0.15 * ref for leg in legs)
        and any(
            leg["ankle"]["y"] < leg["knee"]["y"] - 0.3 * ref
            and leg["ankle"]["y"] < leg["hip"]["y"] - 0.2 * ref
            for leg in legs
        )
    ):
        return "lying-front"
    elbows = [point for point in (p(3), p(6)) if point is not None]
    shoulders = _mean([rs, ls])
    nose = p(NOSE)
    if shoulders and neck and hip and nose and len(elbows) == 2:
        torso = _dist(neck, hip) or 1

        def along(point):
            return (
                (point["x"] - neck["x"]) * (neck["x"] - hip["x"])
                + (point["y"] - neck["y"]) * (neck["y"] - hip["y"])
            ) / torso

        if (
            all(
                elbow["y"] > shoulders["y"] + 0.2 * ref and along(elbow) > -0.2 * ref
                for elbow in elbows
            )
            and nose["y"] < neck["y"] - 0.1 * ref
        ):
            return "lying-front"
    ear_line = _mean([p(16), p(17)])
    if nose and ear_line:
        nose_up = (ear_line["y"] - nose["y"]) / ref
        if nose_up > FACE_UP:
            return "lying-back"
        if nose_up < -FACE_DOWN:
            if rs and ls and abs(rs["y"] - ls["y"]) >= STACKED_SHOULDERS * ref:
                return "lying-side"
            return "lying-front"
    if rs and ls and _dist(rs, ls) < SIDE_SHOULDER_SHARE * ref:
        return "lying-side"
    return "lying-back"


COMPATIBLE_GROUPS = {"low|seated"}


def posture_groups_agree(a, b):
    return a == b or "|".join(sorted([a, b])) in COMPATIBLE_GROUPS


def still_read_for_guide(guide, still, body, aspect):
    """Where the guide sits, a stand whose thighs may come toward the camera is not sure."""
    if guide["group"] != "seated" or still["posture"] != "standing" or not still["confident"]:
        return still
    p = _scaled(body, aspect)
    ratios = []
    for h, k, a in ((R_HIP, R_KNEE, R_ANKLE), (L_HIP, L_KNEE, L_ANKLE)):
        hip, knee, ankle = p(h), p(k), p(a)
        if not hip or not knee or not ankle:
            continue
        shin = _dist(knee, ankle)
        if shin > 0:
            ratios.append(_dist(hip, knee) / shin)
    if ratios and max(ratios) < SEAT_THIGH_TO_SHIN:
        return {**still, "confident": False}
    return still


def posture_mismatch(guide, still):
    if not guide["confident"] or not still["confident"]:
        return False
    return not posture_groups_agree(guide["group"], still["group"])


def posture_unsure(guide, still):
    if not guide["confident"] or still["confident"] or guide["group"] == "unknown":
        return False
    return not posture_groups_agree(guide["group"], still["group"])


# --------------------------------------------------------------------------------------------
# pose-limb-score.ts
# --------------------------------------------------------------------------------------------

SEGMENTS = (
    {"part": "torso", "from": "hip", "to": 1, "weight": 3},
    {"part": "shoulders", "from": 2, "to": 5, "weight": 1},
    {"part": "head", "from": 1, "to": 0, "weight": 0.5},
    {"part": "right upper arm", "from": 2, "to": 3, "weight": 1},
    {"part": "right forearm", "from": 3, "to": 4, "weight": 0.75},
    {"part": "left upper arm", "from": 5, "to": 6, "weight": 1},
    {"part": "left forearm", "from": 6, "to": 7, "weight": 0.75},
    {"part": "right thigh", "from": 8, "to": 9, "weight": 2},
    {"part": "right shin", "from": 9, "to": 10, "weight": 1.5},
    {"part": "left thigh", "from": 11, "to": 12, "weight": 2},
    {"part": "left shin", "from": 12, "to": 13, "weight": 1.5},
)

SWAP = (0, 1, 5, 6, 7, 2, 3, 4, 11, 12, 13, 8, 9, 10, 15, 14, 17, 16)

LIMB_SIGMA_DEG = 40
LIMB_OFF_DEG = 45
FORESHORTENED = 0.22
NOT_FORESHORTENED = 0.45
FORESHORTEN_DELTA_DEG = 60
MIRROR_PENALTY = 0.25
MIN_SEGMENTS = 4
DEFINING_FLOOR = 0.3
DEFINING_FULL_DEG = 60
DEFINING_MISS_SHARE = 0.9
DEFINING_MISS_DEG = 110
GESTURE_MISS_COUNT = 3


def _segment_vectors(body, aspect):
    """Ordered list of (part, vec) — the TS Map in insertion (SEGMENTS) order."""
    p = _scaled(body, aspect)
    hips = [point for point in (p(8), p(11)) if point is not None]
    hip = None
    if hips:
        sx = 0.0
        sy = 0.0
        for point in hips:
            sx += point["x"]
        for point in hips:
            sy += point["y"]
        hip = {"x": sx / len(hips), "y": sy / len(hips)}
    out = {}
    for segment in SEGMENTS:
        a = hip if segment["from"] == "hip" else p(segment["from"])
        b = p(segment["to"])
        if not a or not b:
            continue
        x = b["x"] - a["x"]
        y = b["y"] - a["y"]
        out[segment["part"]] = {"x": x, "y": y, "len": _hypot(x, y)}
    return out


def _angle_between_deg(a, b):
    la = _hypot(a["x"], a["y"])
    lb = _hypot(b["x"], b["y"])
    if la < 1e-9 or lb < 1e-9:
        return 0.0
    cos = max(-1.0, min(1.0, (a["x"] * b["x"] + a["y"] * b["y"]) / (la * lb)))
    return (math.acos(cos) * 180) / math.pi


def _relabel(body, mapping):
    length = max(18, len(body))
    out = []
    for i in range(length):
        source = mapping[i] if i < len(mapping) else i
        out.append(_at(body, source))
    return out


def _reflect(body):
    return [{"x": 1 - point["x"], "y": point["y"]} if point else None for point in body]


def _compare(guide, guide_ref, still, still_ref, weight_of=None):
    limbs = []
    for segment in SEGMENTS:
        g = guide.get(segment["part"])
        s = still.get(segment["part"])
        if not g or not s:
            continue
        weight = weight_of(segment) if weight_of else segment["weight"]
        g_share = g["len"] / guide_ref
        s_share = s["len"] / still_ref
        g_short = g_share < FORESHORTENED
        s_short = s_share < FORESHORTENED
        if g_short and s_short:
            continue
        if (g_short and s_share > NOT_FORESHORTENED) or (s_short and g_share > NOT_FORESHORTENED):
            delta = FORESHORTEN_DELTA_DEG
        else:
            delta = _angle_between_deg(g, s)
        limbs.append({"part": segment["part"], "deltaDeg": _js_round(delta), "weight": weight})
    if len(limbs) < MIN_SEGMENTS or not any(limb["part"] == "torso" for limb in limbs):
        return None
    total = 0.0
    weights = 0.0
    for limb in limbs:
        total += limb["weight"] * math.exp(-((limb["deltaDeg"] / LIMB_SIGMA_DEG) ** 2))
        weights += limb["weight"]
    return {"score": total / weights, "limbs": limbs}


def guide_asymmetry(guide, aspect):
    ref = body_reference_length(guide, aspect)
    if ref <= 0:
        return 1.0
    own = _segment_vectors(guide, aspect)
    mirror = _segment_vectors(_relabel(_reflect(guide), SWAP), aspect)
    torso = own.get("torso")
    mirror_torso = mirror.get("torso")
    if not torso or not mirror_torso:
        return 1.0

    def rotate(v, frm, to):
        angle = math.atan2(to["y"], to["x"]) - math.atan2(frm["y"], frm["x"])
        cos = math.cos(angle)
        sin = math.sin(angle)
        return {"x": v["x"] * cos - v["y"] * sin, "y": v["x"] * sin + v["y"] * cos, "len": v["len"]}

    aligned = {part: rotate(v, mirror_torso, torso) for part, v in mirror.items()}
    limb_parts = {}
    limb_aligned = {}
    for part, v in own.items():
        if "arm" in part or "thigh" in part or "shin" in part or part == "torso":
            limb_parts[part] = v
            m = aligned.get(part)
            if m:
                limb_aligned[part] = m
    self_match = _compare(limb_parts, ref, limb_aligned, ref)
    return max(0.0, min(1.0, 1 - self_match["score"])) if self_match else 1.0


def _is_posture(part):
    return part == "torso" or "thigh" in part or "shin" in part


def _defining_shares(guide):
    out = {}
    torso = guide.get("torso")
    if not torso:
        return out

    def share(deg):
        return max(0.0, min(1.0, deg / DEFINING_FULL_DEG))

    out["torso"] = share(_angle_between_deg(torso, {"x": 0, "y": -1}))
    down = {"x": -torso["x"], "y": -torso["y"]}
    for part, v in guide.items():
        if part == "torso":
            continue
        if part == "shoulders":
            out[part] = 0.5
        elif part == "head":
            out[part] = share(_angle_between_deg(v, torso))
        else:
            out[part] = share(_angle_between_deg(v, down))
    return out


def score_limb_angles(guide, detected, aspects):
    guide_ref = body_reference_length(guide, aspects["guide"])
    if guide_ref <= 0:
        return None
    guide_vectors = _segment_vectors(guide, aspects["guide"])
    asymmetry = guide_asymmetry(guide, aspects["guide"])
    defining = _defining_shares(guide_vectors)

    def weight_of(segment):
        if _is_posture(segment["part"]):
            return segment["weight"]
        return segment["weight"] * (
            DEFINING_FLOOR + (1 - DEFINING_FLOOR) * defining.get(segment["part"], 0)
        )

    best = None
    for mirrored in (False, True):
        for swapped in (False, True):
            body = _reflect(detected) if mirrored else detected
            if swapped:
                body = _relabel(body, SWAP)
            ref = body_reference_length(body, aspects["detected"])
            if ref <= 0:
                continue
            result = _compare(
                guide_vectors, guide_ref, _segment_vectors(body, aspects["detected"]), ref, weight_of
            )
            if not result:
                continue
            rank = result["score"] - (MIRROR_PENALTY * asymmetry if mirrored else 0)
            if best is None or rank > best["rank"]:
                off = [limb for limb in result["limbs"] if limb["deltaDeg"] >= LIMB_OFF_DEG]
                off.sort(key=lambda limb: -(limb["deltaDeg"] * limb["weight"]))
                best = {
                    "rank": rank,
                    "score": max(0.0, rank),
                    "limbs": result["limbs"],
                    "off": [limb["part"] for limb in off],
                    "mirrored": mirrored,
                }
    if best is None:
        return None
    limbs = [
        {**limb, "defining": _js_round(defining.get(limb["part"], 0) * 100) / 100}
        for limb in best["limbs"]
    ]
    defining_off = [
        limb
        for limb in limbs
        if limb["defining"] >= DEFINING_MISS_SHARE and limb["deltaDeg"] >= DEFINING_MISS_DEG
    ]
    defining_off.sort(key=lambda limb: -limb["deltaDeg"])
    return {
        "score": best["score"],
        "limbs": limbs,
        "off": best["off"],
        "mirrored": best["mirrored"],
        "definingOff": [limb["part"] for limb in defining_off],
        "gestureMiss": len(defining_off) >= GESTURE_MISS_COUNT,
    }


# --------------------------------------------------------------------------------------------
# pose-score.ts
# --------------------------------------------------------------------------------------------

SCORED_JOINTS = tuple(range(14))
SCORED_LIMBS = ((1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13))
JOINT_SIGMA = 0.35
MIRROR_INDEX = (0, 1, 5, 6, 7, 2, 3, 4, 11, 12, 13, 8, 9, 10, 15, 14, 17, 16)
MIN_SHARED_LIMBS = 4
MIN_SHARED_JOINTS = 6
HEADCOUNT_MIN_LIMBS = 2
HEADCOUNT_MIN_PROMINENCE = 0.3
LIMB_ANGLE_MIN_POSE_MATCH = 0.5
JOINT_DISTANCE_MIN_POSE_MATCH = 0.6
POSE_MISS_SCORE_CAP = _js_round(LIMB_ANGLE_MIN_POSE_MATCH * 0.8 * 100) / 100
# A custom pose (joint editor, a photo): limbs under this miss (score.ts CUSTOM_POSE_MIN_LIMB_SCORE).
CUSTOM_POSE_MIN_LIMB_SCORE = 0.75
# A limb-only miss tops out just under the gate, in proportion to its limbs (LIMB_MISS_SCORE_TOP).
LIMB_MISS_SCORE_TOP = _js_round((LIMB_ANGLE_MIN_POSE_MATCH - 0.01) * 100) / 100


def _parse_body(raw, width, height, normalized):
    if not isinstance(raw, list) or len(raw) < 18 * 3:
        return None
    body = []
    for i in range(18):
        x = _js_number(raw[i * 3])
        y = _js_number(raw[i * 3 + 1])
        c = _js_number(raw[i * 3 + 2])
        # `c <= 0` as in TS: a NaN confidence keeps the joint there too.
        if not _finite(x) or not _finite(y) or c <= 0 or x < 0 or y < 0 or (x == 0 and y == 0):
            body.append(None)
            continue
        body.append({"x": x, "y": y} if normalized else {"x": x / width, "y": y / height})
    return body if any(body) else None


def parse_openpose_json(raw):
    """controlnet_aux `openpose_json` / POSE_KEYPOINT frame -> {canvas, people} or None."""
    value = raw
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    if isinstance(value, list):
        value = value[0] if value else None
    if not isinstance(value, dict):
        return None
    width = _js_number(value.get("canvas_width"))
    height = _js_number(value.get("canvas_height"))
    width = width if _finite(width) and width != 0 else 0.0
    height = height if _finite(height) and height != 0 else 0.0
    rows = value.get("people") if isinstance(value.get("people"), list) else []
    coords = []
    for row in rows:
        points = row.get("pose_keypoints_2d") if isinstance(row, dict) else None
        if isinstance(points, list):
            coords.extend(points)
    xy = [_js_number(v) for i, v in enumerate(coords) if i % 3 != 2]
    xy = [n for n in xy if _finite(n)]
    normalized = len(xy) > 0 and all(n <= 1.5 for n in xy)
    if not normalized and not (width > 0 and height > 0):
        return None
    people = []
    for row in rows:
        points = row.get("pose_keypoints_2d") if isinstance(row, dict) else None
        body = _parse_body(points, width, height, normalized)
        if body:
            people.append(body)
    return {"canvas": {"width": width, "height": height}, "people": people}


def score_body_match(guide, detected, aspects):
    neck = _at(guide, 1)
    hips = [point for point in (_at(guide, 8), _at(guide, 11)) if point]
    if not neck or not hips:
        return None
    sx = 0.0
    sy = 0.0
    for point in hips:
        sx += point["x"]
    for point in hips:
        sy += point["y"]
    mid_hip = {"x": sx / len(hips), "y": sy / len(hips)}
    torso = _hypot((mid_hip["x"] - neck["x"]) * aspects["guide"], mid_hip["y"] - neck["y"])
    if torso < 1e-4:
        return None

    def score_with(mapping):
        pairs = []
        for index in SCORED_JOINTS:
            g = _at(guide, index)
            d = _at(detected, mapping[index])
            if g and d:
                pairs.append(
                    (
                        {"x": g["x"] * aspects["guide"], "y": g["y"]},
                        {"x": d["x"] * aspects["detected"], "y": d["y"]},
                    )
                )
        if len(pairs) < MIN_SHARED_JOINTS:
            return None

        def mean(points):
            tx = 0.0
            ty = 0.0
            for point in points:
                tx += point["x"]
            for point in points:
                ty += point["y"]
            return {"x": tx / len(points), "y": ty / len(points)}

        cg = mean([pair[0] for pair in pairs])
        cd = mean([pair[1] for pair in pairs])
        cross = 0.0
        norm = 0.0
        for g, d in pairs:
            cross += (g["x"] - cg["x"]) * (d["x"] - cd["x"]) + (g["y"] - cg["y"]) * (d["y"] - cd["y"])
            norm += (d["x"] - cd["x"]) ** 2 + (d["y"] - cd["y"]) ** 2
        scale = max(0.0, cross / norm) if norm > 1e-9 else 1.0
        total = 0.0
        for g, d in pairs:
            dx = g["x"] - cg["x"] - scale * (d["x"] - cd["x"])
            dy = g["y"] - cg["y"] - scale * (d["y"] - cd["y"])
            distance = _hypot(dx, dy) / torso
            total += math.exp(-((distance / JOINT_SIGMA) ** 2))
        return total / len(pairs)

    straight = score_with(tuple(range(18)))
    swapped = score_with(MIRROR_INDEX)
    if straight is None:
        return swapped
    if swapped is None:
        return straight
    return max(straight, swapped)


def _permutations(items, size):
    if size == 0:
        return [[]]
    out = []
    for index, item in enumerate(items):
        rest = items[:index] + items[index + 1 :]
        for tail in _permutations(rest, size - 1):
            out.append([item] + tail)
    return out


def _limb_count(body):
    return sum(1 for a, b in SCORED_LIMBS if _at(body, a) and _at(body, b))


def _prominence(body, aspect):
    points = [point for point in body if point]
    if len(points) < 3:
        return 0.0
    xs = [point["x"] * aspect for point in points]
    ys = [point["y"] for point in points]
    diagonal = _hypot(max(xs) - min(xs), max(ys) - min(ys))
    return diagonal if _limb_count(body) >= 2 else diagonal * 0.25


def count_prominent_people(detected):
    canvas = detected["canvas"]
    aspect = canvas["width"] / canvas["height"] if canvas["width"] > 0 and canvas["height"] > 0 else 1
    return sum(
        1
        for body in detected["people"]
        if _limb_count(body) >= HEADCOUNT_MIN_LIMBS
        and _prominence(body, aspect) >= HEADCOUNT_MIN_PROMINENCE
    )


def limb_verdict_score(limb_score, miss, limbs_only=False):
    limb = max(0.0, min(1.0, limb_score))
    if not miss:
        return LIMB_ANGLE_MIN_POSE_MATCH + (1 - LIMB_ANGLE_MIN_POSE_MATCH) * limb
    if limbs_only:
        return LIMB_MISS_SCORE_TOP * min(1.0, limb / CUSTOM_POSE_MIN_LIMB_SCORE)
    return limb * POSE_MISS_SCORE_CAP


def score_pose_match(guide_people, guide_aspect, detected, method="limb-angle", custom_pose=False):
    """Port of `scorePoseMatch`: the same PoseMatchResult shape (camelCase keys).

    `custom_pose`: the guide is a custom pose (joint editor, a photo) — its limbs are the check
    too, under CUSTOM_POSE_MIN_LIMB_SCORE a miss (`limbMiss`)."""
    canvas = detected["canvas"]
    detected_aspect = (
        canvas["width"] / canvas["height"]
        if canvas["width"] > 0 and canvas["height"] > 0
        else guide_aspect
    )
    aspects = {"guide": guide_aspect, "detected": detected_aspect}
    guide = list(guide_people[:3])
    candidates = [
        {"body": body, "index": index, "size": _prominence(body, detected_aspect)}
        for index, body in enumerate(detected["people"])
    ]
    candidates.sort(key=lambda c: -c["size"])
    candidates = candidates[: max(1, min(3, len(guide_people)))]
    joint = [[score_body_match(g, c["body"], aspects) for c in candidates] for g in guide]
    seen = [without_edge_joints(c["body"]) for c in candidates]
    limb = [[score_limb_angles(g, body, aspects) for body in seen] for g in guide]
    if method == "limb-angle":
        matrix = [[(match["score"] if match else None) for match in row] for row in limb]
    else:
        matrix = joint
    slots = min(len(guide), len(candidates))
    best_total = -1.0
    best_picks = []
    for guide_order in _permutations(list(range(len(guide))), slots):
        for cand_order in _permutations(list(range(len(candidates))), slots):
            total = 0
            picks = [-1 for _ in guide]
            for i, g in enumerate(guide_order):
                c = cand_order[i]
                value = matrix[g][c]
                total += value if value is not None else 0
                picks[g] = c
            if total > best_total:
                best_total = total
                best_picks = picks

    def pick(g):
        return best_picks[g] if g < len(best_picks) else -1

    def mean_over(values):
        if not guide:
            return 0.0
        total = 0.0
        for value in values:
            total += value if value is not None else 0
        return total / len(guide)

    joint_per = [joint[g][pick(g)] if pick(g) >= 0 else None for g in range(len(guide))]
    limb_per = [
        (limb[g][pick(g)]["score"] if limb[g][pick(g)] else None) if pick(g) >= 0 else None
        for g in range(len(guide))
    ]
    posture = []
    for g, body in enumerate(guide):
        guide_read = classify_posture(body, guide_aspect)
        c = pick(g)
        still_read = (
            still_read_for_guide(
                guide_read, classify_posture(seen[c], detected_aspect), seen[c], detected_aspect
            )
            if c >= 0
            else None
        )
        posture.append(
            {
                "guide": guide_read,
                "still": still_read,
                "mismatch": posture_mismatch(guide_read, still_read) if still_read else False,
                "unsure": posture_unsure(guide_read, still_read) if still_read else False,
            }
        )
    posture_miss = any(pair["mismatch"] for pair in posture)
    gesture_miss = any(
        pick(g) >= 0 and bool(limb[g][pick(g)]) and limb[g][pick(g)]["gestureMiss"] is True
        for g in range(len(guide))
    )
    joint_score = mean_over(joint_per)
    read_limbs = [value for value in limb_per if value is not None]
    limb_score = 0.0
    if read_limbs:
        total = 0.0
        for value in read_limbs:
            total += value
        limb_score = total / len(read_limbs)
    anyone = any(pick(g) >= 0 for g in range(len(guide)))
    limb_miss = (
        method == "limb-angle"
        and custom_pose is True
        and len(read_limbs) > 0
        and limb_score < CUSTOM_POSE_MIN_LIMB_SCORE
    )
    if method != "limb-angle":
        score = joint_score
    elif read_limbs:
        score = limb_verdict_score(
            limb_score, posture_miss or limb_miss, limb_miss and not posture_miss
        )
    elif anyone and not posture_miss:
        score = LIMB_ANGLE_MIN_POSE_MATCH
    else:
        score = 0.0
    lead = limb[0][pick(0)] if guide and pick(0) >= 0 else None
    result = {
        "score": _round2(score),
        "method": method,
        "jointScore": _round2(joint_score),
        "limbScore": _round2(limb_score),
        "gestureMiss": gesture_miss,
        "expectedPeople": len(guide),
        "detectedPeople": sum(
            1 for body in detected["people"] if _limb_count(body) >= MIN_SHARED_LIMBS
        ),
        "extraPeople": max(0, count_prominent_people(detected) - len(guide_people)),
        "perPerson": limb_per if method == "limb-angle" else joint_per,
        "assignment": [
            candidates[pick(g)]["index"] if pick(g) >= 0 else -1 for g in range(len(guide))
        ],
        "posture": posture,
        "postureMiss": posture_miss,
        "postureUnsure": (not posture_miss) and any(pair["unsure"] for pair in posture),
        "offLimbs": lead["off"] if lead else [],
        "limbDeltas": lead["limbs"] if lead else [],
    }
    if custom_pose is True:
        result["limbMiss"] = limb_miss
    return result


def parse_guide(raw):
    """Guide JSON from the app: {"guide": [[{x,y}|null ×18], …], "aspect": w/h}."""
    value = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(value, dict):
        raise ValueError("Castcut guide must be a JSON object with guide and aspect.")
    people = value.get("guide")
    aspect = _js_number(value.get("aspect"))
    if not isinstance(people, list) or not _finite(aspect) or aspect <= 0:
        raise ValueError("Castcut guide needs a guide list and a positive aspect.")
    guide = []
    for body in people:
        if not isinstance(body, list):
            continue
        guide.append(
            [
                {"x": float(point["x"]), "y": float(point["y"])}
                if isinstance(point, dict) and "x" in point and "y" in point
                else None
                for point in body
            ]
        )
    return guide, aspect


# --------------------------------------------------------------------------------------------
# Best of two: day-best-of-two.ts pickBetterTake, generalised to a batch
# --------------------------------------------------------------------------------------------


def pick_best_index(scores):
    """Highest score wins; on a tie the later take (the TS rule: the second unless the first
    is strictly closer). A take without a score loses to one with a score."""
    best = None
    for index, score in enumerate(scores):
        usable = isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score)
        if best is None:
            best = (index, score if usable else None)
            continue
        _, best_score = best
        if not usable:
            if best_score is None:
                best = (index, None)
            continue
        if best_score is None or score >= best_score:
            best = (index, score)
    return best[0] if best else 0


# --------------------------------------------------------------------------------------------
# isolate-mask.ts
# --------------------------------------------------------------------------------------------

SOLID_ALPHA = 200
SUBJECT_ALPHA = 128
SURE_BACKGROUND_ALPHA = 32
HOLE_NEAR_BACKDROP = 48
PLAIN_BACKDROP_SPREAD = 24
PLAIN_BACKDROP_SHARE = 0.8
FAR_FROM_BACKDROP = 96
RIM_RADIUS = 3


def _require_numpy():
    if np is None:
        raise RuntimeError("Castcut mask repair needs numpy (ComfyUI ships it).")


def _label_components(member):
    """4-connected components; labels (0 = not a member), count. cv2 when present, else BFS."""
    member = member.astype(np.uint8)
    try:
        import cv2  # noqa: PLC0415 - optional, fast path

        count, labels = cv2.connectedComponents(member, connectivity=4, ltype=cv2.CV_32S)
        return labels, int(count) - 1
    except ImportError:
        pass
    height, width = member.shape
    labels = np.zeros((height, width), dtype=np.int32)
    flat = member.reshape(-1)
    out = labels.reshape(-1)
    count = 0
    for start in np.flatnonzero(flat):
        if out[start]:
            continue
        count += 1
        out[start] = count
        queue = deque([int(start)])
        while queue:
            p = queue.popleft()
            x = p % width
            for n in (
                p - 1 if x > 0 else -1,
                p + 1 if x < width - 1 else -1,
                p - width if p >= width else -1,
                p + width if p < width * (height - 1) else -1,
            ):
                if n >= 0 and flat[n] and not out[n]:
                    out[n] = count
                    queue.append(n)
    return labels, count


def _dilate(member, radius):
    """Square dilation by `radius` (the TS separable max filter)."""
    height, width = member.shape
    rows = np.zeros_like(member, dtype=bool)
    src = member.astype(bool)
    for dx in range(-radius, radius + 1):
        if dx >= 0:
            rows[:, : width - dx] |= src[:, dx:]
        else:
            rows[:, -dx:] |= src[:, : width + dx]
    out = np.zeros_like(rows)
    for dy in range(-radius, radius + 1):
        if dy >= 0:
            out[: height - dy, :] |= rows[dy:, :]
        else:
            out[-dy:, :] |= rows[: height + dy, :]
    return out


def _color_distance(rgb, color):
    diff = rgb.astype(np.float64) - np.array([color["r"], color["g"], color["b"]], dtype=np.float64)
    return np.sqrt(diff[..., 0] * diff[..., 0] + diff[..., 1] * diff[..., 1] + diff[..., 2] * diff[..., 2])


def repair_subject_mask(alpha_in, rgb, regrow_edges=True):
    """Port of `repairSubjectMask`. alpha_in: uint8 [H,W]; rgb: uint8 [H,W,3+]."""
    _require_numpy()
    alpha_in = np.asarray(alpha_in, dtype=np.uint8)
    rgb = np.asarray(rgb, dtype=np.uint8)[..., :3]
    height, width = alpha_in.shape
    pixels = width * height
    alpha = np.where(alpha_in >= SOLID_ALPHA, 255, alpha_in).astype(np.uint8)
    empty = {
        "alpha": alpha,
        "filledHolePixels": 0,
        "regrownPixels": 0,
        "backdrop": None,
        "plainBackdrop": False,
    }
    if pixels < 16:
        return empty
    background = alpha < SUBJECT_ALPHA
    labels, count = _label_components(background)
    border = np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])
    outside_ids = np.unique(border[border > 0])
    is_outside = np.zeros(count + 1, dtype=bool)
    is_outside[outside_ids] = True
    outside = is_outside[labels]

    sure = (alpha < SURE_BACKGROUND_ALPHA) & outside
    samples = int(sure.sum())
    if samples == 0:
        return empty

    def median(channel):
        histogram = np.bincount(rgb[..., channel][sure], minlength=256)
        seen = 0
        for value in range(256):
            seen += int(histogram[value])
            if seen * 2 >= samples:
                return value
        return 255

    backdrop = {"r": median(0), "g": median(1), "b": median(2)}
    distance = _color_distance(rgb, backdrop)
    close = int(((distance < PLAIN_BACKDROP_SPREAD) & sure).sum())
    plain_backdrop = close / samples >= PLAIN_BACKDROP_SHARE

    # 1. Enclosed holes.
    hole = (labels > 0) & ~outside
    hole_size = np.bincount(labels[hole], minlength=count + 1)
    hole_near = np.bincount(labels[hole & (distance < HOLE_NEAR_BACKDROP)], minlength=count + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        fill_label = np.where(hole_size > 0, hole_near / np.maximum(hole_size, 1) < 0.5, False)
    fill = hole & fill_label[labels]
    alpha[fill] = 255
    filled_hole_pixels = int(fill.sum())

    # 2. Plain backdrop: regrow person-coloured "background" that touches the person.
    regrown_pixels = 0
    if plain_backdrop and regrow_edges:
        far = (alpha < 255) & (distance > FAR_FROM_BACKDROP)
        far_labels, far_count = _label_components(far)
        anchor = (alpha >= SUBJECT_ALPHA) & ~far
        neighbour = np.zeros_like(far)
        neighbour[:, 1:] |= anchor[:, :-1]
        neighbour[:, :-1] |= anchor[:, 1:]
        neighbour[1:, :] |= anchor[:-1, :]
        neighbour[:-1, :] |= anchor[1:, :]
        touching_ids = np.unique(far_labels[far & neighbour])
        touches = np.zeros(far_count + 1, dtype=bool)
        touches[touching_ids[touching_ids > 0]] = True
        regrow = (far_labels > 0) & touches[far_labels]
        alpha[regrow] = 255
        regrown_pixels = int(regrow.sum())

    if filled_hole_pixels + regrown_pixels > 0:
        restored = (alpha == 255) & (alpha_in < SUBJECT_ALPHA)
        near = _dilate(restored, RIM_RADIUS)
        firm = near & (alpha < 255) & (distance >= HOLE_NEAR_BACKDROP)
        alpha[firm] = 255

    return {
        "alpha": alpha,
        "filledHolePixels": filled_hole_pixels,
        "regrownPixels": regrown_pixels,
        "backdrop": backdrop,
        "plainBackdrop": bool(plain_backdrop),
    }


def composite_through_mask(rgba, alpha, fill):
    """Port of `compositeThroughMask`: uint8 RGBA [H,W,4] (or RGB) -> uint8 RGBA."""
    _require_numpy()
    rgba = np.asarray(rgba, dtype=np.uint8)
    height, width = rgba.shape[:2]
    source_alpha = (
        rgba[..., 3].astype(np.float64) if rgba.shape[-1] >= 4 else np.full((height, width), 255.0)
    )
    a = (np.asarray(alpha, dtype=np.float64) / 255) * (source_alpha / 255)
    inv = 1 - a
    out = np.empty((height, width, 4), dtype=np.uint8)
    for channel, key in enumerate(("r", "g", "b")):
        value = rgba[..., channel].astype(np.float64) * a + fill[key] * inv
        out[..., channel] = np.clip(np.floor(value + 0.5), 0, 255).astype(np.uint8)
    out[..., 3] = 255
    return out


def mask_subject_share(alpha):
    _require_numpy()
    alpha = np.asarray(alpha)
    if alpha.size == 0:
        return 0.0
    return float((alpha >= SUBJECT_ALPHA).sum()) / alpha.size


def cutout_looks_isolated(alpha):
    """isolate-subject.ts `cutoutLooksIsolated` on the mask alone."""
    _require_numpy()
    alpha = np.asarray(alpha)
    pixels = alpha.size
    if pixels < 16:
        return False
    background = int((alpha < 48).sum())
    subject = int((alpha > 160).sum())
    return background >= pixels * 0.02 and subject >= pixels * 0.02


def parse_fill(text):
    value = (text or "").strip().lstrip("#")
    if len(value) == 3:
        value = "".join(ch * 2 for ch in value)
    if len(value) != 6:
        raise ValueError(f"Castcut fill must be #rrggbb, got {text!r}.")
    return {"r": int(value[0:2], 16), "g": int(value[2:4], 16), "b": int(value[4:6], 16)}


# --------------------------------------------------------------------------------------------
# Tensor plumbing (torch only inside ComfyUI; plain numpy arrays work for tests)
# --------------------------------------------------------------------------------------------


def _to_numpy(tensor):
    if hasattr(tensor, "detach"):
        return tensor.detach().cpu().numpy()
    return np.asarray(tensor)


def _like(source, array):
    """Return `array` as the same kind of container as `source` (torch tensor or numpy)."""
    if hasattr(source, "detach"):
        import torch  # noqa: PLC0415 - only inside ComfyUI

        return torch.from_numpy(np.ascontiguousarray(array))
    return array


def _image_uint8(image):
    """ComfyUI IMAGE float [B,H,W,C] in 0-1 -> uint8 (exact for 8-bit sources)."""
    return np.clip(np.floor(_to_numpy(image).astype(np.float64) * 255 + 0.5), 0, 255).astype(np.uint8)


def _mask_uint8(mask):
    """MASK float [B,H,W] -> uint8 the way SaveImage writes it (what the app's matte read sees)."""
    values = _to_numpy(mask).astype(np.float32)
    if values.ndim == 2:
        values = values[None]
    return np.clip(np.float32(255.0) * values, 0, 255).astype(np.uint8)


def _resize_mask(mask, height, width):
    if mask.shape == (height, width):
        return mask
    try:
        import cv2  # noqa: PLC0415

        return cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
    except ImportError:
        ys = (np.arange(height) * mask.shape[0] / height).astype(int)
        xs = (np.arange(width) * mask.shape[1] / width).astype(int)
        return mask[ys][:, xs]


def _pose_frames(pose_keypoint):
    if isinstance(pose_keypoint, str):
        try:
            pose_keypoint = json.loads(pose_keypoint)
        except ValueError:
            return []
    if isinstance(pose_keypoint, dict):
        return [pose_keypoint]
    if isinstance(pose_keypoint, list):
        return pose_keypoint
    return []


# --------------------------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------------------------

CATEGORY = "Castcut"


class CastcutPoseScore:
    """DWPose keypoints of each image in a batch scored against the pose guide."""

    DESCRIPTION = _describe(
        "Scores each image's DWPose keypoints against Castcut's pose guide (limb angles + posture)."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pose_keypoint": ("POSE_KEYPOINT",),
                "guide_json": ("STRING", {"multiline": True, "default": ""}),
            },
            "optional": {
                "method": (["limb-angle", "joint-distance"], {"default": "limb-angle"}),
            },
        }

    RETURN_TYPES = ("STRING", "FLOAT")
    RETURN_NAMES = ("scores_json", "first_score")
    FUNCTION = "score"
    CATEGORY = CATEGORY

    def score(self, pose_keypoint, guide_json, method="limb-angle"):
        guide, aspect = parse_guide(guide_json)
        results = []
        for frame in _pose_frames(pose_keypoint):
            detected = parse_openpose_json(frame)
            if detected is None:
                results.append(None)
                continue
            results.append(score_pose_match(guide, aspect, detected, method))
        first = next((r["score"] for r in results if r), 0.0)
        return (json.dumps({"version": CASTCUT_VERSION, "results": results}), float(first))


class CastcutPickBest:
    """Keep the take whose score is highest (ties: the later take)."""

    DESCRIPTION = _describe(
        "Keeps the take with the higher pose score; the other take goes to Castcut Report."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "scores_json": ("STRING", {"forceInput": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "INT", "STRING")
    RETURN_NAMES = ("best", "other", "best_index", "report_json")
    FUNCTION = "pick"
    CATEGORY = CATEGORY

    def pick(self, images, scores_json):
        parsed = json.loads(scores_json) if isinstance(scores_json, str) else scores_json
        results = parsed.get("results", []) if isinstance(parsed, dict) else parsed
        count = int(images.shape[0])
        scores = []
        for index in range(count):
            entry = results[index] if index < len(results) else None
            if isinstance(entry, dict):
                scores.append(entry.get("score"))
            elif isinstance(entry, (int, float)):
                scores.append(entry)
            else:
                scores.append(None)
        best = pick_best_index(scores) if count > 0 else 0
        other = 1 - best if count == 2 else (0 if best != 0 else min(1, count - 1))
        report = {
            "version": CASTCUT_VERSION,
            "kind": "pick-best",
            "bestIndex": best,
            "otherIndex": other,
            "scores": scores,
            "results": results,
        }
        return (images[best : best + 1], images[other : other + 1], best, json.dumps(report))


class CastcutFaceDistance:
    """Cosine distance of each image's largest face to the reference (100 = no face)."""

    DESCRIPTION = _describe(
        "Cosine distance of each image's largest face to a reference (needs ComfyUI_FaceAnalysis)."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "analysis_models": ("ANALYSIS_MODELS",),
                "reference": ("IMAGE",),
                "image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("STRING", "FLOAT")
    RETURN_NAMES = ("distances_json", "first_distance")
    FUNCTION = "measure"
    CATEGORY = CATEGORY

    def measure(self, analysis_models, reference, image):
        if not hasattr(analysis_models, "get_embeds"):
            raise RuntimeError(
                "CastcutFaceDistance needs ComfyUI_FaceAnalysis (FaceAnalysisModels) with insightface."
            )

        def embeds(batch):
            out = []
            for frame in np.clip(_to_numpy(batch) * 255, 0, 255).astype(np.uint8):
                out.append(analysis_models.get_embeds(frame[..., :3]))
            return out

        refs = [e for e in embeds(reference) if e is not None]
        if not refs:
            raise RuntimeError("No face detected in the reference image.")
        ref = np.mean(np.stack(refs), axis=0)
        distances = []
        for emb in embeds(image):
            if emb is None:
                distances.append(100.0)
            elif np.array_equal(ref, emb):
                distances.append(0.0)
            else:
                distances.append(
                    float(1 - np.dot(ref, emb) / (np.linalg.norm(ref) * np.linalg.norm(emb)))
                )
        payload = {"version": CASTCUT_VERSION, "metric": "cosine", "distances": distances}
        return (json.dumps(payload), float(distances[0]) if distances else 100.0)


class CastcutMaskRepair:
    """Repair a matte from the photo's colours and composite the original pixels onto a fill."""

    DESCRIPTION = _describe(
        "Repairs a background-removal matte from the photo's colours and composites onto a fill."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "fill": ("STRING", {"default": "#ffffff"}),
                "regrow_edges": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                # LoadImage's MASK (1 = transparent): a photo with its own transparency keeps it.
                "source_mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("composite", "mask", "report_json")
    FUNCTION = "repair"
    CATEGORY = CATEGORY

    def repair(self, image, mask, fill="#ffffff", regrow_edges=False, source_mask=None):
        fill_rgb = parse_fill(fill)
        pixels = _image_uint8(image)
        masks = _mask_uint8(mask)
        sources = _to_numpy(source_mask).astype(np.float64) if source_mask is not None else None
        if sources is not None and sources.ndim == 2:
            sources = sources[None]
        composites = []
        repaired_masks = []
        reports = []
        for index in range(pixels.shape[0]):
            rgb = pixels[index][..., :3]
            height, width = rgb.shape[:2]
            alpha_in = _resize_mask(masks[min(index, masks.shape[0] - 1)], height, width)
            rgba = np.empty((height, width, 4), dtype=np.uint8)
            rgba[..., :3] = rgb
            if sources is not None and sources[min(index, sources.shape[0] - 1)].shape == (height, width):
                transparent = sources[min(index, sources.shape[0] - 1)]
                rgba[..., 3] = np.clip(np.floor((1 - transparent) * 255 + 0.5), 0, 255).astype(np.uint8)
            else:
                rgba[..., 3] = 255
            result = repair_subject_mask(alpha_in, rgb, regrow_edges=bool(regrow_edges))
            composites.append(composite_through_mask(rgba, result["alpha"], fill_rgb)[..., :3])
            repaired_masks.append(result["alpha"])
            reports.append(
                {
                    "filledHolePixels": result["filledHolePixels"],
                    "regrownPixels": result["regrownPixels"],
                    "backdrop": result["backdrop"],
                    "plainBackdrop": result["plainBackdrop"],
                    "subjectShare": round(mask_subject_share(result["alpha"]), 4),
                    "looksIsolated": cutout_looks_isolated(result["alpha"]),
                }
            )
        composite = np.stack(composites).astype(np.float32) / np.float32(255)
        repaired = np.stack(repaired_masks).astype(np.float32) / np.float32(255)
        report = {"version": CASTCUT_VERSION, "kind": "mask-repair", "fill": fill_rgb, "images": reports}
        return (_like(image, composite), _like(mask, repaired), json.dumps(report))


class CastcutReport:
    """Put the scores in the job's history (`outputs[id].castcut`) and save the other take."""

    DESCRIPTION = _describe(
        "Writes Castcut's check results into the job's history and saves the alternate take."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "report_json": ("STRING", {"forceInput": True}),
            },
            "optional": {
                "alternate": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "castcut-alt"}),
                "extra_json": ("STRING", {"forceInput": True}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ()
    FUNCTION = "report"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def report(
        self,
        report_json,
        alternate=None,
        filename_prefix="castcut-alt",
        extra_json=None,
        prompt=None,
        extra_pnginfo=None,
    ):
        try:
            report = json.loads(report_json) if isinstance(report_json, str) else dict(report_json)
        except ValueError:
            report = {"raw": str(report_json)}
        if extra_json:
            try:
                report["extra"] = json.loads(extra_json)
            except ValueError:
                report["extra"] = extra_json
        if alternate is not None:
            report["alternates"] = save_images(alternate, filename_prefix, prompt, extra_pnginfo)
        # Not under "images": the app takes those as the job's still.
        return {"ui": {"castcut": [report]}}


def save_images(images, filename_prefix, prompt=None, extra_pnginfo=None):
    """SaveImage's file naming, into the output folder; returns view refs."""
    import folder_paths  # noqa: PLC0415 - ComfyUI only
    from PIL import Image  # noqa: PLC0415
    from PIL.PngImagePlugin import PngInfo  # noqa: PLC0415

    array = _to_numpy(images)
    output_dir = folder_paths.get_output_directory()
    full_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
        filename_prefix, output_dir, array.shape[2], array.shape[1]
    )
    refs = []
    for index, frame in enumerate(array):
        img = Image.fromarray(np.clip(255.0 * frame, 0, 255).astype(np.uint8))
        metadata = PngInfo()
        if prompt is not None:
            metadata.add_text("prompt", json.dumps(prompt))
        for key, value in (extra_pnginfo or {}).items():
            metadata.add_text(key, json.dumps(value))
        name = f"{filename.replace('%batch_num%', str(index))}_{counter:05}_.png"
        img.save(os.path.join(full_folder, name), pnginfo=metadata, compress_level=4)
        refs.append({"filename": name, "subfolder": subfolder, "type": "output"})
        counter += 1
    return refs


def _audio_db_levels(waveform, sample_rate, window_s=0.05):
    """Per-window loudness (dB) of a [batch, channels, samples] waveform, channels mixed down."""
    data = waveform.detach().cpu().numpy() if hasattr(waveform, "detach") else np.asarray(waveform)
    mono = np.asarray(data, dtype=np.float64).reshape(-1, data.shape[-1]).mean(axis=0)
    hop = max(1, int(sample_rate * window_s))
    usable = (len(mono) // hop) * hop
    if usable == 0:
        return np.array([10 * math.log10(float(np.mean(mono**2)) + 1e-12)]) if len(mono) else np.array([-120.0])
    power = (mono[:usable].reshape(-1, hop) ** 2).mean(axis=1)
    return 10 * np.log10(power + 1e-12)


def audio_match_level(audio, reference, offset_db=-15.0, max_gain_db=40.0, silent_db=-70.0):
    """Scale `audio` to sit `offset_db` under the spoken level of `reference`.

    The reference (a voice) is measured over its loudest 30% of 50 ms windows, so pauses between
    words don't pull it down; the audio (a room bed) over all of it. A near-silent bed stays as it
    is — it is never pumped up from nothing — and the gain is capped. Returns (audio, gain_db).
    """
    ref = _audio_db_levels(reference["waveform"], reference["sample_rate"])
    ref_db = float(np.mean(np.sort(ref)[-max(1, int(len(ref) * 0.3)):]))
    bed = _audio_db_levels(audio["waveform"], audio["sample_rate"])
    bed_db = 10 * math.log10(float(np.mean(10 ** (bed / 10))) + 1e-12)
    if bed_db < silent_db:
        return audio, 0.0
    gain_db = max(-max_gain_db, min(max_gain_db, ref_db + offset_db - bed_db))
    scaled = dict(audio)
    scaled["waveform"] = audio["waveform"] * (10 ** (gain_db / 20))
    return scaled, gain_db


class CastcutAudioMatchLevel:
    """Scale a sound under another one's spoken level (a room bed under a talking clip's voice)."""

    DESCRIPTION = _describe(
        "Scale audio to sit offset_db under the reference's spoken level (room sound under a voice)."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "reference": ("AUDIO",),
                "offset_db": ("FLOAT", {"default": -15.0, "min": -60.0, "max": 0.0, "step": 0.5}),
            },
        }

    RETURN_TYPES = ("AUDIO", "FLOAT")
    RETURN_NAMES = ("audio", "gain_db")
    FUNCTION = "match"
    CATEGORY = CATEGORY

    def match(self, audio, reference, offset_db=-15.0):
        scaled, gain = audio_match_level(audio, reference, offset_db=offset_db)
        return (scaled, float(gain))


# Whisper pipelines, one per model, loaded on first use (transformers is ComfyUI's own).
_TRANSCRIBERS = {}
#: Below this loudness (dB, its loudest 30% of 50 ms windows) a clip is taken as silent: Whisper
#: makes words up on room tone ("Thank you for watching." on a wordless balcony clip, live).
TRANSCRIBE_SILENT_DB = -50.0
#: The most tokens Whisper may write for a clip: about 8 a second of audio (speech runs 3-4) plus
#: a little, never past the decoder's 448 (#376). A transcript that reaches it ran away.
TRANSCRIBE_TOKENS_PER_SECOND = 8
TRANSCRIBE_TOKENS_BASE = 24
TRANSCRIBE_TOKENS_MAX = 440
#: The longest phrase a loop repeats. Longer, and a whole sentence said again and again would
#: read as a loop (tests: a 9-word line said 8 times is speech).
TRANSCRIBE_LOOP_WORDS = 4
#: A clip longer than Whisper's window is heard in windows this long (seconds).
TRANSCRIBE_CHUNK_S = 30
# Tests: a stand-in for `torch` (its default dtype) and for the pipeline loader.
_TORCH_FOR_TESTS = None
_TRANSCRIBER_FACTORY = None


def _torch_module():
    if _TORCH_FOR_TESTS is not None:
        return _TORCH_FOR_TESTS
    try:
        import torch  # noqa: PLC0415 - ComfyUI's own

        return torch
    except ImportError:  # pragma: no cover - the plain tests have no torch
        return None


class _Float32Default:
    """torch's default dtype as float32 while Whisper loads and runs, then back as it was (#376).

    Another node can leave the process's default dtype at float16, bfloat16 or float64
    (torch.set_default_dtype, never restored); Whisper's generate builds some tensors from it, and
    the running ComfyUI's Whisper then wrote one word until its token cap ("people people ...").
    """

    def __init__(self):
        self.torch = _torch_module()
        self.previous = None

    def __enter__(self):
        if self.torch is not None:
            self.previous = self.torch.get_default_dtype()
            self.torch.set_default_dtype(self.torch.float32)
        return self

    def __exit__(self, *_exc):
        if self.torch is not None and self.previous is not None:
            self.torch.set_default_dtype(self.previous)
        return False


def _load_transcriber(model):
    """Whisper on the CPU, in float32 (#376): small and fast enough for a line check, and clear of
    the GPU's memory and of whatever state a render left on it."""
    if _TRANSCRIBER_FACTORY is not None:
        return _TRANSCRIBER_FACTORY(model)
    from transformers import pipeline  # noqa: PLC0415 - ComfyUI's own

    asr = pipeline("automatic-speech-recognition", model=model, device=-1)
    asr.model.float()
    return asr


def transcribe_max_tokens(seconds):
    """Whisper's token cap for `seconds` of audio (one 30 s window at most)."""
    window = min(max(float(seconds), 0.0), 30.0)
    return int(min(TRANSCRIBE_TOKENS_MAX, TRANSCRIBE_TOKENS_BASE + math.ceil(window * TRANSCRIBE_TOKENS_PER_SECOND)))


def transcript_unheard_reason(text, max_tokens=None, tokens=None):
    """Why a transcript is not what the clip said (#376), or None.

    'repeated': one word or a short phrase (up to 4 words) over and over, most of the text: a
    Whisper stuck in a loop ("people people ...", "thank you so much" x20). 'token-cap': it wrote
    as many tokens as it was allowed, so it never ended on its own.
    """
    import re  # noqa: PLC0415

    words = re.findall(r"[a-z']+", str(text or "").lower())
    for n in range(1, TRANSCRIBE_LOOP_WORDS + 1):
        if len(words) < max(12, 4 * n):
            break
        grams = {}
        for start in range(0, len(words) - n + 1):
            gram = tuple(words[start:start + n])
            grams[gram] = grams.get(gram, 0) + 1
        top = max(grams.values())
        if top >= max(4, math.ceil(12 / n)) and top * n / len(words) >= 0.6:
            return "repeated"
    if max_tokens is not None:
        count = tokens if tokens is not None else len(words)
        if count >= max_tokens - 2:
            return "token-cap"
    return None


def _token_count(asr, text):
    tokenizer = getattr(asr, "tokenizer", None)
    if tokenizer is None:
        return None
    try:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])
    except Exception:  # noqa: BLE001 - a count is only a check
        return None


def hear_audio(audio, model="openai/whisper-base", language="en", _pipeline=None):
    """What `audio` says, and why it couldn't be heard: (text, None) for a transcript ('' when the
    clip is silent), (text, reason) when Whisper's answer is garbled (#376). The text is kept as
    Whisper gave it; the reason says it is not the clip's words."""
    levels = _audio_db_levels(audio["waveform"], audio["sample_rate"])
    loud = float(np.mean(np.sort(levels)[-max(1, int(len(levels) * 0.3)):]))
    if loud < TRANSCRIBE_SILENT_DB:
        return "", None
    data = audio["waveform"]
    data = data.detach().cpu().numpy() if hasattr(data, "detach") else np.asarray(data)
    mono = np.asarray(data, dtype=np.float32).reshape(-1, data.shape[-1]).mean(axis=0)
    rate = int(audio["sample_rate"])
    if rate != 16000:
        count = int(round(len(mono) * 16000 / rate))
        mono = np.interp(np.linspace(0, len(mono) - 1, count), np.arange(len(mono)), mono).astype(np.float32)
    seconds = len(mono) / 16000
    # Each 30 s window may write at most this many tokens; the whole clip, about 8 a second.
    max_tokens = transcribe_max_tokens(seconds)
    whole_cap = TRANSCRIBE_TOKENS_BASE + math.ceil(seconds * TRANSCRIBE_TOKENS_PER_SECOND)
    # Longer than Whisper's 30 s window: heard in 30 s windows (overlapping, joined by the
    # pipeline). Before, a clip over 30 s failed ("requires return_timestamps").
    chunked = {"chunk_length_s": TRANSCRIBE_CHUNK_S} if seconds > TRANSCRIBE_CHUNK_S else {}

    def run(asr):
        with _Float32Default():
            result = asr(
                {"raw": mono, "sampling_rate": 16000},
                generate_kwargs={"language": language, "task": "transcribe", "max_new_tokens": max_tokens},
                **chunked,
            )
        text = str(result.get("text", "") if isinstance(result, dict) else result).strip()
        return text, transcript_unheard_reason(text, whole_cap, _token_count(asr, text))

    if _pipeline is not None:
        return run(_pipeline)
    if model not in _TRANSCRIBERS:
        with _Float32Default():
            _TRANSCRIBERS[model] = _load_transcriber(model)
    text, reason = run(_TRANSCRIBERS[model])
    if reason:
        # A Whisper left in a bad state answers garbled every time: load it again, once.
        print(f"[castcut] Whisper's answer was garbled ({reason}); loading {model} again once.")
        with _Float32Default():
            _TRANSCRIBERS[model] = _load_transcriber(model)
        text, reason = run(_TRANSCRIBERS[model])
    return text, reason


def transcribe_audio(audio, model="openai/whisper-base", language="en", _pipeline=None):
    """What `audio` says, as text ('' when it is silent). `_pipeline` replaces Whisper in tests."""
    return hear_audio(audio, model=model, language=language, _pipeline=_pipeline)[0]


class CastcutTranscribe:
    """What a clip says (Whisper): Castcut checks a talking part said its line and nothing more."""

    DESCRIPTION = _describe(
        "Transcribe audio with Whisper (transformers, on the CPU). Silent audio gives ''. The text is also in the job's history (ui castcut_text); a garbled answer is flagged there (ui castcut_unheard)."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "model": (["openai/whisper-base", "openai/whisper-small"], {"default": "openai/whisper-base"}),
                "language": ("STRING", {"default": "en"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "transcribe"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def transcribe(self, audio, model="openai/whisper-base", language="en"):
        text, unheard = hear_audio(audio, model=model, language=(language or "en").strip() or "en")
        ui = {"castcut_text": [text]}
        if unheard:
            # Not the clip's words (#376): the app reads this as "couldn't hear". The text stays, so
            # an older app's own check (one word over and over) still catches it.
            ui["castcut_unheard"] = [unheard]
        return {"ui": ui, "result": (text,)}


QWEN21_ENCODE_IMAGES = 8
# A reference's VAE latent, by its pixels: a scene's plate and room repeat across its shots.
_REF_LATENTS: "OrderedDict[tuple, object]" = None  # created on first use
_REF_LATENTS_MAX = 24


def qwen21_reference_size(width, height, resolution):
    """The size TextEncodeQwenImage21 resizes a reference to (multiples of 32, about resolution²)."""
    if resolution > 0:
        ratio = width / height
        w = round(math.sqrt(resolution * resolution * ratio) / 32) * 32
        h = round(math.sqrt(resolution * resolution / ratio) / 32) * 32
    else:
        w, h = round(width / 32) * 32, round(height / 32) * 32
    return max(32, w), max(32, h)


def _ref_latent(vae, pixels):
    """vae.encode(pixels), reused when the same VAE saw the same pixels lately."""
    global _REF_LATENTS
    import hashlib
    from collections import OrderedDict

    if _REF_LATENTS is None:
        _REF_LATENTS = OrderedDict()
    data = pixels.detach().cpu().contiguous().numpy().tobytes()
    key = (id(vae), tuple(pixels.shape), hashlib.blake2b(data, digest_size=16).hexdigest())
    hit = _REF_LATENTS.get(key)
    if hit is not None:
        _REF_LATENTS.move_to_end(key)
        return hit
    latent = vae.encode(pixels)
    _REF_LATENTS[key] = latent
    while len(_REF_LATENTS) > _REF_LATENTS_MAX:
        _REF_LATENTS.popitem(last=False)
    return latent


class CastcutEncodeQwenImage21:
    """TextEncodeQwenImage21 for cfg 1: the prompt with its pictures encoded once, not twice.

    The core node also encodes the negative prompt with every reference picture: a second full
    pass of the vision-language encoder that a cfg-1 sampler (BasicGuider, KSampler at cfg 1)
    never reads. Here the negative is the empty prompt without pictures (cheap), carrying the
    same reference latents. Reference latents are reused across jobs by their pixels.
    """

    DESCRIPTION = _describe(
        "Text Encode Qwen Image 2.1 for cfg-1 sampling: the negative is not encoded with the pictures (it is unused at cfg 1), and each reference's VAE latent is reused across jobs. Same resize, conditioning and latent as the core node."
    )

    @classmethod
    def INPUT_TYPES(cls):
        optional = {"vae": ("VAE",)}
        for index in range(1, QWEN21_ENCODE_IMAGES + 1):
            optional[f"image_{index}"] = ("IMAGE",)
        return {
            "required": {
                "clip": ("CLIP",),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True}),
                "resolution": ("INT", {"default": 1024, "min": 0, "max": 4096, "step": 32}),
            },
            "optional": optional,
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "negative", "latent")
    FUNCTION = "encode"
    CATEGORY = CATEGORY

    def encode(self, clip, prompt, resolution=1024, vae=None, **images):
        import torch
        import comfy.model_management
        import comfy.utils
        import node_helpers

        ref_latents = []
        images_vl = []
        latent_w = latent_h = resolution or 1024
        for index in range(1, QWEN21_ENCODE_IMAGES + 1):
            image = images.get(f"image_{index}")
            if image is None:
                continue
            samples = image[:1].movedim(-1, 1)
            width, height = qwen21_reference_size(samples.shape[3], samples.shape[2], resolution)
            if (width, height) == (samples.shape[3], samples.shape[2]):
                pixels = image[:1]
            else:
                pixels = comfy.utils.common_upscale(samples, width, height, "lanczos", "disabled").movedim(1, -1)
            if not images_vl:
                latent_w, latent_h = width, height
            rgb = pixels[:, :, :, :3]
            if pixels.shape[-1] > 3:
                rgb = rgb * pixels[:, :, :, 3:] + (1.0 - pixels[:, :, :, 3:])
            images_vl.append(rgb)
            if vae is not None:
                ref_latents.append(_ref_latent(vae, pixels))

        keep_vision = len(ref_latents) == 0
        positive = clip.encode_from_tokens_scheduled(
            clip.tokenize(prompt, images=images_vl, keep_vision=keep_vision, prevent_empty_text=True)
        )
        negative = clip.encode_from_tokens_scheduled(clip.tokenize("", prevent_empty_text=True))
        if ref_latents:
            positive = node_helpers.conditioning_set_values(positive, {"reference_latents": ref_latents}, append=True)
            negative = node_helpers.conditioning_set_values(negative, {"reference_latents": ref_latents}, append=True)
        latent = torch.zeros(
            [1, 64, latent_h // 16, latent_w // 16], device=comfy.model_management.intermediate_device()
        )
        return (positive, negative, {"samples": latent})


NODE_CLASS_MAPPINGS = {
    "CastcutPoseScore": CastcutPoseScore,
    "CastcutPickBest": CastcutPickBest,
    "CastcutFaceDistance": CastcutFaceDistance,
    "CastcutMaskRepair": CastcutMaskRepair,
    "CastcutReport": CastcutReport,
    "CastcutAudioMatchLevel": CastcutAudioMatchLevel,
    "CastcutTranscribe": CastcutTranscribe,
    "CastcutEncodeQwenImage21": CastcutEncodeQwenImage21,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CastcutPoseScore": "Castcut Pose Score",
    "CastcutPickBest": "Castcut Pick Best",
    "CastcutFaceDistance": "Castcut Face Distance",
    "CastcutMaskRepair": "Castcut Mask Repair",
    "CastcutReport": "Castcut Report",
    "CastcutAudioMatchLevel": "Castcut Audio Match Level",
    "CastcutTranscribe": "Castcut Transcribe",
    "CastcutEncodeQwenImage21": "Castcut Encode Qwen Image 2.1 (cfg 1)",
}


# --------------------------------------------------------------------------------------------
# HTTP routes: checks that do not need the render queue
# --------------------------------------------------------------------------------------------
#
# A face check is a few seconds of work, but queued as a graph it waits for the render in
# progress (45-95 s on Edit 2511). These routes answer directly, from files already in ComfyUI's
# folders, so nothing is downloaded and uploaded again. The app asks GET /castcut/info first and
# falls back to queued graphs when a route is missing.
#
#   GET  /castcut/info                -> version, routes, what the analyzer can do
#   POST /castcut/analyze             -> face-distance / face-boxes (InsightFace buffalo_l)
#   POST /castcut/stage               -> copy an output into input/ under a content name
#   GET  /castcut/object-info-fingerprint -> changes when nodes or model files change
#   POST /castcut/input-delete        -> remove named, old, unqueued files from input/ (1.3.0)
#   GET  /castcut/health              -> queue, VRAM, loaded models, analyzers, usage (1.3.0)
#   GET  /castcut/png-text            -> a PNG's text chunks (the saved graph), not its pixels (1.4.0)

ROUTE_PREFIX = "/castcut"
ROUTES = (
    "info",
    "analyze",
    "stage",
    "object-info-fingerprint",
    "input-delete",
    "health",
    "png-text",
    "editor-workflow",
    "timings",
)
ANALYZE_OPS = ("face-distance", "face-boxes", "face-probe", "pose", "person-poses", "duo-counts")
# An input file younger than this is never deleted, whatever the request says.
INPUT_DELETE_MIN_AGE_SECONDS = 86_400
VIEW_TYPES = ("input", "output", "temp")
ROTATIONS = {"none": 0, "90 degrees": 1, "180 degrees": 2, "270 degrees": 3}


def safe_ref_path(base_dir, filename, subfolder=""):
    """`base_dir/subfolder/filename`, or ValueError when it would leave base_dir."""
    name = str(filename or "").strip()
    if not name or "\x00" in name or "/" in name or "\\" in name or name in (".", ".."):
        raise ValueError("Invalid filename.")
    sub = str(subfolder or "").strip().strip("/")
    if "\x00" in sub or "\\" in sub:
        raise ValueError("Invalid subfolder.")
    root = os.path.realpath(base_dir)
    path = os.path.realpath(os.path.join(root, sub, name))
    if os.path.commonpath([root, path]) != root:
        raise ValueError("Path leaves the folder.")
    return path


def rotation_turns(rotation):
    """Quarter turns for ComfyUI's ImageRotate names ("none", "90 degrees", …)."""
    if rotation not in ROTATIONS:
        raise ValueError(f"Unknown rotation: {rotation}")
    return ROTATIONS[rotation]


def rotate_like_comfy(array, rotation):
    """ImageRotate's `torch.rot90(image, k, dims=[2, 1])` on one H×W×C image."""
    turns = rotation_turns(rotation)
    return array if turns == 0 else np.ascontiguousarray(np.rot90(array, turns, axes=(1, 0)))


def content_input_name(prefix, extension, sha256_hex):
    """The app's contentAddressedInputName: `<prefix>-<16 hex><ext>` (prefix already cleaned)."""
    digest = str(sha256_hex or "").lower()[:16]
    if len(digest) != 16 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Content hash must be hex.")
    stem = str(prefix or "").strip() or "upload"
    if "/" in stem or "\\" in stem or "\x00" in stem:
        raise ValueError("Invalid prefix.")
    ext = str(extension or ".png").lower()
    if not ext.startswith(".") or not ext[1:].isalnum() or len(ext) > 6:
        raise ValueError("Invalid extension.")
    return f"{stem}-{digest}{ext}"


def cosine_face_distance(reference, embedding):
    """FaceEmbedDistance's cosine distance (ComfyUI_FaceAnalysis); 100.0 = no face."""
    if embedding is None:
        return 100.0
    ref = np.asarray(reference, dtype=np.float64)
    emb = np.asarray(embedding, dtype=np.float64)
    if np.array_equal(ref, emb):
        return 0.0
    return float(1 - np.dot(ref, emb) / (np.linalg.norm(ref) * np.linalg.norm(emb)))


def faces_largest_first(faces):
    """InsightFace results, largest box first (ComfyUI_FaceAnalysis' get_face order)."""
    return sorted(
        faces,
        key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]),
        reverse=True,
    )


def face_boxes(faces, width, height):
    """FaceBoundingBox's x / y / width / height (padding 0) for each face, largest first."""
    boxes = []
    for face in faces_largest_first(faces):
        x1, y1, x2, y2 = face["bbox"]
        left, top = int(max(0, x1)), int(max(0, y1))
        right, bottom = int(min(width, x2)), int(min(height, y2))
        boxes.append({"x": left, "y": top, "width": right - left, "height": bottom - top})
    return boxes


def object_info_fingerprint(node_names, file_lists):
    """A short hash of the node list and the model file lists (the input folder left out)."""
    import hashlib  # noqa: PLC0415

    digest = hashlib.sha256()
    for name in sorted(node_names):
        digest.update(name.encode("utf-8", "replace") + b"\n")
    for folder in sorted(file_lists):
        digest.update(b"\0" + folder.encode("utf-8", "replace") + b"\n")
        for item in sorted(file_lists[folder]):
            digest.update(str(item).encode("utf-8", "replace") + b"\n")
    return digest.hexdigest()[:32]


# Wait time vs work time for /castcut/health's usage (1.12.0). A route call runs in the default
# executor; `timed_call` notes how long it waited for a thread, `waited` adds the time spent
# waiting for an analyzer's lock, and `note_model_build` flags a call that loaded a model.
_CALL = threading.local()


def timed_call(stats, submitted, work, *args):
    """Run `work(*args)`; leaves {"waitMs", "built"} in `stats` (also when it raises)."""
    _CALL.active = True
    _CALL.wait_ms = (time.perf_counter() - submitted) * 1000
    _CALL.built = False
    try:
        return work(*args)
    finally:
        stats["waitMs"] = _CALL.wait_ms
        stats["built"] = _CALL.built
        _CALL.active = False


@contextmanager
def waited(lock):
    """Hold `lock`; inside a timed call the time it took to get it counts as wait."""
    started = time.perf_counter()
    with lock:
        if getattr(_CALL, "active", False):
            _CALL.wait_ms += (time.perf_counter() - started) * 1000
        yield


def note_model_build():
    if getattr(_CALL, "active", False):
        _CALL.built = True


# Reference embeddings kept (a plate is embedded once, not on every face call).
FACE_REFERENCE_CACHE_SIZE = 32
# The buffalo_l models a face read needs: the detector (its boxes and the 5 keypoints the
# recognizer aligns with) and the recognizer. The landmark and gender/age models change neither.
FACE_MODULES = ("detection", "recognition")


class FaceAnalyzer:
    """
    InsightFace buffalo_l (detection and recognition), loaded once per provider, as
    ComfyUI_FaceAnalysis loads it. A reference picture on disk is embedded once per
    (provider, path, mtime, size) and kept in a small LRU; a base64 reference never is.
    """

    def __init__(self):
        self._models = {}
        self._lock = threading.Lock()  # the models and faces(), held through inference
        self._cache_lock = threading.Lock()  # the reference cache only, never held during inference
        self._references = OrderedDict()
        self.reference_hits = 0
        self.reference_misses = 0

    @staticmethod
    def available():
        try:
            import insightface.app  # noqa: F401, PLC0415
        except Exception:  # noqa: BLE001 - any import failure means "not here"
            return False
        return True

    def _model(self, provider):
        if provider not in self._models:
            import folder_paths  # noqa: PLC0415 - ComfyUI only
            from insightface.app import FaceAnalysis  # noqa: PLC0415

            root = os.path.join(folder_paths.models_dir, "insightface")
            model = FaceAnalysis(
                name="buffalo_l",
                root=root,
                providers=[f"{provider}ExecutionProvider"],
                allowed_modules=list(FACE_MODULES),
            )
            model.prepare(ctx_id=0, det_size=(640, 640))
            self._models[provider] = model
            note_model_build()
        return self._models[provider]

    def faces(self, rgb, provider="CPU"):
        """get_face: detector sizes 640 down to 320 until a face shows; [] when none."""
        with waited(self._lock):
            model = self._model(provider)
            for size in range(640, 256, -64):
                model.det_model.input_size = (size, size)
                found = model.get(rgb)
                if len(found) > 0:
                    return faces_largest_first(found)
        return []

    def embedding(self, rgb, provider="CPU"):
        found = self.faces(rgb, provider)
        return found[0].normed_embedding if found else None

    def reference_embedding(self, ref, provider="CPU"):
        """`embedding` of a reference (None: no face), cached for a file on disk."""
        if not isinstance(ref, dict) or ref.get("data"):
            return self.embedding(_load_rgb(ref), provider)
        path = _ref_path(ref)
        before = os.stat(path)
        key = (provider, path, before.st_mtime_ns, before.st_size)
        with self._cache_lock:
            if key in self._references:
                self._references.move_to_end(key)
                self.reference_hits += 1
                return self._references[key]
            self.reference_misses += 1
        # Outside the cache lock: faces() takes the model lock.
        embedding = self.embedding(_load_rgb(ref), provider)
        after = os.stat(path)
        if (after.st_mtime_ns, after.st_size) == key[2:]:  # unchanged while it was read
            with self._cache_lock:
                for stale in [k for k in self._references if k[:2] == key[:2] and k != key]:
                    del self._references[stale]
                self._references[key] = embedding
                self._references.move_to_end(key)
                while len(self._references) > FACE_REFERENCE_CACHE_SIZE:
                    self._references.popitem(last=False)
        return embedding

    def reference_cache(self):
        with self._cache_lock:
            return {
                "size": len(self._references),
                "hits": self.reference_hits,
                "misses": self.reference_misses,
            }


def _reference_embedding(analyzer, ref, provider):
    cached = getattr(analyzer, "reference_embedding", None)
    if cached is not None:
        return cached(ref, provider)
    return analyzer.embedding(_load_rgb(ref), provider)


_ANALYZER = None


def _analyzer():
    global _ANALYZER  # noqa: PLW0603 - one loaded model per ComfyUI process
    if _ANALYZER is None:
        _ANALYZER = FaceAnalyzer()
    return _ANALYZER


def _ref_path(ref):
    import folder_paths  # noqa: PLC0415 - ComfyUI only

    kind = str((ref or {}).get("type") or "output")
    if kind not in VIEW_TYPES:
        raise ValueError("Invalid type.")
    return safe_ref_path(
        folder_paths.get_directory_by_type(kind), ref.get("filename"), ref.get("subfolder") or ""
    )


def _load_rgb(ref):
    """LoadImage's pixels (EXIF turned, RGB) from a ref or base64 `data`, as uint8 H×W×3."""
    import base64  # noqa: PLC0415
    import io  # noqa: PLC0415

    from PIL import Image, ImageOps  # noqa: PLC0415

    if isinstance(ref, dict) and ref.get("data"):
        image = Image.open(io.BytesIO(base64.b64decode(ref["data"])))
    else:
        image = Image.open(_ref_path(ref))
    image = ImageOps.exif_transpose(image).convert("RGB")
    return np.array(image)


def analyze_request(body, analyzer, pose_analyzer=None, person_reader=None):
    """The work behind POST /castcut/analyze (no aiohttp, for tests)."""
    op = body.get("op")
    provider = body.get("provider") or "CPU"
    if provider not in ("CPU", "CUDA"):
        raise ValueError("provider must be CPU or CUDA.")
    if op == "face-distance":
        reference = _reference_embedding(analyzer, body.get("reference"), provider)
        if reference is None:
            return {"op": op, "error": "no-face-in-reference"}
        distances = [
            cosine_face_distance(reference, analyzer.embedding(_load_rgb(ref), provider))
            for ref in body.get("images") or []
        ]
        return {"op": op, "metric": "cosine", "distances": distances}
    if op == "face-boxes":
        rgb = _load_rgb(body.get("image"))
        results = []
        for rotation in body.get("rotations") or ["none"]:
            turned = rotate_like_comfy(rgb, rotation)
            height, width = turned.shape[:2]
            boxes = face_boxes(analyzer.faces(turned, provider), width, height)
            results.append({"rotation": rotation, "boxes": boxes})
            if boxes and body.get("stopAtFirst", True):
                break
        return {"op": op, "results": results}
    if op == "face-probe":
        reference = _reference_embedding(analyzer, body.get("reference"), provider)
        if reference is None:
            return {"op": op, "error": "no-face-in-reference"}
        rgb = _load_rgb(body.get("image"))
        faces = probe_faces(
            rgb,
            analyzer.faces(rgb, provider),
            lambda crop: analyzer.embedding(crop, provider),
            reference,
            padding_percent=float(body.get("paddingPercent", 0.3)),
            count=int(body.get("count", 2)),
        )
        return {"op": op, "metric": "cosine", "faces": faces}
    if op == "pose":
        if pose_analyzer is None or not pose_analyzer.available():
            return {"op": op, "error": "no-dwpose"}
        text = pose_analyzer.openpose_json(
            _load_rgb(body.get("image")),
            hands=body.get("hands", True) is not False,
            body=body.get("body", True) is not False,
            face=body.get("face", False) is True,
        )
        return {"op": op, "openpose_json": text}
    if op == "person-poses":
        if (
            pose_analyzer is None
            or not pose_analyzer.available()
            or person_reader is None
            or not person_reader.available()
        ):
            return {"op": op, "error": "no-person-read"}
        model_name = str(body.get("model") or "segm/person_yolov8m-seg.pt")
        if "/" in model_name.strip("/").split("/", 1)[-1] or ".." in model_name:
            raise ValueError("Invalid model name.")
        texts = person_reader.poses(
            _load_rgb(body.get("image")),
            pose_analyzer,
            model_name,
            count=max(1, min(4, int(body.get("count", 2)))),
        )
        return {"op": op, "openpose_json": texts}
    if op == "duo-counts":
        if (
            pose_analyzer is None
            or not pose_analyzer.available()
            or person_reader is None
            or not person_reader.available()
            or not person_reader.counts_available()
        ):
            return {"op": op, "error": "no-duo-counts"}
        models = {}
        for key, spec in (body.get("models") or {}).items():
            name = str((spec or {}).get("model") or "")
            if key not in ("faces", "hands", "penises", "vaginas") or not name:
                raise ValueError("Invalid models.")
            if ".." in name or "/" in name.strip("/").split("/", 1)[-1]:
                raise ValueError("Invalid model name.")
            models[key] = (name, bool((spec or {}).get("segm")))
        rgb = _load_rgb(body.get("image"))
        counts = person_reader.counts(rgb, models, threshold=float(body.get("threshold", 0.5)))
        pose = pose_analyzer.openpose_json(rgb, hands=False, body=True, face=False)
        return {"op": op, "counts": counts, "openpose_json": pose}
    raise ValueError(f"Unknown op: {op}")


def stage_request(body):
    """The work behind POST /castcut/stage: copy a ComfyUI file into input/ under its content name."""
    import hashlib  # noqa: PLC0415
    import shutil  # noqa: PLC0415

    import folder_paths  # noqa: PLC0415 - ComfyUI only

    source = _ref_path(body)
    with open(source, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    name = content_input_name(body.get("prefix"), body.get("extension"), digest)
    input_dir = folder_paths.get_input_directory()
    target = safe_ref_path(input_dir, name)
    reused = os.path.exists(target) and os.path.getsize(target) == os.path.getsize(source)
    if not reused:
        temp = f"{target}.part"
        shutil.copyfile(source, temp)
        os.replace(temp, target)
    return {"name": name, "subfolder": "", "type": "input", "reused": reused}


def fingerprint_request():
    import folder_paths  # noqa: PLC0415 - ComfyUI only
    import nodes  # noqa: PLC0415 - ComfyUI only

    lists = {}
    for folder in folder_paths.folder_names_and_paths:
        if folder in ("custom_nodes", "configs"):
            continue
        try:
            lists[folder] = folder_paths.get_filename_list(folder)
        except Exception:  # noqa: BLE001 - a folder type this ComfyUI can't list
            continue
    return {"fingerprint": object_info_fingerprint(nodes.NODE_CLASS_MAPPINGS.keys(), lists)}


def probe_faces(rgb, faces, embed, reference, padding_percent=0.3, count=2):
    """
    The Face finish probe graph (face-finish.ts buildLeadFaceProbeGraph): FaceBoundingBox with
    `padding_percent` at index 0..count-1, each crop compared with the reference by
    FaceEmbedDistance. As FaceBoundingBox does, one face answers every index and an index past the
    last face answers the last. `x` is the padded box's left edge. [] when there is no face.
    """
    from PIL import Image  # noqa: PLC0415

    ordered = faces_largest_first(faces)
    if not ordered:
        return []
    image = Image.fromarray(rgb)
    out = []
    for index in range(count):
        face = ordered[0 if len(ordered) == 1 else min(index, len(ordered) - 1)]
        x1, y1, x2, y2 = face["bbox"]
        width, height = x2 - x1, y2 - y1
        left = int(max(0, x1 - int(width * padding_percent)))
        top = int(max(0, y1 - int(height * padding_percent)))
        right = int(min(image.width, x2 + int(width * padding_percent)))
        bottom = int(min(image.height, y2 + int(height * padding_percent)))
        crop = np.array(image.crop((left, top, right, bottom)))
        out.append({"x": left, "distance": cosine_face_distance(reference, embed(crop))})
    return out


POSE_DET_FILENAME = "yolox_l.onnx"
POSE_POSE_FILENAME = "dw-ll_ucoco_384.onnx"
# onnxruntime threads for a pose read: fast on the CPU without taking every core from the CPU
# side of a render.
POSE_ORT_THREADS = 4
POSE_BACKEND_OWN = "onnxruntime-cpu"
POSE_BACKEND_SHARED = "controlnet_aux"


class PoseAnalyzer:
    """
    comfyui_controlnet_aux's DWPose (its detector class and annotator call, so its keypoints) on
    this pack's own CPU onnxruntime sessions, POSE_ORT_THREADS threads. A pose read never takes
    GPU memory from a render and never shares controlnet_aux's cached model (the module global
    that `DwposeDetector.from_pretrained` returns) with a queued DWPreprocessor. Same models and
    defaults as the app's pose-check graph (DWPreprocessor with its Python defaults:
    yolox_l.onnx, dw-ll_ucoco_384.onnx, resolution 512).

    When onnxruntime won't import or its sessions can't be made, it falls back to controlnet_aux's
    own model, as before 1.12.0. The log says so once, and /castcut/health shows the backend and
    how many reads took the fallback.
    """

    def __init__(self):
        self._model = None
        self._lock = threading.Lock()
        self.backend = None
        self.fallback_reason = None
        self.fallback_reads = 0

    @staticmethod
    def _wrapper():
        import sys  # noqa: PLC0415

        try:
            import nodes  # noqa: PLC0415 - ComfyUI only
        except Exception:  # noqa: BLE001
            return None
        node = nodes.NODE_CLASS_MAPPINGS.get("DWPreprocessor")
        module = sys.modules.get(getattr(node, "__module__", "")) if node else None
        needed = ("DwposeDetector", "common_annotator_call", "DWPOSE_MODEL_NAME")
        return module if module and all(hasattr(module, name) for name in needed) else None

    def available(self):
        return self._wrapper() is not None

    @staticmethod
    def _own_detector(wrapper):
        """A DwposeDetector on new CPU onnxruntime sessions; controlnet_aux's global is untouched."""
        import sys  # noqa: PLC0415

        import onnxruntime  # noqa: PLC0415

        detector = wrapper.DwposeDetector
        package = sys.modules[detector.__module__]
        wholebody = sys.modules[f"{detector.__module__}.wholebody"]
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = POSE_ORT_THREADS
        options.inter_op_num_threads = 1

        def session(filename):
            path = package.custom_hf_download(wrapper.DWPOSE_MODEL_NAME, filename)
            return onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])

        # What Wholebody.__init__ sets, with our sessions (its inference functions take an
        # onnxruntime session as they take an OpenCV net).
        model = wholebody.Wholebody(None, None)
        model.det, model.det_filename = session(POSE_DET_FILENAME), POSE_DET_FILENAME
        model.pose, model.pose_filename = session(POSE_POSE_FILENAME), POSE_POSE_FILENAME
        model.pose_input_size = wholebody.guess_onnx_input_shape_dtype(POSE_POSE_FILENAME)[0]
        return detector(model)

    @staticmethod
    def _shared_detector(wrapper):
        """Before 1.12.0: controlnet_aux's own cached model (shared with the queue's DWPose)."""
        import sys  # noqa: PLC0415

        import torch  # noqa: PLC0415

        detector = wrapper.DwposeDetector
        wholebody = sys.modules.get(f"{detector.__module__}.wholebody")
        original = getattr(wholebody, "get_ort_providers", None)
        if wholebody is not None and original is not None:
            # Only while the sessions are made.
            wholebody.get_ort_providers = lambda: ["CPUExecutionProvider"]
        try:
            return detector.from_pretrained(
                wrapper.DWPOSE_MODEL_NAME,
                wrapper.DWPOSE_MODEL_NAME,
                det_filename=POSE_DET_FILENAME,
                pose_filename=POSE_POSE_FILENAME,
                torchscript_device=torch.device("cpu"),
            )
        finally:
            if wholebody is not None and original is not None:
                wholebody.get_ort_providers = original

    def _detector(self, wrapper):
        if self._model is None:
            note_model_build()
            try:
                self._model = self._own_detector(wrapper)
                self.backend = POSE_BACKEND_OWN
                print(f"[castcut] Pose reads: own onnxruntime CPU sessions, {POSE_ORT_THREADS} threads.")
            except Exception as error:  # noqa: BLE001 - any failure takes the old path
                reason = f"{type(error).__name__}: {error}"
                if reason != self.fallback_reason:  # once, even if the fallback below fails too and we retry
                    print(
                        f"[castcut] Pose reads: onnxruntime CPU sessions failed ({reason});"
                        " using controlnet_aux's shared DWPose instead."
                    )
                self.fallback_reason = reason
                self._model = self._shared_detector(wrapper)
                self.backend = POSE_BACKEND_SHARED
        if self.backend == POSE_BACKEND_SHARED:
            self.fallback_reads += 1
        return self._model

    def status(self):
        """For /castcut/health: which backend reads poses, and how many reads took the fallback."""
        return {
            "backend": self.backend,
            "threads": POSE_ORT_THREADS if self.backend == POSE_BACKEND_OWN else None,
            "fallbackReads": self.fallback_reads,
            "fallbackReason": self.fallback_reason,
        }

    def openpose_json(self, rgb, hands=True, body=True, face=False, resolution=512):
        import torch  # noqa: PLC0415

        # LoadImage's float pixels.
        tensor = torch.from_numpy(rgb.astype(np.float32) / 255.0)[None]
        return self.openpose_json_tensor(tensor, hands, body, face, resolution)

    def openpose_json_tensor(self, tensor, hands=True, body=True, face=False, resolution=512):
        """The DWPreprocessor node's `openpose_json` for an IMAGE tensor (B×H×W×C floats)."""
        wrapper = self._wrapper()
        if wrapper is None:
            raise RuntimeError("DWPose (comfyui_controlnet_aux) is not installed.")
        with waited(self._lock):
            model = self._detector(wrapper)
            # The node's own call (no progress bar sent).
            dicts = []

            def run(image, **kwargs):
                pose_image, openpose = model(image, **kwargs)
                dicts.append(openpose)
                return pose_image

            wrapper.common_annotator_call(
                run,
                tensor,
                show_pbar=False,
                include_hand=hands,
                include_face=face,
                include_body=body,
                image_and_json=True,
                resolution=resolution,
                xinsr_stick_scaling=False,
            )
        return json.dumps(dicts, indent=4)


class PersonReader:
    """
    The app's two-person pose read (pose-person-reads.ts buildPersonReadGraph) in-process: the
    Impact Pack's person segmentation (YOLO pinned to the CPU), each of the largest people alone
    on grey, DWPose (PoseAnalyzer, CPU) on each. The graph's own node functions, so its masks;
    only the device differs.
    """

    def __init__(self):
        import threading  # noqa: PLC0415

        self._detectors = {}
        self._lock = threading.Lock()

    @staticmethod
    def available():
        try:
            import nodes  # noqa: PLC0415 - ComfyUI only
        except Exception:  # noqa: BLE001
            return False
        needed = (
            "UltralyticsDetectorProvider",
            "SegmDetectorSEGS",
            "ImpactSEGSOrderedFilter",
            "SegsToCombinedMask",
        )
        return all(name in nodes.NODE_CLASS_MAPPINGS for name in needed)

    @staticmethod
    def counts_available():
        try:
            import nodes  # noqa: PLC0415 - ComfyUI only
        except Exception:  # noqa: BLE001
            return False
        needed = ("BboxDetectorSEGS", "SegmDetectorSEGS", "ImpactCount_Elts_in_SEGS")
        return all(name in nodes.NODE_CLASS_MAPPINGS for name in needed)

    def _segm_detector(self, model_name):
        return self._detector(model_name, segm=True)

    def _detector(self, model_name, segm):
        key = (model_name, segm)
        if key not in self._detectors:
            import nodes  # noqa: PLC0415 - ComfyUI only

            provider = nodes.NODE_CLASS_MAPPINGS["UltralyticsDetectorProvider"]()
            bbox, segm_detector = provider.doit(model_name)
            detector = segm_detector if segm else bbox
            real = getattr(detector, "bbox_model", None)
            if real is None:
                kind = "segmentation" if segm else "box"
                raise RuntimeError(f"{model_name} is not a {kind} model.")

            class CpuYolo:
                """The YOLO model, always asked to run on the CPU."""

                def __call__(self, *args, **kwargs):
                    kwargs["device"] = "cpu"
                    return real(*args, **kwargs)

                def __getattr__(self, name):
                    return getattr(real, name)

            detector.bbox_model = CpuYolo()
            self._detectors[key] = detector
            note_model_build()
        return self._detectors[key]

    def counts(self, rgb, models, threshold=0.5, dilation=0, crop_factor=1, drop_size=10):
        """
        The duo count graph's detector counts (duo-still-check.ts buildDuoCountGraph) in-process:
        UltralyticsDetectorProvider → Bbox/SegmDetectorSEGS → ImpactCount_Elts_in_SEGS for each
        `{key: (model_name, segm)}`. Same nodes and settings as the graph; YOLO on the CPU.
        """
        import torch  # noqa: PLC0415

        import nodes  # noqa: PLC0415 - ComfyUI only

        mappings = nodes.NODE_CLASS_MAPPINGS
        image = torch.from_numpy(rgb.astype(np.float32) / 255.0)[None]
        out = {}
        with waited(self._lock):
            for key, (model_name, segm) in models.items():
                detector = self._detector(model_name, segm)
                node = mappings["SegmDetectorSEGS" if segm else "BboxDetectorSEGS"]()
                segs = node.doit(detector, image, threshold, dilation, crop_factor, drop_size, "all")[0]
                out[key] = int(mappings["ImpactCount_Elts_in_SEGS"]().doit(segs)[0])
        return out

    def poses(self, rgb, pose_analyzer, model_name, count=2, threshold=0.35, dilation=6,
              crop_factor=1, drop_size=40, grey=0x808080):
        import torch  # noqa: PLC0415

        import node_helpers  # noqa: PLC0415 - ComfyUI only
        import nodes  # noqa: PLC0415 - ComfyUI only
        from comfy_extras.nodes_mask import composite  # noqa: PLC0415 - ComfyUI only

        mappings = nodes.NODE_CLASS_MAPPINGS
        image = torch.from_numpy(rgb.astype(np.float32) / 255.0)[None]
        with waited(self._lock):
            segm = self._segm_detector(model_name)
            segs = mappings["SegmDetectorSEGS"]().doit(
                segm, image, threshold, dilation, crop_factor, drop_size, "all"
            )[0]
            height, width = image.shape[1], image.shape[2]
            backdrop = nodes.EmptyImage().generate(width, height, 1, grey)[0]
            alone_images = []
            for index in range(count):
                taken = mappings["ImpactSEGSOrderedFilter"]().doit(segs, "area(=w*h)", True, index, 1)[0]
                mask = mappings["SegsToCombinedMask"]().doit(taken)[0]
                # ImageCompositeMasked.execute, x = y = 0, no resize.
                destination, source = node_helpers.image_alpha_fix(backdrop, image)
                destination = destination.clone().movedim(-1, 1)
                alone = composite(destination, source.movedim(-1, 1), 0, 0, mask, 1, False).movedim(1, -1)
                alone_images.append(alone)
        return [pose_analyzer.openpose_json_tensor(alone) for alone in alone_images]


_PERSON_READER = None


def _person_reader():
    global _PERSON_READER  # noqa: PLW0603 - one detector per ComfyUI process
    if _PERSON_READER is None:
        _PERSON_READER = PersonReader()
    return _PERSON_READER


# What the routes answered since ComfyUI started, for /castcut/health: {key: {served, errors, ms,
# ...}}. `ms` is every call's whole time (avgMs, as before 1.12.0); a served call that loaded no
# model is also split into wait (for an executor thread and the analyzer's lock) and work. Calls
# that loaded a model and errors are counted on their own.
USAGE = {}
_STARTED = None


def record_usage(key, ok, elapsed_ms, wait_ms=None, built=False):
    """Count one route call (an analyze op, or a route name). `wait_ms` None: not split."""
    entry = USAGE.setdefault(
        key,
        {"served": 0, "errors": 0, "ms": 0.0, "split": 0, "waitMs": 0.0, "workMs": 0.0,
         "builds": 0, "buildMs": 0.0, "errorMs": 0.0},
    )
    elapsed = float(elapsed_ms)
    if ok:
        entry["served"] += 1
    else:
        entry["errors"] += 1
    entry["ms"] += elapsed
    if not ok:
        entry["errorMs"] += elapsed
    elif built:
        entry["builds"] += 1
        entry["buildMs"] += elapsed
    elif wait_ms is not None:
        wait = min(max(0.0, float(wait_ms)), elapsed)
        entry["split"] += 1
        entry["waitMs"] += wait
        entry["workMs"] += elapsed - wait


class StageTimer:
    """
    When each node of each job ran (ENGINE_PLAN.md phase 1): the time it started, its first
    progress step (a sampler's model is moved to the GPU before it, so start to first step is
    the load), and when the next node started or the job ended. Fed ComfyUI's own events
    (execution_start, executing, progress, execution_cached, execution_success / _error /
    _interrupted) by a wrapper on PromptServer.send_sync, for every job whoever queued it. Keeps
    the last MAX_JOBS jobs. Times are ms since the epoch.
    """

    MAX_JOBS = 400

    def __init__(self, clock=None):
        import threading  # noqa: PLC0415
        import time  # noqa: PLC0415

        self._clock = clock or (lambda: int(time.time() * 1000))
        self._lock = threading.Lock()
        self._jobs = {}
        self._order = []

    def _job(self, prompt_id):
        job = self._jobs.get(prompt_id)
        if job is None:
            job = {"started": None, "ended": None, "outcome": None, "cached": [], "nodes": []}
            self._jobs[prompt_id] = job
            self._order.append(prompt_id)
            while len(self._order) > self.MAX_JOBS:
                self._jobs.pop(self._order.pop(0), None)
        return job

    @staticmethod
    def _close(job, at):
        if job["nodes"] and job["nodes"][-1].get("end") is None:
            job["nodes"][-1]["end"] = at

    def note(self, event, data):
        """One ComfyUI event (send_sync's event and data); anything not a job's is ignored."""
        if not isinstance(data, dict):
            return
        prompt_id = data.get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id:
            return
        at = self._clock()
        with self._lock:
            if event == "execution_start":
                job = self._job(prompt_id)
                job["started"] = at
            elif event == "execution_cached":
                job = self._job(prompt_id)
                job["cached"] = [str(node) for node in data.get("nodes") or []]
            elif event == "executing":
                job = self._job(prompt_id)
                self._close(job, at)
                node = data.get("node")
                if node is not None:
                    job["nodes"].append({"id": str(node), "start": at, "firstStep": None, "end": None})
            elif event == "progress":
                job = self._jobs.get(prompt_id)
                if job and job["nodes"]:
                    last = job["nodes"][-1]
                    if str(data.get("node")) == last["id"] and last["firstStep"] is None:
                        last["firstStep"] = at
            elif event in ("execution_success", "execution_error", "execution_interrupted"):
                job = self._job(prompt_id)
                self._close(job, at)
                job["ended"] = at
                job["outcome"] = event.replace("execution_", "")

    def timings(self, prompt_id):
        """A job's record (a copy), or None when this ComfyUI didn't see it since it started."""
        with self._lock:
            job = self._jobs.get(prompt_id)
            if job is None:
                return None
            return {
                "promptId": prompt_id,
                "started": job["started"],
                "ended": job["ended"],
                "outcome": job["outcome"],
                "cached": list(job["cached"]),
                "nodes": [dict(node) for node in job["nodes"]],
            }


STAGE_TIMER = StageTimer()


def hook_stage_timer(server, timer=STAGE_TIMER):
    """Wrap the server's send_sync so every job event reaches the timer (once)."""
    original = getattr(server, "send_sync", None)
    if original is None or getattr(original, "_castcut_timed", False):
        return False

    def send_sync(event, data, sid=None):
        try:
            timer.note(event, data)
        except Exception:  # noqa: BLE001 - timing never breaks a render
            pass
        return original(event, data, sid)

    send_sync._castcut_timed = True
    server.send_sync = send_sync
    return True


def timings_request(query):
    prompt_id = str(query.get("prompt_id") or "").strip()
    if not prompt_id:
        raise ValueError("prompt_id is required.")
    found = STAGE_TIMER.timings(prompt_id)
    return found if found is not None else {"promptId": prompt_id, "unknown": True}


def usage_payload():
    return {
        "since": _STARTED,
        "routes": {
            key: {
                "served": value["served"],
                "errors": value["errors"],
                "avgMs": round(value["ms"] / max(1, value["served"] + value["errors"]), 1),
                # 1.12.0: served calls that loaded no model, split; the rest on their own.
                "split": value["split"],
                "avgWaitMs": round(value["waitMs"] / max(1, value["split"]), 1),
                "avgWorkMs": round(value["workMs"] / max(1, value["split"]), 1),
                "builds": value["builds"],
                "avgBuildMs": round(value["buildMs"] / max(1, value["builds"]), 1),
                "avgErrorMs": round(value["errorMs"] / max(1, value["errors"]), 1),
            }
            for key, value in sorted(USAGE.items())
        },
    }


def png_text(path):
    """A PNG's text chunks (ComfyUI's `prompt` / `workflow`) without decoding its pixels."""
    from PIL import Image  # noqa: PLC0415

    with Image.open(path) as image:
        info = dict(getattr(image, "text", None) or image.info)
    return {key: value for key, value in info.items() if isinstance(value, str)}


def png_text_request(query):
    chunks = png_text(_ref_path(query))
    wanted = [name for name in (query.get("keys") or "prompt").split(",") if name]
    return {name: chunks.get(name) for name in wanted}


def plan_input_delete(names, input_dir, queue_text, now, min_age_seconds):
    """
    Which of `names` may go: plain names in the input folder's top level, at least
    `min_age_seconds` old (never under a day), not named by a running or pending job.
    Returns (paths to delete, skipped [{name, reason}]).
    """
    min_age = max(INPUT_DELETE_MIN_AGE_SECONDS, int(min_age_seconds or 0))
    delete, skipped, seen = [], [], set()
    for raw in names:
        name = str(raw or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        try:
            path = safe_ref_path(input_dir, name)
        except ValueError:
            skipped.append({"name": name, "reason": "invalid-name"})
            continue
        if name in queue_text:
            skipped.append({"name": name, "reason": "in-queue"})
            continue
        if not os.path.isfile(path):
            skipped.append({"name": name, "reason": "missing"})
            continue
        if now - os.path.getmtime(path) < min_age:
            skipped.append({"name": name, "reason": "too-new"})
            continue
        delete.append(path)
    return delete, skipped


def input_delete_request(body, queue_text):
    import time  # noqa: PLC0415

    import folder_paths  # noqa: PLC0415 - ComfyUI only

    names = body.get("names")
    if not isinstance(names, list) or len(names) > 50_000:
        raise ValueError("names must be a list (at most 50,000).")
    paths, skipped = plan_input_delete(
        names,
        folder_paths.get_input_directory(),
        queue_text,
        time.time(),
        body.get("minAgeSeconds"),
    )
    deleted, freed = [], 0
    for path in paths:
        try:
            size = os.path.getsize(path)
            os.remove(path)
        except OSError as error:
            skipped.append({"name": os.path.basename(path), "reason": f"error: {error.strerror}"})
            continue
        deleted.append(os.path.basename(path))
        freed += size
    return {"deleted": deleted, "freedBytes": freed, "skipped": skipped}


def health_payload(queue_counts):
    payload = {
        "version": CASTCUT_VERSION,
        "queue": queue_counts,
        "faceAnalysis": FaceAnalyzer.available(),
        "dwpose": PoseAnalyzer().available(),
        "personRead": PersonReader.available(),
        "usage": usage_payload(),
        "analyzersLoaded": {
            "face": bool(_ANALYZER and _ANALYZER._models),
            "pose": bool(_POSE_ANALYZER and _POSE_ANALYZER._model is not None),
        },
        # 1.12.0: the pose reads' backend (None until the first read) and fallback reads.
        "poseBackend": (_POSE_ANALYZER or PoseAnalyzer()).status(),
        # 1.12.0: reference embeddings kept, and how often a face call found its reference there.
        "faceReferences": _ANALYZER.reference_cache() if _ANALYZER else {"size": 0, "hits": 0, "misses": 0},
    }
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            payload["vram"] = {"freeBytes": int(free), "totalBytes": int(total)}
    except Exception:  # noqa: BLE001
        pass
    try:
        import comfy.model_management as mm  # noqa: PLC0415 - ComfyUI only

        payload["loadedModels"] = [
            type(getattr(getattr(loaded, "model", None), "model", None)).__name__
            for loaded in list(getattr(mm, "current_loaded_models", []))
        ]
    except Exception:  # noqa: BLE001
        pass
    return payload


_POSE_ANALYZER = None


def _pose_analyzer():
    global _POSE_ANALYZER  # noqa: PLW0603 - one DWPose copy per ComfyUI process
    if _POSE_ANALYZER is None:
        _POSE_ANALYZER = PoseAnalyzer()
    return _POSE_ANALYZER


# "Open in ComfyUI": ComfyUI serves a pack folder's example_workflows/ as templates
# (/api/workflow_templates/<pack folder>/<name>.json, registered at startup), and its editor
# opens one straight onto the canvas from `?template=<name>&source=<pack folder>`. The app writes
# the still's graph here so the link opens it — no digging in the Workflows sidebar.
PACK_DIR = os.path.dirname(os.path.abspath(__file__))
EDITOR_WORKFLOWS_DIR = os.path.join(PACK_DIR, "example_workflows")
EDITOR_WORKFLOW_PREFIX = "castcut-"
EDITOR_WORKFLOW_KEEP = 20
# The folder must exist when ComfyUI starts for its templates route to be registered.
EDITOR_WORKFLOWS_AT_START = os.path.isdir(EDITOR_WORKFLOWS_DIR)
_TEMPLATE_NAME_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")


def _template_name_ok(name):
    return 0 < len(name) <= 120 and set(name) <= _TEMPLATE_NAME_CHARS


def editor_template_source():
    """The `source` ComfyUI serves this pack's example_workflows under, or None.

    A single-file install (castcut_nodes.py loose in custom_nodes/) has no folder of its own —
    ComfyUI names its templates by the file's full path, which the editor cannot load.
    """
    if not os.path.isfile(os.path.join(PACK_DIR, "__init__.py")):
        return None
    name = os.path.basename(PACK_DIR)
    return name if _template_name_ok(name) else None


def editor_workflow_request(body):
    source = editor_template_source()
    if source is None:
        return {"source": None, "reason": "single-file"}
    if not EDITOR_WORKFLOWS_AT_START:
        return {"source": None, "reason": "restart"}
    name = str(body.get("name") or "")
    workflow = body.get("workflow")
    if not _template_name_ok(name):
        raise ValueError("name: letters, digits, '.', '_' and '-' only.")
    if not isinstance(workflow, dict) or not isinstance(workflow.get("nodes"), list):
        raise ValueError("workflow must be a ComfyUI editor workflow.")
    template = name if name.startswith(EDITOR_WORKFLOW_PREFIX) else EDITOR_WORKFLOW_PREFIX + name
    path = os.path.join(EDITOR_WORKFLOWS_DIR, template + ".json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(workflow, handle)
    # Keep the newest few: the folder also lists in ComfyUI's template browser.
    ours = sorted(
        (entry for entry in os.listdir(EDITOR_WORKFLOWS_DIR)
         if entry.startswith(EDITOR_WORKFLOW_PREFIX) and entry.endswith(".json")),
        key=lambda entry: os.path.getmtime(os.path.join(EDITOR_WORKFLOWS_DIR, entry)),
        reverse=True,
    )
    for stale in ours[EDITOR_WORKFLOW_KEEP:]:
        try:
            os.remove(os.path.join(EDITOR_WORKFLOWS_DIR, stale))
        except OSError:
            pass
    return {"source": source, "template": template}


def info_payload():
    return {
        "name": "castcut-nodes",
        "version": CASTCUT_VERSION,
        "routes": list(ROUTES),
        "analyze": {
            "faceAnalysis": FaceAnalyzer.available(),
            "dwpose": PoseAnalyzer().available(),
            "personRead": PersonReader.available(),
            "duoCounts": PersonReader.available() and PersonReader.counts_available(),
            "ops": list(ANALYZE_OPS),
        },
    }


def register_routes():
    """Add the routes to ComfyUI's server; False outside ComfyUI (tests, a plain import)."""
    try:
        from aiohttp import web  # noqa: PLC0415
        from server import PromptServer  # noqa: PLC0415 - ComfyUI only

        routes = PromptServer.instance.routes
    except Exception:  # noqa: BLE001 - not running inside ComfyUI
        return False

    async def run(work, *args, usage_key=None):
        import asyncio  # noqa: PLC0415
        import time  # noqa: PLC0415

        loop = asyncio.get_running_loop()
        started = time.perf_counter()
        ok = False
        stats = {}
        try:
            result = await loop.run_in_executor(None, timed_call, stats, started, work, *args)
            ok = not (isinstance(result, dict) and result.get("error"))
            return web.json_response(result)
        except (ValueError, FileNotFoundError) as error:
            return web.json_response({"error": str(error)}, status=400)
        except Exception as error:  # noqa: BLE001 - report, don't crash the server
            return web.json_response({"error": f"{type(error).__name__}: {error}"}, status=500)
        finally:
            if usage_key:
                record_usage(
                    usage_key,
                    ok,
                    (time.perf_counter() - started) * 1000,
                    wait_ms=stats.get("waitMs"),
                    built=stats.get("built", False),
                )

    async def read_json(request):
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return None
        return body if isinstance(body, dict) else None

    @routes.get(f"{ROUTE_PREFIX}/info")
    async def castcut_info(_request):
        return web.json_response(info_payload())

    @routes.post(f"{ROUTE_PREFIX}/analyze")
    async def castcut_analyze(request):
        body = await read_json(request)
        if body is None:
            return web.json_response({"error": "JSON body required."}, status=400)
        op = str(body.get("op") or "")
        return await run(
            analyze_request,
            body,
            _analyzer(),
            _pose_analyzer(),
            _person_reader(),
            usage_key=f"analyze:{op}" if op in ANALYZE_OPS else "analyze:unknown",
        )

    @routes.post(f"{ROUTE_PREFIX}/stage")
    async def castcut_stage(request):
        body = await read_json(request)
        if body is None:
            return web.json_response({"error": "JSON body required."}, status=400)
        return await run(stage_request, body, usage_key="stage")

    @routes.get(f"{ROUTE_PREFIX}/object-info-fingerprint")
    async def castcut_fingerprint(_request):
        return await run(fingerprint_request)

    def queue_state():
        running, pending = PromptServer.instance.prompt_queue.get_current_queue()
        return running, pending

    @routes.post(f"{ROUTE_PREFIX}/input-delete")
    async def castcut_input_delete(request):
        body = await read_json(request)
        if body is None:
            return web.json_response({"error": "JSON body required."}, status=400)
        running, pending = queue_state()
        # Names in a running or pending job's graph are never deleted.
        queue_text = json.dumps([item[2] for item in running + pending if len(item) > 2])
        return await run(input_delete_request, body, queue_text, usage_key="input-delete")

    @routes.get(f"{ROUTE_PREFIX}/png-text")
    async def castcut_png_text(request):
        return await run(png_text_request, dict(request.query), usage_key="png-text")

    @routes.post(f"{ROUTE_PREFIX}/editor-workflow")
    async def castcut_editor_workflow(request):
        body = await read_json(request)
        if body is None:
            return web.json_response({"error": "JSON body required."}, status=400)
        return await run(editor_workflow_request, body, usage_key="editor-workflow")

    @routes.get(f"{ROUTE_PREFIX}/timings")
    async def castcut_timings(request):
        return await run(timings_request, dict(request.query), usage_key="timings")

    @routes.get(f"{ROUTE_PREFIX}/health")
    async def castcut_health(_request):
        running, pending = queue_state()
        return await run(health_payload, {"running": len(running), "pending": len(pending)})

    # Every job's node timings (ENGINE_PLAN.md phase 1), whoever queued it.
    hook_stage_timer(PromptServer.instance)

    global _STARTED  # noqa: PLW0603
    import time  # noqa: PLC0415

    _STARTED = int(time.time() * 1000)
    return True


ROUTES_REGISTERED = register_routes()
