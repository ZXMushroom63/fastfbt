import numpy as np
import jax
import jax.numpy as jnp
import optimistix as optx
import cv2
import lineax as lx
from one_euro import OneEuroFilter
import math

def get_dfov_intrinsics(width: float, height: float, dfov_deg: float):
    diag = math.hypot(width, height)
    f = diag / (2.0 * math.tan(math.radians(dfov_deg) / 2.0))
    return f, f, width / 2.0, height / 2.0

def build_bone_arrays(bone_dicts, num_keypoints=133, hand_indices=None):
    hand_set = set(hand_indices or range(91, 133))
    start_idx = []
    end_idx = []
    lengths = []
    weights = []

    for b in bone_dicts:
        s = int(b["start_idx"])
        e = int(b["end_idx"])
        length = float(b["L3norm"])
        if s >= num_keypoints or e >= num_keypoints or length <= 1e-6:
            continue
        start_idx.append(s)
        end_idx.append(e)
        lengths.append(length)
        w = 0.25 if (s in hand_set or e in hand_set) else 1.0
        weights.append(w)

    return (
        jnp.asarray(start_idx, dtype=jnp.int32),
        jnp.asarray(end_idx, dtype=jnp.int32),
        jnp.asarray(lengths, dtype=jnp.float32),
        jnp.asarray(weights, dtype=jnp.float32),
    )


def _pose_residuals(p_flat, args):

    (
        kpts_3d_raw,
        kpts_2d_filtered,
        scores,
        p_prev1,
        p_prev2,
        start_idx,
        end_idx,
        bone_lengths,
        bone_weights,
        unit,
        fx,
        fy,
        cx,
        cy,
        z_offset,
        w_data,
        w_bone,
        w_2d,
        w_vel,
        gamma,
    ) = args

    p = p_flat.reshape(-1, 3)
    num_kpts = p.shape[0]

    # bone length error
    #z_scale = jnp.array([1.0, 1.0, 1.3], dtype=p[start_idx].dtype)
    vecs = (p[end_idx] - p[start_idx])
    dists = jnp.sqrt(jnp.sum(vecs * vecs, axis=-1) + 1e-6)
    target_lengths = bone_lengths * unit
    r_bone = w_bone * bone_weights * (dists - target_lengths)

    
    
    # 2d relative direction vector error
    eps = 1e-6
    v_2d = kpts_2d_filtered[end_idx] - kpts_2d_filtered[start_idx]
    len_2d = jnp.sqrt(jnp.sum(v_2d * v_2d, axis=-1) + eps)
    dir_2d = v_2d / len_2d[:, None]
    v_3d_screen = jnp.stack(
        [
            -p[end_idx, 0] - p[start_idx, 0],
            -(p[end_idx, 2] - p[start_idx, 2]),
        ],
        axis=-1,
    )
    len_3d_screen = jnp.sqrt(jnp.sum(v_3d_screen * v_3d_screen, axis=-1) + eps)
    dir_3d_screen = v_3d_screen / len_3d_screen[:, None]
    s0 = jnp.clip(scores[start_idx], 0.0, 1.0)
    s1 = jnp.clip(scores[end_idx], 0.0, 1.0)
    conf_2d = jnp.where((s0 > 0.3) & (s1 > 0.3), jnp.sqrt(s0 * s1), 0.0)
    len_gate = jnp.clip(len_2d / 15.0, 0.0, 1.0)
    cos_sim = jnp.sum(dir_3d_screen * dir_2d, axis=-1)
    r_2d = (w_2d * conf_2d * len_gate * (1.0 - cos_sim)).reshape(-1)

    # simple drag to true pos, normalized by active confidence and bone degree
    conf = jnp.where(
        scores > 0.3,
        jnp.clip(scores, 0.0, 1.0) ** 2,
        0.0,
    )
    active_norm = jnp.sqrt(jnp.sum(conf) + 1e-6)

    deg = (
        jnp.bincount(start_idx, length=num_kpts)
        + jnp.bincount(end_idx, length=num_kpts)
    ).astype(jnp.float32)
    deg_scale = 1.0 / jnp.sqrt(jnp.maximum(deg, 1.0))

    core_mask = jnp.zeros((num_kpts,), dtype=p.dtype)
    core_mask = core_mask.at[jnp.array([5, 6, 11, 12])].set(1.0)
    core_boost = 1.0 + 1.5 * core_mask

    pos_diff = p - kpts_3d_raw
    pos_err = jnp.sqrt(jnp.sum(pos_diff * pos_diff, axis=-1) + 1e-6)
    data_scale = 1.0 / (1.0 + 0.25 * pos_err)

    r_data = (
        (w_data / active_norm)
        * (conf * deg_scale * core_boost)[:, None]
        * data_scale[:, None]
        * pos_diff
    ).reshape(-1)

    # penalise acceleration
    v_prev = p_prev1 - p_prev2
    p_vel_target = p_prev1 + gamma * v_prev
    vel_diff = p - p_vel_target
    vel_jump = jnp.sqrt(jnp.sum(vel_diff * vel_diff, axis=-1) + 1e-6)
    spike_scale = 1.0 / (1.0 + 0.5 * vel_jump)
    r_vel = (w_vel * spike_scale[:, None] * vel_diff).reshape(-1)

    return jnp.concatenate([r_bone, r_2d, r_data, r_vel])  # r_2d


_LM_SOLVER = optx.LevenbergMarquardt(
    rtol=1e-3, atol=1e-3, linear_solver=lx.AutoLinearSolver(well_posed=False)
)

from config import LM_MAX_STEPS
@jax.jit
def solve_3d_pose_jit(p_init, args):
    sol = optx.least_squares(
        _pose_residuals,
        _LM_SOLVER,
        p_init.reshape(-1),
        args=args,
        max_steps=LM_MAX_STEPS,
        throw=False,
    )
    return sol.value.reshape(-1, 3), sol.result, sol.stats["num_steps"]


def quat_between_vectors(u, v):
    u = u / (np.linalg.norm(u) + 1e-8)
    v = v / (np.linalg.norm(v) + 1e-8)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))

    if dot > 0.999999:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    if dot < -0.999999:
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if abs(u[0]) > 0.9:
            ortho = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        axis = np.cross(u, ortho)
        axis /= np.linalg.norm(axis) + 1e-8
        return np.array([0.0, axis[0], axis[1], axis[2]], dtype=np.float32)

    axis = np.cross(u, v)
    w = 1.0 + dot
    q = np.array([w, axis[0], axis[1], axis[2]], dtype=np.float32)
    return q / (np.linalg.norm(q) + 1e-8)


def slerp_quat(q0, q1, t):
    q0 = q0 / (np.linalg.norm(q0) + 1e-8)
    q1 = q1 / (np.linalg.norm(q1) + 1e-8)
    dot = float(np.dot(q0, q1))

    if dot < 0.0:
        q1 = -q1
        dot = -dot

    if dot > 0.9995:
        out = (1.0 - t) * q0 + t * q1
        return out / (np.linalg.norm(out) + 1e-8)

    theta_0 = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_theta_0 = np.sin(theta_0)
    theta_t = theta_0 * t
    s0 = np.sin(theta_0 - theta_t) / sin_theta_0
    s1 = np.sin(theta_t) / sin_theta_0
    out = s0 * q0 + s1 * q1
    return out / (np.linalg.norm(out) + 1e-8)


def extract_bone_quaternions(
    p_3d, start_idx, end_idx, rest_dirs, prev_quats=None, smooth_t=0.35
):
    start_np = np.asarray(start_idx)
    end_np = np.asarray(end_idx)
    rest_np = np.asarray(rest_dirs)
    vecs = p_3d[end_np] - p_3d[start_np]

    quats = np.zeros((len(start_np), 4), dtype=np.float32)
    for i in range(len(start_np)):
        q_curr = quat_between_vectors(rest_np[i], vecs[i])
        if prev_quats is not None:
            q_curr = slerp_quat(prev_quats[i], q_curr, smooth_t)
        quats[i] = q_curr
    return quats


def compute_unit(
    kpts_3d,
    scores,
    fallback_unit=1.0,
    min_score=0.5,
    min_rel_to_fallback=0.5,
):
    pairs = ((5, 11), (6, 12))  # [Lshoulder, Lhip], [Rshoulder, Rhip]
    # these are force symm'ed in pretrained skeleton files
    valid_lengths = []
    for s, e in pairs:
        if scores[s] >= min_score and scores[e] >= min_score:
            d = float(np.linalg.norm(kpts_3d[e] - kpts_3d[s]))
            if np.isfinite(d) and 1e-4 < d < 20.0:
                # Reject sudden collapse (e.g., forward lean / lying foreshortening) once we have a baseline
                if fallback_unit > 0 and d < min_rel_to_fallback * fallback_unit:
                    continue
                valid_lengths.append(d)

    if not valid_lengths:
        return float(fallback_unit)

    return max(valid_lengths)
