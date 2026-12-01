import re
from collections import Counter
from itertools import groupby

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay

try:
    from scipy.spatial import QhullError
except ImportError:  # older SciPy
    from scipy.spatial.qhull import QhullError

# ---------------------------------------------------------------- config
PITCH_L, PITCH_W = 105.0, 68.0   # metres. Delaunay is NOT invariant to anisotropic scaling,
                                 # so [0,1] coordinates are rescaled to metres first.
FPS = 25
MIN_DWELL = 5        # frames (0.2 s). Shorter stays are treated as edge jitter and removed.
POSS_DIST = 3.0      # m. Proxy possession: nearest player to ball is on the team and within this distance.
OUT_TOL = 3.0        # m. Ball just outside the hull (carrier is often a hull vertex) is snapped to the
                     # nearest boundary triangle if within this distance. Set 0 to disable.
N_SHUFFLES = 0       # shuffle null off by default: ball motion is continuous (neighbouring triangles),
                     # so real data always looks 'more ordered than shuffled'. Not a meaningful test here.
LN3 = np.log(3)      # ceiling of exit entropy when the ball can only cross one of a triangle's 3 edges
RNG = np.random.default_rng(0)


# ---------------------------------------------------------------- data access
def team_ids(df, team):
    """Player ids of a team, e.g. ['home_1', 'home_2', ...], from columns '<id>_x'."""
    pat = re.compile(rf"^({team}_\d+)_x$")
    ids = [m.group(1) for c in df.columns if (m := pat.match(c))]
    if not ids:
        raise ValueError(f"No '{team}_<n>_x' columns found. Check df.columns.")
    return ids


def to_metres(df):
    """Scale factors and pitch midline, depending on whether coordinates are in [0,1] or metres."""
    normalised = np.nanmax(df["ball_x"].to_numpy(float)) <= 1.5
    return (PITCH_L, PITCH_W, 0.5) if normalised else (1.0, 1.0, PITCH_L / 2)


def xy_matrix(df, ids, sx, sy):
    X = df[[f"{i}_x" for i in ids]].to_numpy(float) * sx
    Y = df[[f"{i}_y" for i in ids]].to_numpy(float) * sy
    return X, Y


def find_gk(df, ids, period, mid_raw):
    """Goalkeeper = player whose mean x in that period is farthest from the pitch midline."""
    sub = df[df["period_id"] == period]
    mx = np.array([np.nanmean(sub[f"{i}_x"].to_numpy(float)) for i in ids])
    return ids[int(np.nanargmax(np.abs(mx - mid_raw)))]


def possession_mask(df, team, X_team, Y_team, X_opp, Y_opp, bx, by):
    """Use official possession if present, else the nearest-player proxy."""
    if "ball_owning_team_id" in df and df["ball_owning_team_id"].notna().any():
        return df["ball_owning_team_id"].astype(str).str.lower().str.contains(team).to_numpy()
    d_team = np.sqrt((X_team - bx[:, None]) ** 2 + (Y_team - by[:, None]) ** 2)
    d_opp = np.sqrt((X_opp - bx[:, None]) ** 2 + (Y_opp - by[:, None]) ** 2)
    d_team = np.where(np.isnan(d_team), np.inf, d_team).min(axis=1)
    d_opp = np.where(np.isnan(d_opp), np.inf, d_opp).min(axis=1)
    return (d_team < d_opp) & (d_team < POSS_DIST)


# ---------------------------------------------------------------- frame -> state
def snap_to_hull_triangle(tri, pts, ball, tol):
    """Triangle on the hull edge nearest to a ball outside the hull, or -1 if farther than tol."""
    a, b = pts[tri.convex_hull[:, 0]], pts[tri.convex_hull[:, 1]]
    ab = b - a
    u = np.clip(((ball - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
    d = np.linalg.norm(a + u[:, None] * ab - ball, axis=1)
    e = int(d.argmin())
    if d[e] > tol:
        return -1
    on_edge = np.isin(tri.simplices, tri.convex_hull[e]).sum(1) == 2
    return int(np.flatnonzero(on_edge)[0])


def state_series(df, team, min_players=10):
    """
    For each frame, the active triangle = Delaunay triangle (of the team's outfield players)
    that contains the ball, stored as a sorted tuple of 3 player ids. None where undefined:
    not in possession, ball missing, fewer than `min_players` outfielders, or ball outside the hull.
    """
    opp = "away" if team == "home" else "home"
    ids, ids_opp = team_ids(df, team), team_ids(df, opp)
    sx, sy, mid_raw = to_metres(df)
    X, Y = xy_matrix(df, ids, sx, sy)
    Xo, Yo = xy_matrix(df, ids_opp, sx, sy)
    bx = df["ball_x"].to_numpy(float) * sx
    by = df["ball_y"].to_numpy(float) * sy
    period = df["period_id"].to_numpy()

    poss = possession_mask(df, team, X, Y, Xo, Yo, bx, by)
    T = len(df)
    state = np.empty(T, dtype=object)
    state[:] = None
    n_ball_nan = n_poss = n_few = n_outside = n_snapped = 0

    for p in np.unique(period):
        gk = find_gk(df, ids, p, mid_raw)
        keep = np.array([k for k, i in enumerate(ids) if i != gk])
        ids_keep = np.array(ids)[keep]
        for t in np.where(period == p)[0]:
            if np.isnan(bx[t]) or np.isnan(by[t]):
                n_ball_nan += 1
                continue
            if not poss[t]:
                continue
            n_poss += 1
            px, py = X[t, keep], Y[t, keep]
            ok = ~(np.isnan(px) | np.isnan(py))
            if ok.sum() < min_players:
                n_few += 1
                continue
            pts = np.c_[px[ok], py[ok]]
            try:
                tri = Delaunay(pts)
            except QhullError:
                n_few += 1
                continue
            ball = np.array([bx[t], by[t]])
            s = int(tri.find_simplex(ball))
            if s < 0:
                s = snap_to_hull_triangle(tri, pts, ball, OUT_TOL) if OUT_TOL > 0 else -1
                if s < 0:
                    n_outside += 1
                    continue
                n_snapped += 1
            state[t] = tuple(sorted(ids_keep[ok][tri.simplices[s]]))

    info = dict(frames=T, ball_missing=n_ball_nan, in_possession=n_poss,
                too_few_players=n_few, ball_snapped_to_hull=n_snapped,
                ball_outside_hull_dropped=n_outside,
                valid=int(sum(s is not None for s in state)))
    return state, period, info


# ---------------------------------------------------------------- measure 1: H_tri
def tri_entropy(state):
    c = Counter(s for s in state if s is not None)
    n = np.array(list(c.values()), float)
    p = n / n.sum()
    H = float(-(p * np.log(p)).sum())
    K = len(p)
    return dict(K=K, H_tri=H,
                H_tri_norm=H / np.log(120),   # headline normalised value; effective triangles = 120 ** H_tri_norm
                H_tri_evenness=H / np.log(K) if K > 1 else np.nan,
                eff_states=float(np.exp(H)))


# ---------------------------------------------------------------- jump chain
def rle(seq):
    return [(k, sum(1 for _ in g)) for k, g in groupby(seq)]


def jump_chains(state, period, min_dwell=MIN_DWELL):
    """
    Split the valid frames into uninterrupted segments (same period, no gap). In each, run-length
    encode the states, drop stays shorter than `min_dwell` frames, merge repeats, and keep the
    jump chain Y_0, Y_1, ... with Y_{m+1} != Y_m. Transitions never cross a gap.
    """
    chains, dwell = [], []
    t, T = 0, len(state)
    while t < T:
        if state[t] is None:
            t += 1
            continue
        u = t
        while u + 1 < T and state[u + 1] is not None and period[u + 1] == period[t]:
            u += 1
        merged = []
        for s, n in rle(state[t:u + 1]):
            if n < min_dwell:
                continue
            if merged and merged[-1][0] == s:
                merged[-1][1] += n
            else:
                merged.append([s, n])
        if len(merged) >= 2:
            chains.append([s for s, _ in merged])
        dwell += [n for _, n in merged]
        t = u + 1
    return chains, dwell


# ---------------------------------------------------------------- measure 2: H_trans
def transition_counts(chains):
    N = Counter()
    for y in chains:
        N.update(zip(y[:-1], y[1:]))
    return N


def cond_entropy(N, miller_madow=False):
    """H(Y_{m+1} | Y_m) = -sum_ij (N_ij / N) ln(N_ij / N_i.)  == -sum_i mu_i sum_j P_ij ln P_ij."""
    tot = sum(N.values())
    rows = Counter()
    for (i, _), n in N.items():
        rows[i] += n
    H = -sum(n / tot * np.log(n / rows[i]) for (i, _), n in N.items())
    if miller_madow:
        H += (len(N) - len(rows)) / (2 * tot)
    return float(H)


def shuffled_null(chains, n_shuffles=N_SHUFFLES):
    """Shuffle states inside each chain (keeps occupancy and chain lengths), drop self-pairs."""
    code = {s: k for k, s in enumerate({s for y in chains for s in y})}
    coded = [np.array([code[s] for s in y]) for y in chains]
    out = []
    for _ in range(n_shuffles):
        N = Counter()
        for y in coded:
            z = RNG.permutation(y)
            N.update((a, b) for a, b in zip(z[:-1], z[1:]) if a != b)
        if N:
            out.append(cond_entropy(N))
    return np.array(out)


def trans_entropy(chains, dwell, n_shuffles=N_SHUFFLES):
    N = transition_counts(chains)
    if not N:
        return dict(jumps=0)
    obs = cond_entropy(N)
    mm = cond_entropy(N, miller_madow=True)
    out = dict(jumps=sum(N.values()),
               mean_dwell_s=float(np.mean(dwell)) / FPS,
               H_trans=obs, H_trans_MM=mm,
               H_trans_norm=mm / LN3,                 # headline normalised value, see notes
               eff_exits=float(np.exp(mm)))
    if n_shuffles > 0:
        null = shuffled_null(chains, n_shuffles)
        out.update(null_mean=float(null.mean()), z_vs_shuffle=float((obs - null.mean()) / null.std(ddof=1)))
    return out


# ---------------------------------------------------------------- run
def analyse(df, teams=("home", "away"), n_shuffles=N_SHUFFLES):
    rows, infos = [], {}
    for team in teams:
        state, period, info = state_series(df, team)
        infos[team] = info
        scopes = [("match", np.ones(len(period), bool))]
        scopes += [(f"period {p}", period == p) for p in np.unique(period)]
        for label, m in scopes:
            st, pe = state[m], period[m]
            if not any(s is not None for s in st):
                continue
            chains, dwell = jump_chains(st, pe)
            rows.append({"team": team, "scope": label,
                         "valid_frames": int(sum(s is not None for s in st)),
                         **tri_entropy(st), **trans_entropy(chains, dwell, n_shuffles)})
    return pd.DataFrame(rows), infos