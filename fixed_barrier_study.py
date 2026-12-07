"""Fixed-graph nominal test of both range barriers with two step refinements.

From the simulation project root run python fixed_barrier_study.py.
The plant supplies only ranges, own velocities and source target-relative position.
All graph edges stay active. The full localization and node observers start cold.
"""
from pathlib import Path
import json
import csv

import numpy as np

PROJECT = Path(__file__).resolve().parent
from fencing.core import Config, DomainError, SensorFrame, controller_rhs, incidence, initial_edges, split_edges
from fencing.target_motion import implicit_joint_step


def run(spec, step, matched=True):
    cfg = Config(**spec["settings"], matched_update=matched)
    p = np.array(spec["positions_m"], dtype=float)
    v = np.array(spec["velocities_m_s"], dtype=float)
    edges = np.asarray(spec["edges"], dtype=int) - 1
    n, m = len(p), len(edges)
    D = incidence(n, edges)
    L = cfg.communication_weight * D @ D.T
    H = L.copy()
    H[0, 0] += cfg.pinning
    lam = float(np.linalg.eigvalsh(H)[0])
    origin = np.asarray(spec["target_origin_m"])
    f, amp, freq = (spec[k] for k in ("target_forward_speed", "target_amplitude", "target_angular_rate"))
    if lam <= 0 or amp * freq**3 > cfg.Lj or spec["acceleration_consensus_gain"] <= cfg.Lj:
        raise ValueError("Invalid fixed-graph or target observer assumptions")
    def target(t):
        return origin + [f*t, amp*(1 - np.cos(freq*t))]

    s = np.zeros_like(p)
    s[0] = target(0)-p[0]
    ranges0 = np.linalg.norm(D.T @ p, axis=1)
    state = np.r_[p.ravel(), v.ravel(), s.ravel(), initial_edges(m).ravel(), np.zeros(2)]
    def unpack(x):
        return (x[:2*n].reshape(n, 2), x[2*n:4*n].reshape(n, 2),
                x[4*n:6*n].reshape(n, 2), x[6*n:-2].reshape(m, -1))

    vhat, ahat = np.zeros_like(p), np.zeros_like(p)
    z0, z1, z2 = s[0].copy(), np.zeros(2), np.zeros(2)
    rk_min, rk_max = np.inf, -np.inf
    def check_ranges(t, p):
        nonlocal rk_min, rk_max
        ranges = np.linalg.norm(D.T @ p, axis=1)
        rk_min = min(rk_min, ranges.min())
        rk_max = max(rk_max, ranges.max())
        invalid = np.flatnonzero((ranges <= cfg.safe_distance) | (ranges >= cfg.outer_radius))
        if invalid.size:
            index = invalid[0]
            stop.update(stage_time_s=float(t), edge=spec["edges"][index],
                        stage_distance_m=float(ranges[index]))
            raise DomainError("RK evaluation outside the open barrier domain")
        return ranges

    def rhs(t, x):
        p, v, s, edge_state = unpack(x)
        ranges = check_ranges(t, p)
        measured = SensorFrame(v, ranges, target(t)-p[0])
        u, sdot, edot, _, _ = controller_rhs(t, cfg, measured, s, edge_state, ranges0,
                                              edges, 0, vhat, ahat)
        return np.r_[v.ravel(), u.ravel(), sdot.ravel(), edot.ravel(), v[0]]

    rho = cfg.beta * cfg.ks
    gram_required = rho*cfg.communication_weight / (2*(cfg.history_gain + rho*cfg.communication_weight*cfg.observer_gamma))
    data = []
    stop = {}
    steps = round(cfg.duration/step)
    for k in range(steps + 1):
        t = k*step
        p, v, _, edge_state = unpack(state)
        q = D.T @ p
        d = np.linalg.norm(q, axis=1)
        direction = q / d[:, None]
        speed = np.sum(direction*(D.T @ v), axis=1)
        _, _, _, xi, phi, gram, _, theta = split_edges(edge_state)
        qhat = xi + np.einsum("mij,mj->mi", phi, theta)
        # Signed radial accelerations on the first endpoint from this edge alone.
        projection = np.sum(qhat*direction, axis=1)
        repulsion = 2*cfg.barrier_A * projection / (d**2 - cfg.safe_distance**2)**2
        attraction = -2*cfg.barrier_B * projection / (cfg.outer_radius**2 - d**2)**2
        eig = np.linalg.eigvalsh(gram)[:, 0]
        data.append(np.r_[t, d, speed, repulsion, attraction, eig])
        if k == steps:
            break
        # Eq. (16), simultaneous one-hop node updates. Source measurements only enter its pin.
        rv, ra = L @ vhat, L @ ahat
        rv[0] += cfg.pinning*(vhat[0]-z1)
        ra[0] += cfg.pinning*(ahat[0]-z2)
        next_v = vhat + step*(ahat - spec["velocity_consensus_gain"]*np.sign(rv))
        next_a = ahat - step*spec["acceleration_consensus_gain"]*np.sign(ra)
        try:
            r1 = rhs(t, state)
            r2 = rhs(t + step/2, state + step*r1/2)
            r3 = rhs(t + step/2, state + step*r2/2)
            r4 = rhs(t + step, state + step*r3)
            candidate = state + step*(r1 + 2*r2 + 2*r3 + r4)/6
            check_ranges(t + step, unpack(candidate)[0])
        except DomainError:
            if not stop:
                raise
            break
        state = candidate
        if not np.all(np.isfinite(state)):
            raise FloatingPointError(f"Nonfinite state at t={(k+1)*step}")
        vhat, ahat = next_v, next_a
        p_next = unpack(state)[0]
        source_signal = target((k+1)*step) - p_next[0] + state[-2:]
        z0, z1, z2 = implicit_joint_step(z0, z1, z2, source_signal, step,
                                          cfg.Lj, cfg.mu0, cfg.mu1, cfg.mu2)
    data = np.asarray(data)
    times = data[:, 0]
    dist, rate, lower, upper, info = np.hsplit(data[:, 1:], 5)
    first = np.flatnonzero(np.all(info > gram_required, axis=1))
    report = dict(step_s=step, duration_s=cfg.duration, grounded_lambda_min=lam,
                  matched_update=matched, last_accepted_s=float(times[-1]),
                  status="domain_stop" if stop else "completed", stop=stop or None,
                  first_gain_margin=rho*lam - cfg.kp**2/cfg.kv, gram_required=gram_required,
                  first_all_edges_pass_s=float(times[first[0]]) if len(first) else None,
                  min_final_gram_eigenvalue=float(info[-1].min()),
                  rk_stage_min_m=float(rk_min), rk_stage_max_m=float(rk_max))
    for name, pick in (("lower", np.argmin), ("upper", np.argmax)):
        row, col = np.unravel_index(pick(dist), dist.shape)
        offset = int(round(.010/step))
        report[name] = dict(edge=spec["edges"][col], time_s=float(times[row]),
                            distance_m=float(dist[row, col]), initial_distance_m=float(dist[0,col]),
                            initial_radial_speed_m_s=float(rate[0,col]),
                            radial_speed_10ms_before_m_s=float(rate[row-offset,col]) if row>=offset else None,
                            radial_speed_10ms_after_m_s=float(rate[row+offset,col]) if row+offset<len(rate) else None,
                            lower_radial_m_s2=float(lower[row,col]), upper_radial_m_s2=float(upper[row,col]))
    return report, data


def main():
    spec = json.loads((PROJECT/"fixed_barrier_v11.json").read_text(encoding="utf-8"))
    output = PROJECT/"results"/"fixed_barrier_v11"
    output.mkdir(parents=True,exist_ok=True)
    step = spec["settings"]["dt"]
    coarse, _ = run(spec,step)
    medium, _ = run(spec,step/2)
    fine, data = run(spec,step/4)
    summary = {"nominal":coarse, "half_step":medium, "quarter_step":fine}
    # Use the same steps as the full method, then resolve the approach to the
    # singularity with two further refinements. Only accepted samples are saved.
    summary["unmatched"] = []
    for divisor in (1, 2, 4, 64, 128):
        unmatched_report, unmatched = run(spec, step/divisor, matched=False)
        k = np.argmin(abs(unmatched[:,0] - .020))
        unmatched_report["at_20_ms"] = dict(
            time_s=float(unmatched[k,0]), distance_12_m=float(unmatched[k,1]),
            rate_12_m_s=float(unmatched[k,3]), lower_radial_12_m_s2=float(unmatched[k,5]))
        summary["unmatched"].append(unmatched_report)
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    headers = [f"{kind}_{i}{j}" for kind in ("d_m","d_dot_m_s","lower_radial_m_s2","upper_radial_m_s2","gram_min")
               for i,j in spec["edges"]]
    # Keep all matched samples in the transient and every 5 ms thereafter.
    keep = (data[:,0] <= 1.) | (np.arange(len(data)) % round(.005/(step/4)) == 0)
    for name, rows in (("trace.csv", data[keep]), ("no_match_trace.csv", unmatched)):
        with (output/name).open("w",newline="",encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["time_s",*headers])
            writer.writerows(rows)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()

