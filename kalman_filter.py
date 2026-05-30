import os
import textwrap
import numpy as np
import matplotlib.pyplot as plt

# Kalman Filter


class KalmanFilter:
    def __init__(self, A, B, H, Q, R, x0, P0):
        self.A = np.array(A, dtype=float)
        self.B = np.array(B, dtype=float)
        self.H = np.array(H, dtype=float)
        self.Q = np.array(Q, dtype=float)
        self.R = np.array(R, dtype=float)
        self.x = np.array(x0, dtype=float).reshape(-1, 1)
        self.P = np.array(P0, dtype=float)
        self.I = np.eye(self.A.shape[0])

    def step(self, z, u=0.0):
        #  Prediction
        self.x = self.A @ self.x + self.B @ np.array([[u]])
        self.P = self.A @ self.P @ self.A.T + self.Q

        #  Update
        y = np.array([[z]]) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R


        # Thêm noise floor trước khi nghịch đảo để tránh singular matrix.
        S_safe = S + np.eye(S.shape[0]) * 1e-9


        # K = P H^T S^{-1}  ↔  K S = P H^T  ↔  S^T K^T = (P H^T)^T
        K = np.linalg.solve(S_safe.T, (self.P @ self.H.T).T).T

        self.x = self.x + K @ y

        self.P = (self.I - K @ self.H) @ self.P

        return self.x.copy()



# Simulation


def run(cfg):
    dt    = cfg["dt"]
    N     = cfg["n_steps"]
    accel = cfg["accel"]

    _EPS = 1e-9
    s_wp  = max(cfg["sigma_wp"],  0.0)          # Q vẫn cho phép = 0 (không noise process)
    s_wv  = max(cfg["sigma_wv"],  0.0)
    s_cp  = max(cfg["sigma_cp"],  _EPS)          # R phải > 0 (không đo "hoàn hảo tuyệt đối")
    p0a   = max(cfg["P0_alpha"],  _EPS)          # P0 phải > 0

    A  = [[1, dt], [0, 1]]
    B  = [[0.5 * dt**2], [dt]]
    H  = [[1, 0]]
    Q  = [[s_wp**2, 0], [0, s_wv**2]]
    R  = [[s_cp**2]]
    P0 = p0a * np.eye(2)
    x0 = np.array(cfg["x0_hat"]).reshape(2, 1)

    rng   = np.random.default_rng(cfg["seed"])
    Q_arr = np.array(Q)


    # Khi Q_arr = 0 (sigma_wp = sigma_wv = 0), thêm jitter nhỏ để tránh crash khi sample.
    Q_sample = Q_arr + np.eye(2) * 1e-30

    true_pos     = np.zeros(N + 1)
    true_vel     = np.zeros(N + 1)
    measurements = np.zeros(N + 1)
    est_pos      = np.zeros(N + 1)
    est_vel      = np.zeros(N + 1)

    true_pos[0]     = cfg["p0_true"]
    true_vel[0]     = cfg["v0_true"]
    measurements[0] = true_pos[0] + rng.normal(0, s_cp)
    est_pos[0]      = x0[0, 0]
    est_vel[0]      = x0[1, 0]

    kf = KalmanFilter(A, B, H, Q, R, x0, P0)

    for k in range(1, N + 1):
        w               = rng.multivariate_normal([0, 0], Q_sample)
        true_pos[k]     = true_pos[k-1] + true_vel[k-1]*dt + 0.5*accel*dt**2 + w[0]
        true_vel[k]     = true_vel[k-1] + accel*dt + w[1]
        measurements[k] = true_pos[k] + rng.normal(0, s_cp)
        x_upd           = kf.step(measurements[k], accel)
        est_pos[k]      = x_upd[0, 0]
        est_vel[k]      = x_upd[1, 0]

    final_P = kf.P.copy()

    return np.arange(N + 1) * dt, true_pos, true_vel, measurements, est_pos, est_vel, final_P



# Plot


def plot(time, true_pos, true_vel, measurements, est_pos, est_vel, cfg):
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(20, 16))
    fig.patch.set_facecolor("#F0F4F8")
    ax.set_facecolor("#FFFFFF")
    ax2.set_facecolor("#FFFFFF")

    # Position plot (top)
    ax.scatter(time, measurements, color="#EF4444", s=18, alpha=0.4,
               label="Noisy Measurement (GPS)", zorder=2)
    ax.plot(time, true_pos, color="#2563EB", lw=2.5,
            label="True State", zorder=3)
    ax.plot(time, est_pos,  color="#16A34A", lw=2.5,
            label="Kalman Filter Estimate", zorder=4)

    ax.set_title(
        "Kalman Filter — True State vs Measurement vs Filtered Estimate",
        fontsize=16, fontweight="bold", pad=16
    )
    ax.set_xlabel("Time (s)", fontsize=13)
    ax.set_ylabel("Position (m)", fontsize=13)
    ax.legend(fontsize=12, loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.4)
    for sp in ax.spines.values():
        sp.set_color("#CBD5E1")

    pos_rmse  = np.sqrt(np.mean((true_pos[1:] - est_pos[1:])**2))
    meas_rmse = np.sqrt(np.mean((true_pos[1:] - measurements[1:])**2))
    stats = (
        f"Measurement RMSE : {meas_rmse:.3f} m\n"
        f"Kalman RMSE      : {pos_rmse:.3f} m\n"
        f"Improvement      : {meas_rmse/max(pos_rmse, 1e-9):.2f}x"
    )
    ax.text(0.99, 0.04, stats, transform=ax.transAxes,
            fontsize=11, va="bottom", ha="right",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8FAFC",
                      edgecolor="#CBD5E1", alpha=0.9),
            fontfamily="monospace")

    #Velocity plot (bottom)
    ax2.plot(time, true_vel, color="#2563EB", lw=2.5,
             label="True Velocity", zorder=3)
    ax2.plot(time, est_vel,  color="#16A34A", lw=2.5,
             label="Kalman Filter Estimate (Velocity)", zorder=4)

    ax2.set_title(
        "Kalman Filter — Velocity Estimation (Unobserved State)",
        fontsize=16, fontweight="bold", pad=16
    )
    ax2.set_xlabel("Time (s)", fontsize=13)
    ax2.set_ylabel("Velocity (m/s)", fontsize=13)
    ax2.legend(fontsize=12, loc="upper left")
    ax2.grid(True, linestyle="--", alpha=0.4)
    for sp in ax2.spines.values():
        sp.set_color("#CBD5E1")

    vel_rmse = np.sqrt(np.mean((true_vel[1:] - est_vel[1:])**2))
    ax2.text(0.99, 0.04,
             f"Velocity RMSE : {vel_rmse:.3f} m/s\n(velocity never directly measured)",
             transform=ax2.transAxes,
             fontsize=11, va="bottom", ha="right",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8FAFC",
                       edgecolor="#CBD5E1", alpha=0.9),
             fontfamily="monospace")

    plt.tight_layout()

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kalman_results.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\n  ✓  Plot saved → {out}")
    plt.show()



# Print algorithm outputs


def print_outputs(true_pos, measurements, est_pos, est_vel, final_P):
    print("\n" + "═"*60)
    print("  ALGORITHM OUTPUTS")
    print("═"*60)

    print("\n  ── Estimated State x̂_k (final step) ────────────────────")
    print(f"     Position  p̂  =  {est_pos[-1]:>10.4f}  m")
    print(f"     Velocity  v̂  =  {est_vel[-1]:>10.4f}  m/s")
    print(f"\n  (True position at final step : {true_pos[-1]:.4f} m)")
    print(f"  (Position error              : {abs(true_pos[-1] - est_pos[-1]):.4f} m)")

    print("\n  ── Error Covariance Matrix P_k (final step) ─────────────")
    print(f"     P = [ {final_P[0,0]:>10.6f}   {final_P[0,1]:>10.6f} ]")
    print(f"         [ {final_P[1,0]:>10.6f}   {final_P[1,1]:>10.6f} ]")
    print(f"\n     P[0,0] = {final_P[0,0]:.6f}  → position variance  (σ²_p)")
    print(f"     P[1,1] = {final_P[1,1]:.6f}  → velocity variance  (σ²_v)")
    print(f"     P[0,1] = {final_P[0,1]:.6f}  → position-velocity covariance")
    print(f"\n     σ_position = √P[0,0] = {final_P[0,0]**0.5:.4f} m   (±1σ uncertainty)")
    print(f"     σ_velocity = √P[1,1] = {final_P[1,1]**0.5:.4f} m/s (±1σ uncertainty)")

    pos_rmse  = (((true_pos[1:] - est_pos[1:])**2).mean())**0.5
    meas_rmse = (((true_pos[1:] - measurements[1:])**2).mean())**0.5
    print("\n  ── Performance ──────────────────────────────────────────")
    print(f"     Measurement RMSE : {meas_rmse:.4f} m")
    print(f"     Kalman RMSE      : {pos_rmse:.4f} m")
    print(f"     Improvement      : {meas_rmse/max(pos_rmse,1e-9):.2f}×")
    # cảnh báo diverge khi filter tệ hơn đo thô
    if pos_rmse > meas_rmse:
        print("\n   WARNING: Kalman RMSE > Measurement RMSE — filter might diverge!")
        print("     Suggestion: increase σ_cp or P0_alpha so the filter put more trust on measurement.")
    print("═"*60)



# Interactive menu helpers


DEFAULT_CFG = {
    "dt"      : 0.1,
    "n_steps" : 200,
    "p0_true" : 0.0,
    "v0_true" : 1.0,
    "accel"   : 0.5,
    "sigma_wp": 0.1,
    "sigma_wv": 0.05,
    "sigma_cp": 2.0,
    "P0_alpha": 1000.0,
    "x0_hat"  : [0.0, 0.0],
    "seed"    : 42,
}


def get_float(prompt, default):
    while True:
        raw = input(f"  {prompt} [{default}]: ").strip()
        if raw == "":
            return default
        try:
            return float(raw)
        except ValueError:
            print("  ✗  Please enter a valid number.")


def get_int(prompt, default):
    while True:
        raw = input(f"  {prompt} [{default}]: ").strip()
        if raw == "":
            return default
        try:
            return int(raw)
        except ValueError:
            print("  ✗  Please enter a valid integer.")


from wcwidth import wcswidth


def display_params(cfg):
    print("\n  Current Parameters:")

    items = [
        ("dt",        "Time step Δt (s)"),
        ("n_steps",   "Number of steps N"),
        ("p0_true",   "True initial position (m)"),
        ("v0_true",   "True initial velocity (m/s)"),
        ("accel",     "Acceleration u (m/s²)"),
        ("sigma_wp",  "Process noise σ_wp (position)"),
        ("sigma_wv",  "Process noise σ_wv (velocity)"),
        ("sigma_cp",  "Measurement noise σ_cp (GPS)"),
        ("P0_alpha",  "Initial covariance α (P₀ = α·I)"),
        ("x0_hat",    "Initial estimate [p̂₀, v̂₀]"),
        ("seed",      "Random seed"),
    ]

    def pad(text, width):
        real = wcswidth(text)
        return text + " " * (width - real)

    values = []
    for k, _ in items:
        val = cfg[k]
        if k == "x0_hat":
            values.append(f"[{val[0]}, {val[1]}]")
        else:
            values.append(str(val))

    label_width = max(wcswidth(label) for _, label in items)
    value_width = max(wcswidth(v) for v in values)

    print(f"  ┌─────┬─{'─'*label_width}─┬─{'─'*value_width}─┐")

    for i, ((k, label), valstr) in enumerate(zip(items, values), 1):
        print(
            f"  │ {i:3d} │ "
            f"{pad(label, label_width)} │ "
            f"{pad(valstr.rjust(value_width), value_width)} │"
        )

    print(f"  └─────┴─{'─'*label_width}─┴─{'─'*value_width}─┘")


def edit_params(cfg):
    display_params(cfg)
    print("\n  Enter the number of the parameter to change, or press Enter to go back.")
    keys = ["dt", "n_steps", "p0_true", "v0_true", "accel",
            "sigma_wp", "sigma_wv", "sigma_cp", "P0_alpha", "x0_hat", "seed"]
    while True:
        choice = input("\n  Parameter # (or Enter to finish): ").strip()
        if choice == "":
            break
        try:
            idx = int(choice) - 1
            if not (0 <= idx < len(keys)):
                print("  ✗  Invalid number.")
                continue
            key = keys[idx]
            if key == "x0_hat":
                p = get_float("New p̂₀ (m)", cfg["x0_hat"][0])
                v = get_float("New v̂₀ (m/s)", cfg["x0_hat"][1])
                cfg["x0_hat"] = [p, v]
            elif key in ("n_steps", "seed"):
                cfg[key] = get_int(f"New value for '{key}'", cfg[key])
            else:
                cfg[key] = get_float(f"New value for '{key}'", cfg[key])
            print(f"  ✓  {key} updated.")
        except ValueError:
            print("  ✗  Invalid input.")



# Main


def main():
    cfg = dict(DEFAULT_CFG)
    cfg["x0_hat"] = [0.0, 0.0]

    print(textwrap.dedent("""
    ╔══════════════════════════════════════════════════════════╗
    ║   Kalman Filter – Position-Velocity Model                ║
    ║   Linear Algebra MT1007  ·  Group 10  ·  Class CC05      ║
    ╚══════════════════════════════════════════════════════════╝
    """))

    while True:
        print("\n  ── Main Menu ─────────────────────────────────────────")
        print("   [1]  Run simulation with current parameters")
        print("   [2]  Edit parameters")
        print("   [3]  Show current parameters")
        print("   [4]  Reset to defaults")
        print("   [0]  Exit")
        print("  ─────────────────────────────────────────────────────")

        choice = input("  Choice: ").strip()

        if choice == "1":
            print("\n  Running simulation ...", end=" ", flush=True)
            try:
                time, true_pos, true_vel, measurements, est_pos, est_vel, final_P = run(cfg)
                print("done.")
                print_outputs(true_pos, measurements, est_pos, est_vel, final_P)
                plot(time, true_pos, true_vel, measurements, est_pos, est_vel, cfg)
            except Exception as e:
                print(f"\n  ✗  Error: {e}")

        elif choice == "2":
            edit_params(cfg)

        elif choice == "3":
            display_params(cfg)

        elif choice == "4":
            cfg = dict(DEFAULT_CFG)
            cfg["x0_hat"] = [0.0, 0.0]
            print("  ✓  Parameters reset to defaults.")

        elif choice == "0":
            print("\n  Goodbye!\n")
            break

        else:
            print("  ✗  Unknown option.")


if __name__ == "__main__":
    main()