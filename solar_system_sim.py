"""
Solar System N-Body Simulation over 1000 years.
Uses Newtonian gravity with a symplectic (Leapfrog/Verlet) integrator
for long-term energy conservation. Initial conditions from J2000 epoch.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from collections import defaultdict

# === Constants ===
G = 6.67430e-11          # m^3 kg^-1 s^-2
AU = 1.496e11            # meters
YEAR = 365.25 * 86400    # seconds
DAY = 86400

# Simulation parameters
DT = 2.0 * DAY           # 2-day timestep (good balance of speed & accuracy)
T_TOTAL = 1000 * YEAR    # 1000 years
N_STEPS = int(T_TOTAL / DT)
SAVE_EVERY = 50          # save every 100 days

# === Planet data: mass (kg), semi-major axis (AU), eccentricity, orbital period (years) ===
# Using simplified J2000-like initial conditions (2D ecliptic plane approximation)
bodies = {
    "Sun":     {"mass": 1.989e30, "a": 0.0,    "e": 0.0,    "color": "#FDB813", "size": 12},
    "Mercury": {"mass": 3.301e23, "a": 0.3871, "e": 0.2056, "color": "#B5B5B5", "size": 3},
    "Venus":   {"mass": 4.867e24, "a": 0.7233, "e": 0.0068, "color": "#E8CDA0", "size": 5},
    "Earth":   {"mass": 5.972e24, "a": 1.0000, "e": 0.0167, "color": "#4B7BE5", "size": 5},
    "Mars":    {"mass": 6.417e23, "a": 1.5237, "e": 0.0934, "color": "#C1440E", "size": 4},
    "Jupiter": {"mass": 1.898e27, "a": 5.2026, "e": 0.0485, "color": "#C88B3A", "size": 9},
    "Saturn":  {"mass": 5.683e26, "a": 9.5549, "e": 0.0555, "color": "#E8D191", "size": 8},
    "Uranus":  {"mass": 8.681e25, "a": 19.218, "e": 0.0463, "color": "#9FC4C7", "size": 6},
    "Neptune": {"mass": 1.024e26, "a": 30.110, "e": 0.0090, "color": "#3E54E8", "size": 6},
}

names = list(bodies.keys())
N = len(names)

# === Initialize positions & velocities ===
# Place each planet at perihelion along a different angle (spread them out)
# v_perihelion = sqrt(GM_sun * (1+e) / (a*(1-e)))

pos = np.zeros((N, 2))   # x, y in meters
vel = np.zeros((N, 2))   # vx, vy in m/s
mass = np.array([bodies[n]["mass"] for n in names])

M_sun = bodies["Sun"]["mass"]

# Spread initial true anomalies to approximate a realistic spread
np.random.seed(42)
initial_angles = np.linspace(0, 2 * np.pi, N - 1, endpoint=False)
np.random.shuffle(initial_angles)

for i, name in enumerate(names):
    if name == "Sun":
        pos[i] = [0.0, 0.0]
        vel[i] = [0.0, 0.0]
        continue

    b = bodies[name]
    a = b["a"] * AU
    e = b["e"]
    r_peri = a * (1 - e)
    v_peri = np.sqrt(G * M_sun * (1 + e) / (a * (1 - e)))

    angle = initial_angles[i - 1]
    pos[i] = r_peri * np.array([np.cos(angle), np.sin(angle)])
    # Velocity perpendicular to radial direction (prograde)
    vel[i] = v_peri * np.array([-np.sin(angle), np.cos(angle)])

# Shift to center-of-mass frame
total_mass = mass.sum()
com_pos = (mass[:, None] * pos).sum(axis=0) / total_mass
com_vel = (mass[:, None] * vel).sum(axis=0) / total_mass
pos -= com_pos
vel -= com_vel


def compute_accelerations(pos, mass):
    """Compute gravitational accelerations for all bodies."""
    acc = np.zeros_like(pos)
    for i in range(N):
        for j in range(i + 1, N):
            r_vec = pos[j] - pos[i]
            r_mag = np.sqrt(r_vec[0]**2 + r_vec[1]**2)
            r_mag = max(r_mag, 1e6)  # softening to avoid singularities
            force_mag = G / (r_mag ** 3)
            acc[i] += mass[j] * force_mag * r_vec
            acc[j] -= mass[i] * force_mag * r_vec
    return acc


def compute_energy(pos, vel, mass):
    """Total energy of the system (for validation)."""
    KE = 0.5 * np.sum(mass * np.sum(vel**2, axis=1))
    PE = 0.0
    for i in range(N):
        for j in range(i + 1, N):
            r = np.linalg.norm(pos[j] - pos[i])
            PE -= G * mass[i] * mass[j] / max(r, 1e6)
    return KE + PE


# === Run simulation (Leapfrog / Velocity Verlet) ===
print(f"Simulating {N} bodies for {T_TOTAL/YEAR:.0f} years ({N_STEPS} steps, dt={DT/DAY:.1f} days)...")

trajectories = defaultdict(list)  # name -> list of (x_au, y_au)
time_points = []

acc = compute_accelerations(pos, mass)
E0 = compute_energy(pos, vel, mass)

for step in range(N_STEPS):
    # Velocity Verlet
    vel += 0.5 * acc * DT
    pos += vel * DT
    acc = compute_accelerations(pos, mass)
    vel += 0.5 * acc * DT

    if step % SAVE_EVERY == 0:
        t_years = step * DT / YEAR
        time_points.append(t_years)
        for i, name in enumerate(names):
            trajectories[name].append(pos[i].copy() / AU)

    if step % (N_STEPS // 10) == 0:
        t_years = step * DT / YEAR
        E = compute_energy(pos, vel, mass)
        dE = abs((E - E0) / E0)
        print(f"  t = {t_years:7.1f} yr  |  dE/E = {dE:.2e}")

E_final = compute_energy(pos, vel, mass)
print(f"Done. Final energy drift: dE/E = {abs((E_final - E0) / E0):.2e}")

# Convert to arrays
for name in names:
    trajectories[name] = np.array(trajectories[name])

# === Visualization ===
print("Generating plots...")

fig, axes = plt.subplots(1, 3, figsize=(22, 7))

# --- Plot 1: Full solar system orbits ---
ax = axes[0]
ax.set_facecolor("#0a0a2e")
for name in names:
    if name == "Sun":
        ax.plot(0, 0, 'o', color=bodies[name]["color"], markersize=8, zorder=10)
        continue
    traj = trajectories[name]
    ax.plot(traj[:, 0], traj[:, 1], color=bodies[name]["color"],
            linewidth=0.3, alpha=0.7)
    ax.plot(traj[-1, 0], traj[-1, 1], 'o', color=bodies[name]["color"],
            markersize=bodies[name]["size"], zorder=5)
    ax.annotate(name, (traj[-1, 0], traj[-1, 1]),
                color=bodies[name]["color"], fontsize=7,
                xytext=(5, 5), textcoords='offset points')
ax.set_xlim(-35, 35)
ax.set_ylim(-35, 35)
ax.set_aspect('equal')
ax.set_xlabel("x (AU)")
ax.set_ylabel("y (AU)")
ax.set_title("Solar System Orbits — 1000 Years", fontsize=13, color="white")
ax.tick_params(colors='gray')
for spine in ax.spines.values():
    spine.set_color('gray')

# --- Plot 2: Inner solar system ---
ax = axes[1]
ax.set_facecolor("#0a0a2e")
inner = ["Sun", "Mercury", "Venus", "Earth", "Mars"]
for name in inner:
    if name == "Sun":
        ax.plot(0, 0, 'o', color=bodies[name]["color"], markersize=10, zorder=10)
        continue
    traj = trajectories[name]
    ax.plot(traj[:, 0], traj[:, 1], color=bodies[name]["color"],
            linewidth=0.4, alpha=0.8)
    ax.plot(traj[-1, 0], traj[-1, 1], 'o', color=bodies[name]["color"],
            markersize=bodies[name]["size"], zorder=5)
    ax.annotate(name, (traj[-1, 0], traj[-1, 1]),
                color=bodies[name]["color"], fontsize=9,
                xytext=(5, 5), textcoords='offset points')
ax.set_xlim(-2.2, 2.2)
ax.set_ylim(-2.2, 2.2)
ax.set_aspect('equal')
ax.set_xlabel("x (AU)")
ax.set_ylabel("y (AU)")
ax.set_title("Inner Solar System — 1000 Years", fontsize=13, color="white")
ax.tick_params(colors='gray')
for spine in ax.spines.values():
    spine.set_color('gray')

# --- Plot 3: Radial distance from Sun over time ---
ax = axes[2]
ax.set_facecolor("#0a0a2e")
time_arr = np.array(time_points)
for name in names:
    if name == "Sun":
        continue
    traj = trajectories[name]
    r = np.sqrt(traj[:, 0]**2 + traj[:, 1]**2)
    ax.plot(time_arr, r, color=bodies[name]["color"],
            linewidth=0.5, alpha=0.8, label=name)
ax.set_xlabel("Time (years)")
ax.set_ylabel("Distance from Sun (AU)")
ax.set_title("Orbital Radii — 1000 Years", fontsize=13, color="white")
ax.legend(fontsize=7, loc='upper right', facecolor='#1a1a3e',
          edgecolor='gray', labelcolor='white')
ax.tick_params(colors='gray')
for spine in ax.spines.values():
    spine.set_color('gray')

plt.tight_layout()
plt.savefig("/Users/anthonygrant/solar_system_1000yr.png", dpi=180,
            bbox_inches='tight', facecolor='#0a0a2e')
print("Saved: solar_system_1000yr.png")
plt.close()

# === Orbital period validation ===
print("\n--- Orbital Period Validation ---")
known_periods = {
    "Mercury": 0.241, "Venus": 0.615, "Earth": 1.000, "Mars": 1.881,
    "Jupiter": 11.86, "Saturn": 29.46, "Uranus": 84.01, "Neptune": 164.8
}

for name in names:
    if name == "Sun":
        continue
    traj = trajectories[name]
    # Estimate period from zero-crossings of y when x > 0
    y = traj[:, 1]
    crossings = []
    for k in range(1, len(y)):
        if y[k-1] < 0 and y[k] >= 0 and traj[k, 0] > 0:
            # Linear interpolation for crossing time
            frac = -y[k-1] / (y[k] - y[k-1])
            t_cross = time_arr[k-1] + frac * (time_arr[k] - time_arr[k-1])
            crossings.append(t_cross)
    if len(crossings) >= 2:
        periods = np.diff(crossings)
        mean_period = np.mean(periods)
        known = known_periods[name]
        err = abs(mean_period - known) / known * 100
        print(f"  {name:8s}: simulated = {mean_period:8.3f} yr, "
              f"known = {known:8.3f} yr, error = {err:.2f}%")
    else:
        print(f"  {name:8s}: not enough crossings to estimate period")

print("\nSimulation complete!")
