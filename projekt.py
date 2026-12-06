import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pint
import os
from collections import namedtuple

os.makedirs("plots", exist_ok=True)
si = pint.UnitRegistry()
si.setup_matplotlib()

RiverConstants = namedtuple(
    "RiverConstants",
    [
        "X_OBS",
        "U_VELOCITY",
        "D_DIFFUSION"
    ]
)

params = RiverConstants(
    X_OBS=970.0 * si.meter,
    U_VELOCITY=0.138 * (si.meter / si.second),
    D_DIFFUSION=0.989 * (si.meter**2 / si.second),
)

df_r2 = pd.read_excel("dane/Stezenia_czas_tryt_Uproszczony.xlsx", sheet_name="R2")
t_exp = df_r2["t [h]"].to_numpy() * si.hour
c_exp = df_r2["A, kBq/l"].to_numpy() * (si.kilobecquerel / si.liter)
u_exp = df_r2["u(A)"].to_numpy() * (si.kilobecquerel / si.liter)

c_bkg = np.mean(c_exp[:8])
c_net = np.maximum(0.0 * c_exp.units, c_exp - c_bkg)

m0_exp = np.trapezoid(c_net, t_exp)
print(f"Tło pomiarowe: {c_bkg.to(si.becquerel/ si.liter):.3f~P}")
print(f"Moment zerowy M0: {m0_exp:.4f~P}")

def czasy_ade(params, n=10_000, dt=10.0 * si.second, seed=101):
    rng = np.random.default_rng(seed)
    sigma = np.sqrt(2 * params.D_DIFFUSION * dt)

    x = np.zeros(n) * si.meter
    t = np.zeros(n) * si.second
    t_arrival = np.full(n, np.nan) * si.second
    still_running_idx = np.arange(n)

    while still_running_idx.size > 0:
        dx = params.U_VELOCITY * dt + sigma * rng.standard_normal(still_running_idx.size)
        x_new = x[still_running_idx] + dx
        arrived_flag = x_new >= params.X_OBS
        finished_idx = still_running_idx[arrived_flag]

        # t_arrival = t + [ (X_OBS - x)/Delta x ] * Delta t
        t_arrival[finished_idx] = (
            t[finished_idx]
            + (params.X_OBS - x[finished_idx]) / dx[arrived_flag] * dt
        )

        x[still_running_idx] = x_new
        t[still_running_idx] += dt

        not_arrived_flag = ~arrived_flag
        time_limit_flag = t[still_running_idx] < 1e6 * si.second
        still_running_idx = still_running_idx[not_arrived_flag & time_limit_flag]

    return t_arrival
####
t_ade = czasy_ade(params, n=10_000)

# f - gęstość rozkładu czasu przejścia f(t) = c(t)/M0
f_exp = (c_net / m0_exp).to(1 / si.hour)
mask_exp = (f_exp > 0 * f_exp.units) & (t_exp > 0 * si.hour)
t_min = t_exp[mask_exp].min().to(si.hour).magnitude
t_max = t_exp[mask_exp].max().to(si.hour).magnitude
bins = np.logspace(np.log10(t_min), np.log10(t_max), 60) * si.hour

counts, bin_edges = np.histogram(
    t_ade.to(si.hour).magnitude,
    bins=bins.magnitude,
    density=True,
)
f_ade = counts * (1 / si.hour)
bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:]) * si.hour
mask_ade = f_ade > 0 * f_ade.units

fig, ax = plt.subplots(figsize=(7, 4))
ax.loglog(t_exp[mask_exp], f_exp[mask_exp], "ko", ms=4, label="Pomiary R2 (Kocinka)")
ax.loglog(bin_centers[mask_ade], f_ade[mask_ade], "b--", lw=2, label="BTC - ADE")

ax.set_xlabel(f"Czas [{t_exp.units:~P}]")
ax.set_ylabel(f"Gęstość rozkładu czasu przejścia f(t) [{f_exp.units:~P}]")
ax.set_ylim(1e-6, 5)
ax.grid(True, which="both", ls="--", alpha=0.4)
ax.legend()
plt.show()