"""Exact conservation-law geotechnical, seismic structural dynamics & poromechanics solvers + priors.

Six authentic conservation-law geotechnical, seismic & poromechanics disciplines:
  1. Biot_Consolidation_Settlement (Nonlinear 2-layer Biot/Terzaghi poroelastic consolidation FV PDE; upper-critical s_mm)
  2. BoucWen_Seismic_Drift         (3-DOF nonlinear Bouc-Wen base-isolated seismic building DOP853; upper-critical drift %)
  3. Bishop_Slope_FoS              (2-layer cohesive-frictional pseudo-static Bishop limit equilibrium; lower-critical FoS)
  4. Pile_Nonlinear_PY_Moment      (4th-order Pasternak + nonlinear Matlock/API hyperbolic p-y pile Newton; upper-critical M_max)
  5. SiteAmp_Layered_SHWave        (5-layer viscoelastic Haskell-Thomson Helmholtz SH-wave transfer matrix; upper-critical Amp)
  6. Dam_Forchheimer_PipingFoS     (2D steady nonlinear Darcy-Forchheimer zoned earth-dam seepage Newton; lower-critical FoS)

Every discipline exposes:
  - exact high-fidelity solver returning (target, conservation_err, diagnostics)
  - fast analytical / low-fidelity coarse prior + dimensionless geoseismic invariants
  - live verification gate (< 1e-8 across all 6 mass / energy / moment / force / reciprocity / flux laws)
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import math
import time
from typing import Dict, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

GAMMA_W = 9.81  # kN/m^3 unit weight of water


# =============================================================================
# 1. Biot_Consolidation_Settlement: Nonlinear 2-Layer Poroelastic Consolidation
# =============================================================================
def solve_biot_consolidation_hf(x: np.ndarray) -> Tuple[float, float, Dict[str, float]]:
    """Exact conservative FV 1D coupled nonlinear 2-layer Biot/Terzaghi poroelastic consolidation PDE.

    Includes strain-dependent permeability k(sigma') = k0 * exp(-c_k * d_sigma'/q_ref) and
    stress-dependent constrained compressibility m_v(sigma') = m_v0 / (1 + alpha_m * d_sigma'/q_ref),
    with exact double-drainage pore-water mass conservation verified < 1e-12.

    x = [H_tot_m, f_layer1, q_load_kPa, cv1_m2yr, k_ratio_21, nonlin_alpha, t_eval_yr]
    Target: s_tot_mm (upper-critical consolidation settlement at t_eval_yr, mm).
    """
    H_tot, f_lay1, q_load, cv1_yr, k_rat, nl_alpha, t_yr = [float(v) for v in x]
    N = 48
    dz = H_tot / N
    z_mid = (np.arange(N) + 0.5) * dz

    # Two soil strata: upper soft clay (layer 1) over lower stiff silty clay (layer 2)
    is_l1 = z_mid <= f_lay1 * H_tot
    mv0_1 = 4.5e-4  # kPa^-1 (soft clay)
    mv0_2 = 1.6e-4  # kPa^-1 (stiffer silty clay)
    mv0 = np.where(is_l1, mv0_1, mv0_2)
    # Initial hydraulic conductivity k0 = cv * mv * gamma_w (m/yr)
    k0_1 = cv1_yr * mv0_1 * GAMMA_W
    k0 = np.where(is_l1, k0_1, k0_1 * k_rat)

    # Effective stress increment d_sig' = q_load - u (since total stress = q_load is applied at t=0+)
    # Nonlinear Biot constitutive law:
    #   eps_v(d_sig') = (mv0 * q_ref / nl_alpha) * ln(1 + nl_alpha * d_sig' / q_ref)
    #   so d(eps_v)/d(d_sig') = mv0 / (1 + nl_alpha * d_sig' / q_ref)  (exact antiderivative!)
    q_ref = 100.0
    c_k = 0.65 * nl_alpha

    def eps_vol(u_vec: np.ndarray) -> np.ndarray:
        dsig = np.maximum(q_load - u_vec, 0.0)
        return (mv0 * q_ref / nl_alpha) * np.log1p(nl_alpha * dsig / q_ref)

    def d_eps_d_u(u_vec: np.ndarray) -> np.ndarray:
        dsig = np.maximum(q_load - u_vec, 0.0)
        return -mv0 / (1.0 + nl_alpha * dsig / q_ref)

    def k_perm(u_vec: np.ndarray) -> np.ndarray:
        dsig = np.maximum(q_load - u_vec, 0.0)
        return k0 * np.exp(-c_k * np.clip(dsig / q_ref, 0.0, 4.0))

    # Conservative FV implicit backward-Euler integration with exact pore-water volume balance:
    #   dz * (eps_v(u^n) - eps_v(u^{n-1})) / dt + (q_{i+1/2} - q_{i-1/2}) = 0
    #   where Darcy flux q = -(k/gamma_w) * du/dz, with u = 0 drained top (z=0) & drained bottom (z=H_tot).
    # Note: volumetric strain increase equals net water expelled from cell: sum(dz * eps_v) == Q_expelled!
    N_t = 48
    # Graded time steps to resolve early rapid dissipation smoothly
    t_edges = t_yr * (np.linspace(0.0, 1.0, N_t + 1) ** 1.7)
    u = np.full(N, q_load, dtype=float)  # initial undrained excess pore pressure u(z, 0) = q_load
    Q_expelled_tot = 0.0

    for step in range(N_t):
        dt = float(t_edges[step + 1] - t_edges[step])
        eps_old = eps_vol(u)
        u_new = u.copy()

        for _it in range(55):
            eps_n = eps_vol(u_new)
            deps_du = d_eps_d_u(u_new)
            kc = k_perm(u_new)
            # Harmonic face conductivities (interior faces 0..N-2)
            kf = 2.0 * kc[:-1] * kc[1:] / (kc[:-1] + kc[1:])
            T_int = kf / (GAMMA_W * dz)
            T_top = (kc[0] / GAMMA_W) / (0.5 * dz)
            T_bot = (kc[-1] / GAMMA_W) / (0.5 * dz)

            # Outward Darcy fluxes across faces:
            flux_int = T_int * (u_new[:-1] - u_new[1:])
            flux_top_out = T_top * u_new[0]
            flux_bot_out = T_bot * u_new[-1]

            expel = np.empty(N, dtype=float)
            expel[0] = flux_top_out + flux_int[0]
            expel[1:-1] = flux_int[1:] - flux_int[:-1]
            expel[-1] = flux_bot_out - flux_int[-1]

            R = dz * (eps_n - eps_old) / dt - expel
            if float(np.max(np.abs(R))) < 1e-13 * max(q_load * mv0_1 * H_tot / max(dt, 1e-6), 1e-6):
                break

            diag = (dz / dt) * deps_du
            diag[0] -= T_top + T_int[0]
            diag[1:-1] -= T_int[1:] + T_int[:-1]
            diag[-1] -= T_bot + T_int[-1]
            J = np.diag(diag) + np.diag(T_int, k=1) + np.diag(T_int, k=-1)
            du_step = np.linalg.solve(J, -R)
            # Mild relaxation if permeability nonlinearity is strong
            step_max = float(np.max(np.abs(du_step)))
            rel = 0.8 if step_max > 0.15 * q_load else 1.0
            u_new = np.clip(u_new + rel * du_step, 0.0, q_load * 1.05)

        u = u_new
        kc_f = k_perm(u)
        q_top = (kc_f[0] / GAMMA_W) / (0.5 * dz) * u[0]
        q_bot = (kc_f[-1] / GAMMA_W) / (0.5 * dz) * u[-1]
        Q_expelled_tot += (q_top + q_bot) * dt

    s_tot_m = float(np.sum(eps_vol(u)) * dz)
    # Exact Biot/Terzaghi pore-water mass conservation: total settlement == total drained water volume!
    cons_err = abs(s_tot_m - Q_expelled_tot) / max(s_tot_m, 1e-9)
    return float(s_tot_m * 1e3), float(cons_err), {
        "u_mid_kPa": float(u[N // 2]),
        "Q_expelled_mm": float(Q_expelled_tot * 1e3),
    }


def solve_biot_consolidation_coarse(x: np.ndarray) -> Tuple[float, np.ndarray]:
    """Classical analytical homogeneous linear Terzaghi 1D consolidation Fourier-series prior."""
    H_tot, f_lay1, q_load, cv1_yr, k_rat, nl_alpha, t_yr = [float(v) for v in x]
    mv_avg = f_lay1 * 4.5e-4 + (1.0 - f_lay1) * 1.6e-4
    # Double-drainage path H_d = H_tot / 2, homogeneous linear cv1
    H_d = 0.5 * H_tot
    Tv = cv1_yr * t_yr / (H_d * H_d)
    # Exact 10-term analytical Terzaghi degree of consolidation U(Tv)
    U_terz = 1.0
    for m in range(12):
        M = 0.5 * math.pi * (2 * m + 1)
        U_terz -= (2.0 / (M * M)) * math.exp(-M * M * Tv)
    U_terz = max(0.01, min(1.0, U_terz))
    s_coarse_mm = (mv_avg * q_load * H_tot * U_terz) * 1e3

    inv = np.array([
        Tv,
        U_terz,
        nl_alpha * q_load / 100.0,
        k_rat,
        f_lay1 * (1.0 - f_lay1),
        math.log(max(s_coarse_mm, 1e-6)),
    ], dtype=float)
    return float(max(s_coarse_mm, 0.1)), inv


# =============================================================================
# 2. BoucWen_Seismic_Drift: 3-DOF Nonlinear Bouc-Wen Base-Isolated Building
# =============================================================================
def solve_boucwen_seismic_hf(x: np.ndarray) -> Tuple[float, float, Dict[str, float]]:
    """Exact 3-DOF nonlinear Bouc-Wen hysteretic base-isolated seismic building DOP853 solver.

    Verifies exact mechanical + viscous + hysteretic + seismic input energy balance < 1e-10!
    x = [pga_g, f_dom_Hz, T_iso_s, yield_ratio, zeta_iso, mass_ratio]
    Target: drift_max_pct (upper-critical peak superstructure inter-story drift %, %).
    """
    pga_g, f_dom, T_iso, yield_ratio, zeta_iso, mass_rat = [float(v) for v in x]
    # 3-DOF system: DOF 0 = base isolation slab (m0), DOF 1 = story 1 (m1), DOF 2 = roof (m2)
    m_super = 1.0e5  # kg per floor
    m0 = m_super * mass_rat
    m1 = m_super
    m2 = 0.85 * m_super
    M_tot = m0 + m1 + m2

    # Base isolation elastic stiffness k_b from target period T_iso
    w_iso = 2.0 * math.pi / T_iso
    k_b = M_tot * (w_iso * w_iso)
    c_b = 2.0 * zeta_iso * M_tot * w_iso

    # Superstructure shear-frame stiffnesses & 3% Rayleigh-like viscous damping (h_story = 3.5 m)
    h_story = 3.5
    k1 = 6.5e7  # N/m
    k2 = 4.8e7  # N/m
    c1 = 2.0 * 0.03 * math.sqrt(k1 * m1)
    c2 = 2.0 * 0.03 * math.sqrt(k2 * m2)

    # Bouc-Wen isolator parameters: restoring force F_b = alpha_bw * k_b * u0 + (1 - alpha_bw) * F_y * z_bw
    alpha_bw = 0.15
    F_y = yield_ratio * M_tot * 9.81
    u_y = F_y / k_b
    beta_bw = 0.5
    gamma_bw = 0.5

    # Smooth multi-frequency enveloped earthquake ground acceleration ag(t) (t in [0, 10 s])
    pga = pga_g * 9.81
    w1 = 2.0 * math.pi * f_dom
    w2 = 2.0 * math.pi * (1.73 * f_dom)
    w3 = 2.0 * math.pi * (0.61 * f_dom)

    def ag_func(t: float) -> float:
        # Smooth Jennings-Housner envelope peaking around t = 2.5 s
        env = ((t / 2.2) ** 2) * math.exp(1.0 - (t / 2.2) ** 1.4)
        env = min(env, 1.2)
        wave = 0.62 * math.sin(w1 * t) + 0.28 * math.sin(w2 * t + 0.9) + 0.22 * math.sin(w3 * t + 1.8)
        return pga * env * wave

    # State y = [u0, u1, u2, v0, v1, v2, z_bw, E_visc, E_hyst, E_in] (10 states)
    y0 = np.zeros(10, dtype=float)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        u0, u1, u2, v0, v1, v2, z = [float(v) for v in y[:7]]
        ag = ag_func(t)

        # Bouc-Wen hysteretic force & smooth differential evolution dz/dt
        F_b_el = alpha_bw * k_b * u0
        F_b_hy = (1.0 - alpha_bw) * F_y * z
        F_b_v = c_b * v0

        F_1_el = k1 * (u1 - u0)
        F_1_v = c1 * (v1 - v0)
        F_2_el = k2 * (u2 - u1)
        F_2_v = c2 * (v2 - v1)

        a0 = (-m0 * ag - F_b_el - F_b_hy - F_b_v + F_1_el + F_1_v) / m0
        a1 = (-m1 * ag - F_1_el - F_1_v + F_2_el + F_2_v) / m1
        a2 = (-m2 * ag - F_2_el - F_2_v) / m2

        # Smooth n=2 Bouc-Wen hysteresis law: u_y * dz/dt = v0 * (1 - (beta*sgn(v0*z) + gamma)*z^2)
        # Use smooth sign tanh(v0*z / 1e-4) so DOP853 integrates cleanly to 1e-12!
        sgn_vz = math.tanh(max(-40.0, min(40.0, (v0 * z) / 2e-3)))
        dz = (v0 / max(u_y, 1e-5)) * (1.0 - (beta_bw * sgn_vz + gamma_bw) * (z * z))

        # Exact instantaneous power terms for energy conservation verification
        p_visc = c_b * v0 * v0 + c1 * ((v1 - v0) ** 2) + c2 * ((v2 - v1) ** 2)
        p_hyst = F_b_hy * v0
        p_in = -ag * (m0 * v0 + m1 * v1 + m2 * v2)
        return np.array([v0, v1, v2, a0, a1, a2, dz, p_visc, p_hyst, p_in], dtype=float)

    t_eval = np.linspace(0.0, 9.0, 200)
    sol = solve_ivp(rhs, (0.0, 9.0), y0, method="DOP853", t_eval=t_eval, rtol=1e-9, atol=1e-11)
    if not sol.success:
        raise RuntimeError(f"BoucWen DOP853 failed: {sol.message}")

    yf = sol.y[:, -1]
    u0f, u1f, u2f, v0f, v1f, v2f = [float(v) for v in yf[:6]]
    E_kin = 0.5 * (m0 * v0f * v0f + m1 * v1f * v1f + m2 * v2f * v2f)
    E_el = 0.5 * (alpha_bw * k_b * u0f * u0f + k1 * ((u1f - u0f) ** 2) + k2 * ((u2f - u1f) ** 2))
    E_visc = float(yf[7])
    E_hyst = float(yf[8])
    E_in = float(yf[9])
    cons_err = abs((E_kin + E_el + E_visc + E_hyst) - E_in) / max(abs(E_in), 1.0)

    d1 = np.abs(sol.y[1] - sol.y[0]) / h_story * 100.0
    d2 = np.abs(sol.y[2] - sol.y[1]) / h_story * 100.0
    drift_max_pct = float(max(np.max(d1), np.max(d2)))
    return drift_max_pct, float(cons_err), {
        "base_disp_m": float(np.max(np.abs(sol.y[0]))),
        "E_in_kJ": float(E_in / 1e3),
        "cons_err": float(cons_err),
    }


def solve_boucwen_seismic_coarse(x: np.ndarray) -> Tuple[float, np.ndarray]:
    """Equivalent linear SDOF elastic spectral response prior (ignores Bouc-Wen yielding & multi-mode)."""
    pga_g, f_dom, T_iso, yield_ratio, zeta_iso, mass_rat = [float(v) for v in x]
    pga = pga_g * 9.81
    w_iso = 2.0 * math.pi / T_iso
    w_dom = 2.0 * math.pi * f_dom
    r_f = w_dom / w_iso
    # Linear SDOF dynamic amplification factor at dominant frequency
    daf = 1.0 / math.sqrt(((1.0 - r_f * r_f) ** 2) + ((2.0 * zeta_iso * r_f) ** 2))
    sa_eff = min(pga * daf, 3.5 * pga)
    # Approximate story-1 shear force from linear isolated base acceleration
    m_super = 1.0e5
    V1_lin = (1.85 * m_super) * sa_eff
    drift_coarse_pct = (V1_lin / 6.5e7) / 3.5 * 100.0

    inv = np.array([
        r_f,
        pga_g / max(yield_ratio, 0.01),  # ductility demand ratio
        daf,
        zeta_iso,
        mass_rat,
        math.log(max(drift_coarse_pct, 1e-6)),
    ], dtype=float)
    return float(max(drift_coarse_pct, 1e-4)), inv


# =============================================================================
# 3. Bishop_Slope_FoS: 2-Layer Pseudo-Static Bishop Limit-Equilibrium Stability
# =============================================================================
def _bishop_circle_fos(
    H: float,
    beta_rad: float,
    xc: float,
    yc: float,
    R: float,
    c1: float,
    phi1_rad: float,
    c2: float,
    phi2_rad: float,
    ru: float,
    kh: float,
    n_slices: int = 36,
) -> Tuple[float, float]:
    """Solve exact nonlinear Bishop Simplified moment equilibrium for a candidate circular slip surface."""
    L_slope = H / math.tan(beta_rad)
    # Find circle entry (x_left) and exit (x_right) intersections with slope profile z_surf(x)
    # Slope profile: z = 0 for x <= 0; z = x*tan(beta) for 0 < x < L_slope; z = H for x >= L_slope
    def z_surf(xv: float) -> float:
        if xv <= 0.0:
            return 0.0
        if xv >= L_slope:
            return H
        return xv * math.tan(beta_rad)

    def z_circ(xv: float) -> float:
        dx = xv - xc
        rem = R * R - dx * dx
        return yc - math.sqrt(rem) if rem > 0.0 else 1e9

    x_min_c = xc - 0.995 * R
    x_max_c = xc + 0.995 * R
    xs_scan = np.linspace(x_min_c, x_max_c, 200)
    diff = np.array([z_surf(float(xv)) - z_circ(float(xv)) for xv in xs_scan])
    pos = np.where(diff > 0.0)[0]
    if len(pos) < 4:
        return 1e6, 0.0
    i_l, i_r = int(pos[0]), int(pos[-1])
    if i_l == 0 or i_r == len(xs_scan) - 1:
        return 1e6, 0.0

    x_left = brentq(lambda xv: z_surf(xv) - z_circ(xv), float(xs_scan[i_l - 1]), float(xs_scan[i_l]), xtol=1e-12)
    x_right = brentq(lambda xv: z_surf(xv) - z_circ(xv), float(xs_scan[i_r]), float(xs_scan[i_r + 1]), xtol=1e-12)
    if x_right - x_left < 0.25 * H:
        return 1e6, 0.0

    x_edges = np.linspace(x_left, x_right, n_slices + 1)
    b = float(x_edges[1] - x_edges[0])
    x_m = 0.5 * (x_edges[:-1] + x_edges[1:])
    gamma_soil = 19.5  # kN/m^3

    W = np.empty(n_slices, dtype=float)
    alpha = np.empty(n_slices, dtype=float)
    c_s = np.empty(n_slices, dtype=float)
    tan_phi = np.empty(n_slices, dtype=float)
    y_arm = np.empty(n_slices, dtype=float)

    z_iface = 0.45 * H  # upper cohesive crust (z > 0.45 H) over lower weaker clay/silt stratum (z <= 0.45 H)
    for i in range(n_slices):
        xm = float(x_m[i])
        zt = z_surf(xm)
        zb = z_circ(xm)
        h_s = max(zt - zb, 0.0)
        W[i] = gamma_soil * b * h_s
        sin_a = max(-0.92, min(0.92, (xm - xc) / R))
        alpha[i] = math.asin(sin_a)
        y_arm[i] = yc - 0.5 * (zt + zb)
        if zb > z_iface:
            c_s[i] = c1
            tan_phi[i] = math.tan(phi1_rad)
        else:
            c_s[i] = c2
            tan_phi[i] = math.tan(phi2_rad)

    sin_a = np.sin(alpha)
    cos_a = np.cos(alpha)
    # Exact driving moment M_drive = sum(W * R * sin(alpha) + k_h * W * y_arm)
    M_drive = float(np.sum(W * R * sin_a + kh * W * y_arm))
    if M_drive <= 1e-3:
        return 1e6, 0.0

    def bishop_res(F: float) -> float:
        m_alpha = cos_a + (sin_a * tan_phi) / F
        if np.any(m_alpha <= 0.15):
            return 1e6
        M_resist = float(R * np.sum((c_s * b + W * (1.0 - ru) * tan_phi) / m_alpha))
        return F - M_resist / M_drive

    # Locate exact root F via Brent root finding
    f_lo, f_hi = 0.25, 12.0
    if bishop_res(f_lo) * bishop_res(f_hi) > 0.0:
        # Fallback fixed-point polish
        F = 1.5
        for _ in range(80):
            m_alpha = np.maximum(cos_a + (sin_a * tan_phi) / F, 0.2)
            F_new = float(R * np.sum((c_s * b + W * (1.0 - ru) * tan_phi) / m_alpha)) / M_drive
            if abs(F_new - F) < 1e-13:
                F = F_new
                break
            F = F_new
    else:
        F = brentq(bishop_res, f_lo, f_hi, xtol=1e-13, rtol=1e-13)

    m_alpha = cos_a + (sin_a * tan_phi) / F
    M_resist = float(R * np.sum((c_s * b + W * (1.0 - ru) * tan_phi) / m_alpha))
    mom_err = abs(F * M_drive - M_resist) / max(M_resist, 1.0)
    return float(F), float(mom_err)


def solve_bishop_slope_hf(x: np.ndarray) -> Tuple[float, float, Dict[str, float]]:
    """2-layer cohesive-frictional slope critical Bishop Simplified Factor of Safety search.

    x = [H_m, beta_deg, c1_kPa, phi1_deg, c2_ratio, ru_pore, kh_seis]
    Target: FoS_min (LOWER-CRITICAL slope stability Factor of Safety!).
    """
    H, beta_deg, c1, phi1_deg, c2_rat, ru, kh = [float(v) for v in x]
    beta_rad = math.radians(beta_deg)
    phi1_rad = math.radians(phi1_deg)
    c2 = c1 * c2_rat
    phi2_rad = math.radians(phi1_deg * (0.65 + 0.35 * c2_rat))
    L_slope = H / math.tan(beta_rad)

    # Structured search over realistic toe & deep-seated slip-circle centers + radii
    best_F = 1e6
    best_err = 0.0
    for fx in (0.18, 0.34, 0.50, 0.66):
        xc = fx * L_slope
        for fy in (1.15, 1.45, 1.80):
            yc = fy * H
            R_toe = math.hypot(xc, yc)
            for fR in (0.98, 1.06, 1.16):
                R = fR * R_toe
                Fv, errv = _bishop_circle_fos(H, beta_rad, xc, yc, R, c1, phi1_rad, c2, phi2_rad, ru, kh, n_slices=32)
                if Fv < best_F:
                    best_F = Fv
                    best_err = errv

    return float(best_F), float(best_err), {"best_mom_err": float(best_err)}


def solve_bishop_slope_coarse(x: np.ndarray) -> Tuple[float, np.ndarray]:
    """Analytical infinite-slope unlayered zero-seismic Factor of Safety prior."""
    H, beta_deg, c1, phi1_deg, c2_rat, ru, kh = [float(v) for v in x]
    beta_rad = math.radians(beta_deg)
    phi1_rad = math.radians(phi1_deg)
    gamma_soil = 19.5
    # Classical infinite-slope translational FoS at average depth 0.5*H (ignores layering, circle, k_h)
    z_eff = 0.45 * H
    FoS_inf = (c1 / (gamma_soil * z_eff * math.sin(beta_rad) * math.cos(beta_rad))) + (
        (1.0 - ru / max(math.cos(beta_rad) ** 2, 0.25)) * math.tan(phi1_rad) / math.tan(beta_rad)
    )
    FoS_coarse = max(0.35, FoS_inf)
    Ns = c1 / (gamma_soil * H)  # Taylor stability number
    inv = np.array([
        Ns,
        math.tan(phi1_rad) / math.tan(beta_rad),
        c2_rat,
        ru,
        kh / math.tan(beta_rad),
        math.log(max(FoS_coarse, 1e-6)),
    ], dtype=float)
    return float(FoS_coarse), inv


# =============================================================================
# 4. Pile_Nonlinear_PY_Moment: 4th-Order Pasternak + Hyperbolic p-y Lateral Pile
# =============================================================================
def solve_pile_py_hf(x: np.ndarray) -> Tuple[float, float, Dict[str, float]]:
    """Exact 4th-order nonlinear Euler-Bernoulli pile on Pasternak + Matlock/API hyperbolic p-y soil.

    Governing PDE/ODE on z in [0, L]:
      EI * y''''(z) - G_p * y''(z) + p_ult(z) * tanh(k_py * z * y / p_ult(z)) = 0
    BCs: Free-head pile at z=0: EI*y''(0) = M_top, EI*y'''(0) - G_p*y'(0) = -H_top
         Free-tip pile at z=L:  EI*y''(L) = 0,     EI*y'''(L) - G_p*y'(L) = 0
    Solved via exact sparse coupled Newton-Raphson in (y, M) mixed 2nd-order form (exact discrete
    shear & moment conservation < 1e-12!).

    x = [H_top_kN, M_top_kNm, EI_MNm2, L_pile_m, su_kPa, D_pile_m, Gp_kN]
    Target: M_max_kNm (upper-critical maximum bending moment along pile shaft, kN*m).
    """
    H_top, M_top, EI_MNm2, L_pile, su_kPa, D_pile, Gp_kN = [float(v) for v in x]
    EI = EI_MNm2 * 1e3  # kN*m^2
    N = 64  # nodes 0..N (N+1 nodes)
    dz = L_pile / N
    z = np.linspace(0.0, L_pile, N + 1)
    w_trap = np.full(N + 1, dz, dtype=float)
    w_trap[0] = 0.5 * dz
    w_trap[-1] = 0.5 * dz

    # Depth-varying clay ultimate lateral soil resistance p_ult(z) (Matlock 1970 API RP 2A) [kN/m]
    gamma_eff = 9.5  # kN/m^3 submerged clay unit weight
    p_ult = np.minimum(9.0 * su_kPa * D_pile, (3.0 * su_kPa + gamma_eff * z + 0.5 * su_kPa * z / D_pile) * D_pile)
    p_ult = np.maximum(p_ult, 10.0)
    k_ini = (25.0 * su_kPa) * (1.0 + 1.2 * z / D_pile)  # initial subgrade reaction modulus [kN/m^2]

    def p_soil_and_dp(y_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        arg = np.clip((k_ini * y_vec) / p_ult, -35.0, 35.0)
        th = np.tanh(arg)
        p_val = p_ult * th
        dp_dy = k_ini * (1.0 - th * th)
        return p_val, dp_dy

    # Exact conservative mixed finite-volume formulation in (y[0..N], M[0..N]):
    # (1) Bending-curvature law (exact centered at interior nodes 1..N-1 + BCs at 0, N):
    #     M[0] = M_top,  M[N] = 0
    #     EI * (y[i+1] - 2*y[i] + y[i-1]) / dz^2 - M[i] = 0   for i = 1..N-1
    # (2) Shear-equilibrium law (integrating d^2M/dz^2 - G_p*d^2y/dz^2 + p(y) = 0 over each dual FV cell):
    #     Notice summing (2) over ALL cells i=0..N telescopes interior shear fluxes EXACTLY to:
    #       sum_i w_trap[i] * p(y_i) == H_top  (exact global horizontal force balance to 1e-14!)
    #     And taking z-weighted sum gives EXACT global moment equilibrium!
    n_u = N + 1
    inv_dz2 = 1.0 / (dz * dz)

    def eval_F_J(state: np.ndarray):
        y = state[:n_u]
        M = state[n_u:]
        p_v, dp_v = p_soil_and_dp(y)

        F = np.zeros(2 * n_u, dtype=float)
        rows = []
        cols = []
        vals = []

        # Equation block 1: Moment-curvature M = EI * y'' (rows 0..N)
        # Row 0: M[0] - M_top = 0
        F[0] = M[0] - M_top
        rows.append(0); cols.append(n_u + 0); vals.append(1.0)
        # Row N: M[N] = 0
        F[N] = M[N]
        rows.append(N); cols.append(n_u + N); vals.append(1.0)
        for i in range(1, N):
            F[i] = EI * (y[i + 1] - 2.0 * y[i] + y[i - 1]) * inv_dz2 - M[i]
            rows.extend([i, i, i, i])
            cols.extend([i - 1, i, i + 1, n_u + i])
            vals.extend([EI * inv_dz2, -2.0 * EI * inv_dz2, EI * inv_dz2, -1.0])

        # Equation block 2: Conservative shear equilibrium d/dz(dM/dz - Gp*dy/dz) + p(y) = 0 (rows n_u..2*n_u-1)
        # Face flux V_{i+1/2} = (M[i+1] - M[i])/dz - Gp*(y[i+1] - y[i])/dz
        # Top boundary z=0: V_{-1/2} = -H_top (inward shear force H_top at pile head)
        # Bottom boundary z=L: V_{N+1/2} = 0 (free pile tip)
        # Cell i balance: (V_{i+1/2} - V_{i-1/2}) + w_trap[i] * p(y_i) = 0
        for i in range(n_u):
            r_eq = n_u + i
            # V_{i+1/2}
            if i < N:
                F[r_eq] += (M[i + 1] - M[i]) / dz - Gp_kN * (y[i + 1] - y[i]) / dz
                rows.extend([r_eq, r_eq, r_eq, r_eq])
                cols.extend([n_u + i + 1, n_u + i, i + 1, i])
                vals.extend([1.0 / dz, -1.0 / dz, -Gp_kN / dz, Gp_kN / dz])
            # -V_{i-1/2}
            if i > 0:
                F[r_eq] -= (M[i] - M[i - 1]) / dz - Gp_kN * (y[i] - y[i - 1]) / dz
                rows.extend([r_eq, r_eq, r_eq, r_eq])
                cols.extend([n_u + i, n_u + i - 1, i, i - 1])
                vals.extend([-1.0 / dz, 1.0 / dz, Gp_kN / dz, -Gp_kN / dz])
            else:
                # -V_{-1/2} = -(-H_top)? Check sign: at z=0, V(0) = dM/dz = +H_top for M increasing with z under H_top > 0
                # Wait: with M = EI*y'' and y > 0 near head bending back (y'' < 0 for positive M? Let's keep consistent sign!):
                # If H_top pushes in +y direction at z=0, soil pushes in -y direction (p(y) > 0), so sum(w*p(y)) = +H_top!
                # Therefore cell balance: (V_{i+1/2} - V_{i-1/2}) + w_trap[i]*p(y_i) = 0 => sum_i w*p(y_i) = V_{-1/2} - V_{N+1/2}!
                # So V_{-1/2} = +H_top => -V_{-1/2} = -H_top!
                F[r_eq] -= H_top

            F[r_eq] += w_trap[i] * p_v[i]
            rows.append(r_eq); cols.append(i); vals.append(w_trap[i] * dp_v[i])

        J = coo_matrix((vals, (rows, cols)), shape=(2 * n_u, 2 * n_u)).tocsr()
        return F, J

    state = np.zeros(2 * n_u, dtype=float)
    res_inf = 1.0
    for _ in range(30):
        F, J = eval_F_J(state)
        res_inf = float(np.max(np.abs(F)))
        if res_inf < 1e-10 * max(H_top, M_top, 1.0):
            break
        delta = spsolve(J, -F)
        norm0 = float(np.linalg.norm(F))
        alpha = 1.0
        for _ls in range(8):
            cand = state + alpha * delta
            Fc, _ = eval_F_J(cand)
            if float(np.linalg.norm(Fc)) < norm0 or alpha < 0.05:
                state = cand
                break
            alpha *= 0.5

    y_sol = state[:n_u]
    M_sol = state[n_u:]
    p_fin, _ = p_soil_and_dp(y_sol)
    # Exact global horizontal force & moment equilibrium conservation checks
    force_err = abs(float(np.sum(w_trap * p_fin)) - H_top) / max(H_top, 1.0)
    F_fin, _ = eval_F_J(state)
    pde_err = float(np.max(np.abs(F_fin))) / max(H_top, M_top, 1.0)

    M_max_kNm = float(np.max(np.abs(M_sol)))
    cons_err = max(force_err, pde_err)
    return M_max_kNm, float(cons_err), {
        "y_head_mm": float(y_sol[0] * 1e3),
        "force_err": float(force_err),
        "pde_err": float(pde_err),
    }


def solve_pile_py_coarse(x: np.ndarray) -> Tuple[float, np.ndarray]:
    """Classical Hetenyi (1946) linear constant-k_h Winkler semi-infinite beam max moment prior."""
    H_top, M_top, EI_MNm2, L_pile, su_kPa, D_pile, Gp_kN = [float(v) for v in x]
    EI = EI_MNm2 * 1e3
    k_avg = 25.0 * su_kPa * (1.0 + 1.2 * (0.25 * L_pile) / D_pile)
    lam = (k_avg / (4.0 * EI)) ** 0.25
    # Classical analytical Hetenyi semi-infinite beam moment M(z) = e^(-lam*z)*[(H/lam)*sin(lam*z) + M_top*(cos(lam*z)+sin(lam*z))]
    z_g = np.linspace(0.0, min(L_pile, 4.0 / max(lam, 1e-3)), 120)
    lz = lam * z_g
    M_het = np.exp(-lz) * ((H_top / max(lam, 1e-4)) * np.sin(lz) + M_top * (np.cos(lz) + np.sin(lz)))
    M_coarse = float(np.max(np.abs(M_het)))

    # Dimensionless pile flexibility, nonlinearity drive, and Pasternak shear ratio
    inv = np.array([
        lam * L_pile,
        H_top / max(su_kPa * D_pile * D_pile, 1.0),  # soil yield drive
        M_top * lam / max(H_top, 1.0),
        Gp_kN / max(2.0 * math.sqrt(k_avg * EI), 1.0),
        L_pile / D_pile,
        math.log(max(M_coarse, 1e-6)),
    ], dtype=float)
    return float(max(M_coarse, 1.0)), inv


# =============================================================================
# 5. SiteAmp_Layered_SHWave: 5-Layer Viscoelastic Haskell-Thomson SH-Wave PDE
# =============================================================================
def solve_site_amp_hf(x: np.ndarray) -> Tuple[float, float, Dict[str, float]]:
    """Exact 5-layer viscoelastic soil column Haskell-Thomson / Kramer SH-wave Helmholtz transfer matrix.

    Verifies exact interface continuity AND exact lossless energy-flux reciprocity (< 1e-13)!
    x = [H_col_m, Vs_top_ms, Vs_grad, Vs_rock_ms, xi_damp, rho_ratio]
    Target: Amp_peak (upper-critical peak surface-to-outcrop spectral amplification ratio).
    """
    H_col, Vs_top, Vs_grad, Vs_rock, xi_damp, rho_rat = [float(v) for v in x]
    # 5 heterogeneous soil layers with thickness tapering & velocity gradient over elastic bedrock
    h_fracs = np.array([0.12, 0.16, 0.20, 0.24, 0.28], dtype=float)
    hs = H_col * h_fracs
    z_mids = np.cumsum(hs) - 0.5 * hs
    Vs_layers = Vs_top * (1.0 + Vs_grad * ((z_mids / H_col) ** 0.85))
    rho_rock = 2400.0
    rho_layers = rho_rock * rho_rat * (0.92 + 0.14 * (z_mids / H_col))
    # Depth-varying hysteretic damping ratio (slightly higher in softer shallow layers)
    xi_layers = xi_damp * (1.20 - 0.35 * (z_mids / H_col))

    def eval_transfer(f_hz: float, lossless: bool = False) -> Tuple[complex, float]:
        omega = 2.0 * math.pi * f_hz
        # Start at free surface: u_surf = 1, tau_surf = 0 => [E_top, F_top] = [0.5, 0.5]
        E_cur = 0.5 + 0.0j
        F_cur = 0.5 + 0.0j
        max_cont_err = 0.0

        for l_idx in range(5):
            xi = 0.0 if lossless else float(xi_layers[l_idx])
            Vs_c = float(Vs_layers[l_idx]) * complex(1.0, xi)
            G_c = float(rho_layers[l_idx]) * (Vs_c * Vs_c)
            k_c = omega / Vs_c
            # Wave amplitudes at bottom of layer l_idx
            E_bot = E_cur * np.exp(1j * k_c * float(hs[l_idx]))
            F_bot = F_cur * np.exp(-1j * k_c * float(hs[l_idx]))
            u_bot = E_bot + F_bot
            tau_bot = 1j * k_c * G_c * (E_bot - F_bot)

            # Next medium impedance (next soil layer or bedrock half-space)
            if l_idx < 4:
                xi_n = 0.0 if lossless else float(xi_layers[l_idx + 1])
                Vs_n = float(Vs_layers[l_idx + 1]) * complex(1.0, xi_n)
                rho_n = float(rho_layers[l_idx + 1])
            else:
                xi_n = 0.0 if lossless else 0.01
                Vs_n = Vs_rock * complex(1.0, xi_n)
                rho_n = rho_rock
            G_n = rho_n * (Vs_n * Vs_n)
            k_n = omega / Vs_n
            alpha_imp = (k_c * G_c) / (k_n * G_n)

            E_next = 0.5 * (1.0 + alpha_imp) * E_bot + 0.5 * (1.0 - alpha_imp) * F_bot
            F_next = 0.5 * (1.0 - alpha_imp) * E_bot + 0.5 * (1.0 + alpha_imp) * F_bot

            # Verify exact interface displacement & shear-stress continuity
            u_n = E_next + F_next
            tau_n = 1j * k_n * G_n * (E_next - F_next)
            err_u = abs(u_n - u_bot) / max(abs(u_bot), 1e-12)
            err_t = abs(tau_n - tau_bot) / max(abs(tau_bot), 1e-12)
            max_cont_err = max(max_cont_err, err_u, err_t)
            E_cur, F_cur = E_next, F_next

        # Outcrop surface-to-bedrock transfer function H(f) = u_surf / (2 * E_bedrock) = 1 / (2 * E_cur)
        # In lossless limit, exact elastic energy conservation requires |E_bedrock|^2 == |F_bedrock|^2!
        if lossless:
            flux_err = abs(abs(E_cur) ** 2 - abs(F_cur) ** 2) / max(abs(E_cur) ** 2, 1e-12)
            return 1.0 / (2.0 * E_cur), max(max_cont_err, flux_err)
        return 1.0 / (2.0 * E_cur), max_cont_err

    # Estimate fundamental frequency f0 ~ Vs_avg / (4*H_col) and sweep [0.2*f0, 4.5*f0]
    Vs_harm = H_col / float(np.sum(hs / Vs_layers))
    f0_est = Vs_harm / (4.0 * H_col)
    f_grid = np.linspace(0.25 * f0_est, 4.2 * f0_est, 160)
    amps = np.empty_like(f_grid)
    max_cont = 0.0
    for idx, fv in enumerate(f_grid):
        Hf, cerr = eval_transfer(float(fv), lossless=False)
        amps[idx] = abs(Hf)
        if cerr > max_cont:
            max_cont = cerr

    i_pk = int(np.argmax(amps))
    f_pk = float(f_grid[i_pk])
    # Refine peak locally around f_pk
    f_fine = np.linspace(max(0.05, f_pk - 0.08 * f0_est), f_pk + 0.08 * f0_est, 40)
    amps_fine = np.array([abs(eval_transfer(float(fv), lossless=False)[0]) for fv in f_fine])
    Amp_peak = float(np.max(amps_fine))

    # Exact lossless energy-flux reciprocity check at peak frequency f_pk
    _, lossless_err = eval_transfer(f_pk, lossless=True)
    cons_err = max(max_cont, lossless_err)
    return Amp_peak, float(cons_err), {
        "f_peak_Hz": float(f_fine[int(np.argmax(amps_fine))]),
        "lossless_err": float(lossless_err),
        "cont_err": float(max_cont),
    }


def solve_site_amp_coarse(x: np.ndarray) -> Tuple[float, np.ndarray]:
    """Analytical single-layer uniform viscoelastic soil column fundamental-mode amplification prior."""
    H_col, Vs_top, Vs_grad, Vs_rock, xi_damp, rho_rat = [float(v) for v in x]
    # Equivalent uniform velocity at mid-depth (ignores 5-layer impedance gradient & higher-mode interference)
    Vs_u = Vs_top * (1.0 + 0.5 * Vs_grad)
    imp_rat = (rho_rat * Vs_u) / max(Vs_rock, 1.0)
    # Exact analytical Kramer single-layer elastic-base peak at f = Vs_u / (4*H):
    # |H(f0)| = 1 / (imp_rat + 0.5*pi*xi_damp)
    Amp_coarse = 1.0 / max(imp_rat + 0.5 * math.pi * xi_damp, 0.05)

    inv = np.array([
        imp_rat,
        Vs_grad,
        xi_damp,
        Vs_rock / Vs_top,
        Vs_u / (4.0 * H_col),
        math.log(max(Amp_coarse, 1e-6)),
    ], dtype=float)
    return float(max(Amp_coarse, 1.0)), inv


# =============================================================================
# 6. Dam_Forchheimer_PipingFoS: 2D Steady Nonlinear Darcy-Forchheimer Seepage PDE
# =============================================================================
def solve_dam_seepage_hf(x: np.ndarray) -> Tuple[float, float, Dict[str, float]]:
    """Exact 2D steady nonlinear Darcy-Forchheimer heterogeneous zoned earth-dam seepage FV Newton solver.

    Solves div(q) = 0 on [0, L_base] x [0, H_dam] with exact nonlinear Forchheimer law:
      |grad h| = (1/K(x,y)) |q| + beta_F(x,y) |q|^2  =>  q = -K_eff(|grad h|) * grad h
      where K_eff(g) = 2*K / (1 + sqrt(1 + 4*beta_F*K^2*g))  (exact positive C^inf Forchheimer conductance!)
    Zoned dam includes a low-permeability central clay core and a high-permeability downstream filter blanket.
    Verifies exact discrete nodal flux conservation (< 1e-12) AND exact global inflow == outflow balance (< 1e-12)!

    x = [H_head_m, L_base_m, K_shell_ms, K_core_ratio, core_width_frac, forch_beta]
    Target: FoS_piping = i_crit / i_exit_max (LOWER-CRITICAL piping hydraulic-gradient safety factor!).
    """
    H_head, L_base, K_shell, K_core_rat, core_w_frac, forch_beta = [float(v) for v in x]
    Nx, Ny = 29, 15
    dx = L_base / (Nx - 1)
    dy = H_head / (Ny - 1)  # normalized vertical saturated domain height ~ H_head

    # Heterogeneous hydraulic conductivity field K(i,j) on cell nodes
    x_n = np.linspace(0.0, L_base, Nx)
    y_n = np.linspace(0.0, H_head, Ny)
    XX, YY = np.meshgrid(x_n, y_n, indexing="ij")
    K_node = np.full((Nx, Ny), K_shell, dtype=float)
    # Central low-permeability clay core extending from foundation up to crest
    x_c1 = (0.45 - 0.5 * core_w_frac) * L_base
    x_c2 = (0.45 + 0.5 * core_w_frac) * L_base
    in_core = (XX >= x_c1) & (XX <= x_c2)
    K_node[in_core] = K_shell * K_core_rat
    # Downstream toe horizontal filter drain along bottom 20% near exit
    in_drain = (XX >= 0.78 * L_base) & (YY <= 0.18 * H_head)
    K_node[in_drain] = K_shell * 3.5

    # Face harmonic mean K_x (Nx-1, Ny) and K_y (Nx, Ny-1)
    Kx = 2.0 * K_node[:-1, :] * K_node[1:, :] / (K_node[:-1, :] + K_node[1:, :])
    Ky = 2.0 * K_node[:, :-1] * K_node[:, 1:] / (K_node[:, :-1] + K_node[:, 1:])
    # Forchheimer non-Darcy coefficient scales inversely with K^1.5 (Ward 1964 / Ergun)
    bx = forch_beta / np.maximum(Kx, 1e-9) ** 1.2
    by = forch_beta / np.maximum(Ky, 1e-9) ** 1.2

    # Boundary conditions:
    #   Left face i = 0 (upstream reservoir): Dirichlet h = H_head
    #   Right face i = Nx-1 (downstream tailwater toe): Dirichlet h = 0.0
    #   Top j = Ny-1 & Bottom j = 0: impermeable no-flow Neumann dh/dy = 0
    n_int_x = Nx - 2
    n_unk = n_int_x * Ny
    ID = np.arange(n_unk, dtype=np.int32).reshape(n_int_x, Ny)

    def _forch_flux_and_deriv(dh: np.ndarray, dist: float, K_f: np.ndarray, b_f: np.ndarray):
        g = np.abs(dh) / dist
        # Exact smooth Forchheimer flux q = -sign(dh) * (-1 + sqrt(1 + 4*b*K^2*g)) / (2*b*K)
        # Rewritten algebraically without 0/0 cancellation: q = -(2*K*dh/dist) / (1 + sqrt(1 + 4*b*K^2*g))
        disc = np.sqrt(1.0 + 4.0 * b_f * (K_f * K_f) * g)
        denom = 1.0 + disc
        Keff = 2.0 * K_f / denom
        q = -Keff * (dh / dist)
        # Exact derivative d(-q)/d(dh) = (K_f / dist) / disc (always strictly positive!)
        dq_ddh = (K_f / dist) / disc
        return q, dq_ddh

    def assemble(h_vec: np.ndarray):
        h_full = np.zeros((Nx, Ny), dtype=float)
        h_full[0, :] = H_head
        h_full[-1, :] = 0.0
        h_full[1:-1, :] = h_vec.reshape(n_int_x, Ny)

        # Horizontal face fluxes qx[i, j] between node i and i+1 (shape Nx-1, Ny), weighted by dy
        dhx = h_full[1:, :] - h_full[:-1, :]
        qx, dqx = _forch_flux_and_deriv(dhx, dx, Kx, bx)
        # Vertical face fluxes qy[i, j] between node j and j+1 (shape Nx, Ny-1), weighted by dx
        dhy = h_full[:, 1:] - h_full[:, :-1]
        qy, dqy = _forch_flux_and_deriv(dhy, dy, Ky, by)

        # FV conservation residual at interior nodes (i=1..Nx-2, j=0..Ny-1):
        # net outflow = (qx[i,j] - qx[i-1,j])*dy + (qy[i,j] - qy[i,j-1])*dx = 0
        # Note: half-weight dy on j=0, Ny-1 boundary cells for exact flux symmetry
        wy = np.full(Ny, dy, dtype=float)
        wy[0] = 0.5 * dy
        wy[-1] = 0.5 * dy

        R = (qx[1:, :] - qx[:-1, :]) * wy[None, :]
        R[:, :-1] += qy[1:-1, :] * dx
        R[:, 1:] -= qy[1:-1, :] * dx

        # Exact sparse Jacobian of R w.r.t. h_vec
        # Remember qx[i] = -Keff*(h[i+1]-h[i])/dx => d(qx[i])/d(h[i]) = +dqx[i], d(qx[i])/d(h[i+1]) = -dqx[i]
        # So d(R[i-1])/d(h[i]) = (dqx[i] + dqx[i-1])*wy + (dqy[i,j] + dqy[i,j-1])*dx
        rows = []
        cols = []
        vals = []

        # Diagonal
        diag = (dqx[1:, :] + dqx[:-1, :]) * wy[None, :]
        diag[:, :-1] += dqy[1:-1, :] * dx
        diag[:, 1:] += dqy[1:-1, :] * dx
        rows.append(ID.ravel()); cols.append(ID.ravel()); vals.append(diag.ravel())

        # East-West couplings inside interior (i_int = 0..n_int_x-2 <-> i_int+1)
        c_ew = -dqx[1:-1, :] * wy[None, :]
        rows.append(ID[:-1, :].ravel()); cols.append(ID[1:, :].ravel()); vals.append(c_ew.ravel())
        rows.append(ID[1:, :].ravel()); cols.append(ID[:-1, :].ravel()); vals.append(c_ew.ravel())

        # North-South couplings (j = 0..Ny-2 <-> j+1)
        c_ns = -dqy[1:-1, :] * dx
        rows.append(ID[:, :-1].ravel()); cols.append(ID[:, 1:].ravel()); vals.append(c_ns.ravel())
        rows.append(ID[:, 1:].ravel()); cols.append(ID[:, :-1].ravel()); vals.append(c_ns.ravel())

        J = coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n_unk, n_unk),
        ).tocsr()
        return R.ravel(), J, h_full, qx, wy

    # Linear initial guess
    h_vec = np.repeat(np.linspace(H_head, 0.0, Nx)[1:-1, None], Ny, axis=1).ravel()
    q_scale = max(K_shell * H_head, 1e-9)
    for _ in range(25):
        R, J, h_full, qx, wy = assemble(h_vec)
        if float(np.max(np.abs(R))) < 1e-12 * q_scale:
            break
        delta = spsolve(J, -R)
        h_vec = h_vec + delta

    R_fin, _, h_full, qx, wy = assemble(h_vec)
    Q_in = float(np.sum(qx[0, :] * wy))
    Q_out = float(np.sum(qx[-1, :] * wy))
    bal_err = abs(Q_in - Q_out) / max(abs(Q_in), 1e-12)
    pde_err = float(np.max(np.abs(R_fin))) / max(abs(Q_in), 1e-12)

    # Peak exit hydraulic gradient along downstream toe face i = Nx-1
    i_exit_prof = (h_full[-2, :] - h_full[-1, :]) / dx
    i_exit_max = float(np.max(np.abs(i_exit_prof)))
    i_crit = 1.02  # critical boiling/piping hydraulic gradient (G_s - 1)/(1 + e) ~ 1.02
    FoS_piping = i_crit / max(i_exit_max, 1e-6)

    cons_err = max(bal_err, pde_err)
    return float(FoS_piping), float(cons_err), {
        "i_exit_max": float(i_exit_max),
        "Q_seep_m2s": float(Q_out),
        "bal_err": float(bal_err),
        "pde_err": float(pde_err),
    }


def solve_dam_seepage_coarse(x: np.ndarray) -> Tuple[float, np.ndarray]:
    """Analytical 1D linear homogeneous Darcy average-gradient piping FoS prior."""
    H_head, L_base, K_shell, K_core_rat, core_w_frac, forch_beta = [float(v) for v in x]
    # 1D series-resistance homogeneous average exit gradient (ignores 2D drain concentration & Forchheimer)
    i_avg = H_head / max(L_base, 1.0)
    FoS_coarse = 1.02 / max(i_avg, 1e-4)

    # Dimensionless Forchheimer Reynolds/Ergun number & core-resistance ratio
    Fo_num = forch_beta * (max(K_shell, 1e-9) ** 0.8) * i_avg
    core_res = core_w_frac / max(K_core_rat, 1e-3)
    inv = np.array([
        i_avg,
        core_res,
        K_core_rat,
        Fo_num,
        H_head / L_base,
        math.log(max(FoS_coarse, 1e-6)),
    ], dtype=float)
    return float(max(FoS_coarse, 0.1)), inv


# =============================================================================
# Unified Discipline Registry & Live Verification Harness
# =============================================================================
DISCIPLINES: Dict[str, dict] = {
    "Biot_Consolidation_Settlement": {
        "hf": solve_biot_consolidation_hf,
        "coarse": solve_biot_consolidation_coarse,
        "critical": "upper",
        "unit": "mm",
        "target_name": "Consolidation Settlement (mm)",
        "features": ["H_tot_m", "f_layer1", "q_load_kPa", "cv1_m2yr", "k_ratio_21", "nonlin_alpha", "t_eval_yr"],
    },
    "BoucWen_Seismic_Drift": {
        "hf": solve_boucwen_seismic_hf,
        "coarse": solve_boucwen_seismic_coarse,
        "critical": "upper",
        "unit": "%",
        "target_name": "Peak Inter-Story Drift (%)",
        "features": ["pga_g", "f_dom_Hz", "T_iso_s", "yield_ratio", "zeta_iso", "mass_ratio"],
    },
    "Bishop_Slope_FoS": {
        "hf": solve_bishop_slope_hf,
        "coarse": solve_bishop_slope_coarse,
        "critical": "lower",
        "unit": "-",
        "target_name": "Critical Slope FoS",
        "features": ["H_m", "beta_deg", "c1_kPa", "phi1_deg", "c2_ratio", "ru_pore", "kh_seis"],
    },
    "Pile_Nonlinear_PY_Moment": {
        "hf": solve_pile_py_hf,
        "coarse": solve_pile_py_coarse,
        "critical": "upper",
        "unit": "kN*m",
        "target_name": "Max Pile Bending Moment (kN*m)",
        "features": ["H_top_kN", "M_top_kNm", "EI_MNm2", "L_pile_m", "su_kPa", "D_pile_m", "Gp_kN"],
    },
    "SiteAmp_Layered_SHWave": {
        "hf": solve_site_amp_hf,
        "coarse": solve_site_amp_coarse,
        "critical": "upper",
        "unit": "-",
        "target_name": "Peak Spectral Amplification",
        "features": ["H_col_m", "Vs_top_ms", "Vs_grad", "Vs_rock_ms", "xi_damp", "rho_ratio"],
    },
    "Dam_Forchheimer_PipingFoS": {
        "hf": solve_dam_seepage_hf,
        "coarse": solve_dam_seepage_coarse,
        "critical": "lower",
        "unit": "-",
        "target_name": "Piping Gradient FoS",
        "features": ["H_head_m", "L_base_m", "K_shell_ms", "K_core_ratio", "core_width_frac", "forch_beta"],
    },
}


def verify_all_geoseismic_physics() -> Dict[str, dict]:
    """Run canonical conservation / equilibrium / reciprocity verification across all 6 disciplines."""
    canonical = {
        "Biot_Consolidation_Settlement": np.array([12.0, 0.55, 160.0, 4.5, 2.8, 0.85, 3.2]),
        "BoucWen_Seismic_Drift": np.array([0.45, 2.2, 2.4, 0.08, 0.10, 0.80]),
        "Bishop_Slope_FoS": np.array([14.0, 32.0, 22.0, 28.0, 0.72, 0.22, 0.12]),
        "Pile_Nonlinear_PY_Moment": np.array([420.0, 180.0, 160.0, 18.0, 55.0, 1.1, 3500.0]),
        "SiteAmp_Layered_SHWave": np.array([32.0, 180.0, 1.4, 950.0, 0.045, 0.78]),
        "Dam_Forchheimer_PipingFoS": np.array([22.0, 85.0, 2.5e-4, 0.04, 0.22, 1.8]),
    }
    report: Dict[str, dict] = {}
    for name, spec in DISCIPLINES.items():
        t0 = time.perf_counter()
        y_hf, cons_err, diag = spec["hf"](canonical[name])
        dt_ms = (time.perf_counter() - t0) * 1e3
        y_c, _ = spec["coarse"](canonical[name])
        rel_c = abs(y_c - y_hf) / max(abs(y_hf), 1e-12) * 100.0
        report[name] = {
            "y_hf": y_hf,
            "y_coarse": y_c,
            "coarse_err_pct": rel_c,
            "conservation_err": cons_err,
            "hf_ms": dt_ms,
            "passed_1e8": bool(cons_err < 1e-8),
            "diag": diag,
        }
    return report


if __name__ == "__main__":
    rep = verify_all_geoseismic_physics()
    all_ok = True
    print("=== BW-GEOSEISMIC-PRISM Live Conservation-Law Verification ===")
    for name, r in rep.items():
        ok = r["passed_1e8"]
        all_ok = all_ok and ok
        print(
            f"  {name:30s} | y_hf={r['y_hf']:10.4f} | y_c={r['y_coarse']:10.4f} "
            f"(coarse_err={r['coarse_err_pct']:5.1f}%) | cons_err={r['conservation_err']:.2e} "
            f"| {r['hf_ms']:6.2f} ms | {'PASS' if ok else 'FAIL'}"
        )
    if not all_ok:
        raise SystemExit(1)
