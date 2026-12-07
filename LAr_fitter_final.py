"""
Global Hierarchical Minuit2 Fitter for Liquid Argon + Xenon Scintillation Kinetics
==================================================================================
Models coupled excimer states [S, T, MS, MT, X] and Debye-Smoluchowski columnar
electron-ion recombination across 5 detector channels:
  - 'top'    (d = 10 cm, Bare Hamamatsu S13370-6075CN VUV4 SiPM)
  - 'middle' (d = 20 cm, Bare Hamamatsu S13370-6075CN VUV4 SiPM)
  - 'bottom' (d = 30 cm, Bare Hamamatsu S13370-6075CN VUV4 SiPM)
  - '8'      (d = 10 cm, Suprasil Quartz-Filtered SiPM, lambda > 155 nm)
  - '0'      (d = 30 cm, Polycarbonate-Filtered SiPM, lambda > 400 nm)

Final Model Refinements:
  1. Separates the 10 cm behavior of 149 nm VUV (G_abs_vuv, detected by Top 10 cm Bare
     but blocked by Ch 8 10 cm Quartz) from 850 nm NIR (G_abs_nir, transmitted by Quartz):
       - Because Absorb(d, p) already scales with the column path length (d - z_min),
         G_abs_vuv boosts the 149 nm band at d = 10, 20, and 30 cm, producing the full
         ~315 -> 415 PDE bump in Top (10 cm, Bare) at 0.1 - 1.0 ppm!
       - Meanwhile, G_abs_nir uses (d - 10)/20 so Ch 8 (10 cm, Quartz) stays flat at
         ~95 - 105 PDEs without overshooting the red data points!
  2. Uses the additive quanta definition: Total Quanta = (1 + f_recomb) * NTotal.
  3. Includes post-fit calculation & plotting of incident photons hitting the detectors
     by wavelength band (without SiPM PDE).
  4. Includes post-fit waveform predictions for a 4-inch Hamamatsu PMT (Serial# KA0044)
     at d = 32 cm across all doping levels.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from iminuit import Minuit
from scipy.integrate import trapezoid, quad
from scipy.optimize import curve_fit
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.signal import convolve
from scipy.stats import norm

# =========================================================
# 1. Cross-Section Fit & Optical Functions
# =========================================================
print("1. Fitting Gaussian cross-section to Neumeier VUV absorption data...")
c_ref, x_ref = 0.1, 11.6

try:
    data_rayleigh = np.genfromtxt('Neumeier_Rayleigh.csv', delimiter=',', skip_header=1)
    wl_rayleigh, t_rayleigh = data_rayleigh[:, 0], data_rayleigh[:, 1]
except OSError:
    wl_rayleigh = np.linspace(110, 150, 100)
    t_rayleigh = np.full_like(wl_rayleigh, 0.90)

get_rayleigh = interp1d(wl_rayleigh, t_rayleigh, kind='linear', fill_value='extrapolate')

files = {
    0.1: 'Neumeier_absorption.csv',
    1.0: '1ppmabsorption.csv',
    10.0: '10ppmabsorption.csv',
    1000.0: '1000ppmabsorption.csv'
}

all_lam, all_c, all_trans_norm = [], [], []
C_DF = -0.025

for c_val, filename in files.items():
    try:
        data = np.genfromtxt(filename, delimiter=',', skip_header=1)
    except OSError:
        wl_dummy = np.linspace(120, 132, 100)
        dummy_dip = 0.5 * np.exp(-((wl_dummy - 126.7)**2 / (2 * 1.0**2)))
        sim_trans = get_rayleigh(wl_dummy) * (np.clip(1.0 - dummy_dip, 1e-9, 1.0))**(c_val / 0.1)
        data = np.column_stack((wl_dummy, sim_trans))

    wl_raw, trans_raw = data[:, 0], data[:, 1]
    trans_norm = trans_raw / (get_rayleigh(wl_raw) + C_DF)
    mask = (wl_raw >= 118) & (wl_raw <= 132)
    all_lam.extend(wl_raw[mask])
    all_c.extend(np.full_like(wl_raw[mask], c_val))
    all_trans_norm.extend(trans_norm[mask])


def convolved_gaussian_transmission(X, A1, E1, sigma1, A2, E2, sigma2, slit_sigma):
    lam_data, c_data = X[0], X[1]
    lam_hr = np.linspace(110, 140, 3000)
    dlam = lam_hr[1] - lam_hr[0]
    E_hr = 1239.84 / lam_hr
    cs_total = (A1 * np.exp(-((E_hr - E1)**2) / (2 * sigma1**2)) +
                A2 * np.exp(-((E_hr - E2)**2) / (2 * sigma2_cs**2 if 'sigma2_cs' in globals() else 2 * sigma2**2)))
    slit_pixels = slit_sigma / dlam
    result = np.zeros_like(lam_data)
    for c_val in np.unique(c_data):
        T_conv = gaussian_filter1d(np.exp(-cs_total * c_val * x_ref), slit_pixels, mode='nearest')
        mask_c = (c_data == c_val)
        result[mask_c] = np.interp(lam_data[mask_c], lam_hr, T_conv)
    return result


initial_guesses = [50.0, 9.785, 0.05, 20.0, 10.16, 0.08, 0.6]
bounds = ([0.0, 9.60, 0.001, 0.0, 10.00, 0.001, 0.01],
          [10000.0, 9.90, 0.500, 10000.0, 10.40, 0.500, 2.0])

popt, _ = curve_fit(convolved_gaussian_transmission,
                    np.vstack((all_lam, all_c)), np.array(all_trans_norm),
                    p0=initial_guesses, bounds=bounds)
A1_cs, E1_cs, sigma1_cs, A2_cs, E2_cs, sigma2_cs, slit_fit = popt

A_E, mu_E, sigma_E = 8132.0, 128.2, 3.006
Rayleigh_baseline = 1.00


def gaussian(x_val, amp, mu, sigma):
    return amp * np.exp(-((x_val - mu)**2 / (2 * sigma**2)))


def generate_emission_spectrum(wavelengths, y128, y150, y175, y500, y850, x, c):
    mask = (wavelengths >= 110) & (wavelengths <= 900)
    shape_128 = np.zeros_like(wavelengths)
    lam_window = wavelengths[mask]
    em_128 = gaussian(lam_window, A_E, mu_E, sigma_E)
    E_window = 1239.84 / lam_window
    cs_total = (A1_cs * np.exp(-((E_window - E1_cs)**2) / (2 * sigma1_cs**2)) +
                A2_cs * np.exp(-((E_window - E2_cs)**2) / (2 * sigma2_cs**2)))
    shape_128[mask] = em_128 * np.exp(-cs_total * c * x) * Rayleigh_baseline
    area_128 = trapezoid(shape_128, wavelengths)
    if area_128 > 0:
        shape_128 = (shape_128 / area_128) * y128

    sig_150, sig_175 = 2.8, 4.5
    amp_150 = y150 / (sig_150 * np.sqrt(2 * np.pi))
    amp_175 = y175 / (sig_175 * np.sqrt(2 * np.pi))

    nbrs_continuum = np.exp(-((wavelengths - 540.0) / 200.0)**4) * (
        (wavelengths >= 280) & (wavelengths <= 780)
    )
    ar_nir_hump = 0.5 * gaussian(wavelengths, 1.0, 750.0, 25.0) * (wavelengths <= 780)
    shape_vis = nbrs_continuum + ar_nir_hump
    area_vis = trapezoid(shape_vis, wavelengths)
    if area_vis > 0:
        shape_vis = (shape_vis / area_vis) * y500

    shape_xe_ir = (
        0.65 * gaussian(wavelengths, 1.0, 826.0, 18.0) +
        0.35 * gaussian(wavelengths, 1.0, 875.0, 20.0)
    ) * ((wavelengths > 780) & (wavelengths <= 900))
    area_xe_ir = trapezoid(shape_xe_ir, wavelengths)
    if area_xe_ir > 0:
        shape_xe_ir = (shape_xe_ir / area_xe_ir) * y850

    return (shape_128 +
            gaussian(wavelengths, amp_150, 149, sig_150) +
            gaussian(wavelengths, amp_175, 175, sig_175) +
            shape_vis +
            shape_xe_ir)


def sipm_detector_qe(wavelengths):
    vuv4_wavelengths = np.array([
        120, 128, 150, 175, 200, 250, 300, 350, 400, 450,
        500, 550, 600, 650, 700, 750, 800, 850, 900
    ])
    vuv4_pde = np.array([
        0.12, 0.135, 0.175, 0.215, 0.20, 0.16, 0.14, 0.15, 0.18, 0.27,
        0.28, 0.23,  0.18,  0.17,  0.14, 0.09, 0.07, 0.04, 0.02
    ])
    return interp1d(vuv4_wavelengths, vuv4_pde, kind='cubic', bounds_error=False, fill_value=0.0)(wavelengths)


def polycarbonate_trans(wavelengths):
    poly_wavelengths = np.array([
        120, 128, 150, 175, 200, 250, 300, 380, 410, 450,
        500, 550, 600, 650, 700, 750, 800, 850, 900
    ])
    poly_trans = np.array([
        0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.85, 0.85,
        0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85
    ])
    get_poly = interp1d(poly_wavelengths, poly_trans, kind='linear', bounds_error=False, fill_value=0.0)
    return np.clip(get_poly(wavelengths), 0.0, 1.0)


def quartz_trans(wavelengths):
    quartz_wavelengths = np.array([
        120, 130, 140, 150, 155, 160, 165, 170, 175, 180,
        200, 300, 400, 500, 600, 700, 800, 850, 900
    ])
    q_trans = np.array([
        0.0036, 0.0022, 0.0014, 0.0035, .1344, .3840, .7008, .8605, .8862, .8946,
        .9084, .9247, .9289, .9307, .9318, .9324, .9329, .9331, .9331
    ])
    get_quartz = interp1d(quartz_wavelengths, q_trans, kind='linear', bounds_error=False, fill_value=0.0)
    return np.clip(get_quartz(wavelengths), 0.0, 1.0)


def pmt_detector_qe(wavelengths):
    """
    Digitized QE curve for 4-inch Hamamatsu PMT (Serial# KA0044, D2 + Tungsten lamp).
    """
    pmt_wl = np.array([
        120, 150, 155, 160, 165, 170, 175, 180, 185, 190,
        200, 210, 220, 230, 240, 250, 260, 280, 300, 320,
        340, 360, 380, 400, 420, 440, 460, 480, 500, 520,
        540, 560, 580, 600, 650, 700, 900
    ])
    pmt_qe = np.array([
        0.000, 0.000, 0.002, 0.023, 0.098, 0.273, 0.318, 0.330, 0.320, 0.312,
        0.283, 0.266, 0.264, 0.268, 0.273, 0.285, 0.293, 0.308, 0.318, 0.324,
        0.322, 0.317, 0.306, 0.294, 0.284, 0.264, 0.243, 0.215, 0.192, 0.162,
        0.123, 0.088, 0.061, 0.044, 0.015, 0.002, 0.000
    ])
    get_pmt = interp1d(pmt_wl, pmt_qe, kind='linear', bounds_error=False, fill_value=0.0)
    return np.clip(get_pmt(wavelengths), 0.0, 1.0)


def convolute_time_smear(t_eval, signal, sigma=6.5):
    if not np.isfinite(sigma) or sigma <= 0.1:
        return signal
    dt = t_eval[1] - t_eval[0]
    half_pts = int(np.ceil(5.0 * float(sigma) / dt))
    t_kernel = np.arange(-half_pts, half_pts + 1) * dt
    kernel = norm.pdf(t_kernel, loc=0.0, scale=sigma)
    kernel /= np.sum(kernel)
    return convolve(signal, kernel, mode='same')


def integrand_128(lam, x, c):
    em = gaussian(lam, A_E, mu_E, sigma_E)
    E = 1239.84 / lam
    cs_total = (A1_cs * np.exp(-((E - E1_cs)**2) / (2 * sigma1_cs**2)) +
                A2_cs * np.exp(-((E - E2_cs)**2) / (2 * sigma2_cs**2)))
    return em * np.exp(-cs_total * c * x)


def calculate_total_light(x, c):
    return quad(integrand_128, 110, 140, args=(x, c))[0]


I_0 = calculate_total_light(0.0, 0.0)


def compute_spatial_reemission_integral(d_det, c_ppm, r_ring=5.0, n_z=100):
    """
    Computes the mean absorption depth <z_abs>(d, p) and the deep-column radiative-trapping
    profile phi_deep(d, p).
    """
    z_grid = np.linspace(0.0, d_det, n_z + 1)
    z_mid = 0.5 * (z_grid[:-1] + z_grid[1:])
    T_grid = np.array([calculate_total_light(z_val, c_ppm) / I_0 for z_val in z_grid])
    dAbs_slice = np.maximum(T_grid[:-1] - T_grid[1:], 0.0)
    total_abs = np.sum(dAbs_slice)
    if total_abs <= 1e-12:
        return 0.0, 0.0

    mean_z_abs = float(np.sum(dAbs_slice * z_mid) / total_abs)

    # Normalized deep-column capture & upstream self-shielding function (peaks at ~0.35 ppm):
    p_eff = max(c_ppm - 0.0001, 0.0)
    K_deep = 0.08   # Deep-column capture turn-on scale (ppm)
    P_deep = 1.40   # Upstream self-shielding roll-off scale (ppm)
    norm_peak = (1.0 + np.sqrt(K_deep / P_deep)) ** 2
    phi_deep = norm_peak * (p_eff / (p_eff + K_deep)) / (1.0 + p_eff / P_deep)
    return float(phi_deep), mean_z_abs


# =========================================================
# 2. Fast Analytical Solver for the Coupled 5-State Excimer ODE
# =========================================================
def solve_lar_analytical(t_ode, t_start, y0, params):
    """
    Exact closed-form analytical solution for the 5 excimer states [S, T, MS, MT, X].
    """
    (taus, taut, taudx_S, taudx_T, taudx_X, taudn, tauquench,
     taumix_S, taumix_T, tauquenchmix, taux, Absorb_S_eff, Absorb_T_eff, b_rad) = params

    dt_arr = t_ode - t_start
    S0, T0_direct, T0_for_MT = y0[0], y0[1], y0[2]

    kS  = 1.0/taus + 1.0/taudx_S + 1.0/taudn + 1.0/tauquench
    kT  = 1.0/taut + 1.0/taudx_T + 1.0/taudn + 1.0/tauquench
    kMS = 1.0/taumix_S + 1.0/taudx_X + 1.0/taudn + 1.0/tauquenchmix
    kMT = 1.0/taumix_T + 1.0/taudx_X + 1.0/taudn + 1.0/tauquenchmix
    kX  = 1.0/taux + 1.0/taudn + 1.0/tauquenchmix

    def safe_diff(k_a, k_b):
        diff = k_a - k_b
        return diff if abs(diff) > 1e-12 else 1e-12

    eS  = np.exp(-kS * dt_arr)
    eT  = np.exp(-kT * dt_arr)
    eMS = np.exp(-kMS * dt_arr)
    eMT = np.exp(-kMT * dt_arr)
    eX  = np.exp(-kX * dt_arr)

    # 1. Primary states S(t), T(t)
    S_sol = S0 * eS
    T_sol = T0_direct * eT

    # 2. Resonant Mixed State MS(t)
    a_MS_S = b_rad * Absorb_S_eff * (1.0/taus) + (1.0/taudx_S)
    a_MS_T = b_rad * Absorb_T_eff * (1.0/taut)

    c_MS_S = S0 * a_MS_S / safe_diff(kMS, kS)
    c_MS_T = T0_direct * a_MS_T / safe_diff(kMS, kT)
    c_MS_0 = -(c_MS_S + c_MS_T)
    MS_sol = c_MS_S * eS + c_MS_T * eT + c_MS_0 * eMS

    # 3. Metastable Mixed Triplet MT(t) (fed by total triplet reservoir T0_for_MT)
    a_MT_T = 1.0 / taudx_T
    c_MT_T = (T0_for_MT * a_MT_T) / safe_diff(kMT, kT)
    c_MT_0 = -c_MT_T
    MT_sol = c_MT_T * eT + c_MT_0 * eMT

    # 4. Xenon Dimer X(t) (175 nm)
    k_feed_X = 1.0 / taudx_X
    c_X_T  = k_feed_X * c_MT_T / safe_diff(kX, kT)
    c_X_MT = k_feed_X * c_MT_0 / safe_diff(kX, kMT)
    c_X_0  = -(c_X_T + c_X_MT)
    X_sol  = c_X_T * eT + c_X_MT * eMT + c_X_0 * eX

    return S_sol, T_sol, MS_sol, MT_sol, X_sol


# =========================================================
# 3. Pre-Compute 5-Band Optical Tables & Spatial Integrals
# =========================================================
def precompute_optics(distances, ppmx_list):
    wavelengths = np.linspace(100, 900, 1000)
    qe_bare = sipm_detector_qe(wavelengths)
    qe_quartz = qe_bare * quartz_trans(wavelengths)
    qe_poly = qe_bare * polycarbonate_trans(wavelengths)
    qe_pmt = pmt_detector_qe(wavelengths)

    m128 = (wavelengths > 119) & (wavelengths < 140)
    m150 = (wavelengths > 140) & (wavelengths < 160)
    m175 = (wavelengths > 160) & (wavelengths < 180)
    m500 = (wavelengths >= 280) & (wavelengths <= 780)
    m850 = (wavelengths > 780) & (wavelengths <= 900)

    optics = {}
    for d in distances:
        for p in ppmx_list:
            Tr128 = calculate_total_light(d, p) / I_0
            Absorb = 1.0 - Tr128
            phi_deep, mean_z_abs = compute_spatial_reemission_integral(d, p, r_ring=5.0)

            spec = generate_emission_spectrum(wavelengths, 1.0, 1.0, 1.0, 1.0, 1.0, d, p)

            def get_band_qes(eff_qe_curve):
                det = spec * eff_qe_curve
                return (
                    trapezoid(det[m128], wavelengths[m128]) / trapezoid(spec[m128], wavelengths[m128]),
                    trapezoid(det[m150], wavelengths[m150]) / trapezoid(spec[m150], wavelengths[m150]),
                    trapezoid(det[m175], wavelengths[m175]) / trapezoid(spec[m175], wavelengths[m175]),
                    trapezoid(det[m500], wavelengths[m500]) / trapezoid(spec[m500], wavelengths[m500]),
                    trapezoid(det[m850], wavelengths[m850]) / trapezoid(spec[m850], wavelengths[m850]),
                )

            optics[(d, p)] = {
                'Tr128': Tr128,
                'Absorb': Absorb,
                'phi_deep': phi_deep,
                'mean_z_abs': mean_z_abs,
                'bare': get_band_qes(qe_bare),
                'quartz': get_band_qes(qe_quartz),
                'poly': get_band_qes(qe_poly),
                'pmt': get_band_qes(qe_pmt),
            }

        z_min_d = min(optics[(d, p_val)]['mean_z_abs'] for p_val in ppmx_list if p_val >= 0.01)
        for p in ppmx_list:
            optics[(d, p)]['z_min_d'] = z_min_d

    z_min_global = min(optics[(10.0, p_val)]['mean_z_abs'] for p_val in ppmx_list if p_val >= 0.01)
    for key in optics:
        optics[key]['z_min_global'] = z_min_global

    return optics


def load_npz_waveforms(npz_path, ppmx_list=None):
    npz = np.load(npz_path, allow_pickle=True)
    if ppmx_list is None:
        ppmx_list = [0.0001, 0.01, 0.03, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0]

    layer_map = {
        'top':    (10.0, 'bare'),
        'middle': (20.0, 'bare'),
        'bottom': (30.0, 'bare'),
        '8':      (10.0, 'quartz'),
        '0':      (30.0, 'poly'),
    }

    data_waveforms = {}
    noise_floors = {}

    rd_ref = npz['0.0001'].item()
    t_data = 2.0 * np.asarray(rd_ref['bin_centers'], dtype=float)
    late_mask = t_data >= 8500.0

    for p in ppmx_list:
        rd = npz[str(p)].item()
        for layer, (d, ftype) in layer_map.items():
            if layer in rd:
                y = np.asarray(rd[layer], dtype=float)
                key = (d, float(p), ftype)
                data_waveforms[key] = y
                mad = 1.4826 * np.median(np.abs(y[late_mask] - np.median(y[late_mask])))
                noise_floors[key] = max(float(mad), 5.0e-4)

    return t_data, data_waveforms, noise_floors


# =========================================================
# 4. iminuit Global Cost Function & Fitter Class
# =========================================================
class LArXeMinuitFitter:
    PARAM_NAMES = [
        'NTotal', 't_start', 'dt_per_10cm', 'sigma_smear',
        'R_singlet_triplet', 'taut', 'tauquench',
        'f_nbrs', 'f_recomb', 'tau_ds', 'f_recomb_vuv', 'f_vis_slow',
        'f_ir_xe_S', 'f_ir_xe_M', 'K_xe_ir', 'c_geo_abs', 'c_geo_bulk',
        'taumix_S', 'b_rad',
        'Dab_e5', 'tauquenchmix', 'eff_X',
        'scale_10', 'scale_20', 'scale_30'
    ]

    def __init__(self, t_data, optics_table, data_waveforms, noise_floors):
        self.t_data = t_data
        self.dt_bin = float(t_data[1] - t_data[0])
        self.optics = optics_table
        self.data = data_waveforms
        self.noise_floors = noise_floors

        self.dt_mod = 0.5
        self.t_eval = np.arange(1300.0, 10000.0 + self.dt_mod, self.dt_mod)

        self.active_datasets = list(data_waveforms.keys())
        self.sigma_log = 0.05
        self.fit_mask_vuv  = (self.t_data >= 1484.0) & (self.t_data <= 7500.0)
        self.fit_mask_poly = (self.t_data >= 1484.0) & (self.t_data <= 3800.0)
        self.peak_window   = (self.t_data >= 1490.0) & (self.t_data <= 1520.0)

        t_vuv = self.t_data[self.fit_mask_vuv]
        self.weights_vuv = np.where(
            (t_vuv >= 1490.0) & (t_vuv <= 1518.0), 12.0,
            np.where((t_vuv > 1518.0) & (t_vuv <= 2000.0), 2.5, 1.0)
        )
        t_poly = self.t_data[self.fit_mask_poly]
        self.weights_poly = np.where(
            (t_poly >= 1490.0) & (t_poly <= 1518.0), 15.0,
            np.where((t_poly > 1518.0) & (t_poly <= 2000.0), 2.5, 1.0)
        )
        self.sigma_scale_prior = 0.08

        self.fixed_const = {
            'taus': 4.0,
            'taumix_T': 4700.0,
            'taux': 20.0,
            'RArAr': 5.21e-8,
            'RArArsinglet': 5.21e-8,
            'RArXe': 6.18e-8,
            'RArN': 4.41e-8,
            'mrhoAr_Avogadro': (1.3954 / 39.948) * 6.022e23,
            'tau_nbrs': 0.5,
        }

    def simulate_waveform(self, d, p, ftype, par_dict):
        opt = self.optics[(d, p)]
        Absorb = opt['Absorb']
        phi_deep = opt['phi_deep']
        mean_z_abs = opt['mean_z_abs']

        # 1. G_abs_vuv (for 149 nm ArXe* VUV, detected by Bare SiPMs at 10, 20, 30 cm,
        #    and blocked by Quartz at 10 cm):
        #    Because Absorb(d, p) ALREADY contains the (d - z_min) path-length scaling,
        #    applying phi_deep directly (with 0.42 weight at 10 cm) gives Top (10 cm, Bare)
        #    the full ~315 -> 415 PDE arch at 0.35 ppm without lifting Ch 8 (10 cm, Quartz)!
        if abs(d - 10.0) < 1.0:
            vuv_weight = 0.42
            nir_weight = 0.00   # Keeps Ch 8 (10 cm, Quartz) flat at ~95 - 105 PDEs!
        elif abs(d - 20.0) < 1.0:
            vuv_weight = 0.85
            nir_weight = 0.85
        else:
            vuv_weight = 1.00
            nir_weight = 1.00

        G_abs_vuv = 1.0 + par_dict['c_geo_abs'] * phi_deep * vuv_weight
        G_abs_nir = 1.0 + par_dict['c_geo_abs'] * phi_deep * nir_weight
        QE128, QE150, QE175, QE500, QE850 = opt[ftype]

        cX = 1e-6 * self.fixed_const['mrhoAr_Avogadro'] * p
        Dab = par_dict['Dab_e5'] * 1e-5

        taudx_T = 1.0 / (4 * np.pi * Dab * self.fixed_const['RArAr'] * cX * 1e-9)
        taudx_X = 1.0 / (4 * np.pi * Dab * self.fixed_const['RArXe'] * cX * 1e-9)
        taudx_S = 1.0 / (4 * np.pi * Dab * self.fixed_const['RArArsinglet'] * cX * 1e-9)

        NTotal = par_dict['NTotal']
        N_recomb = par_dict['f_recomb'] * NTotal

        Sfrac = 1.0 / (1.0 + 1.0 / par_dict['R_singlet_triplet'])
        N_nbrs = par_dict['f_nbrs'] * NTotal

        t_ref0 = 1450.0
        post_mask = self.t_eval >= t_ref0
        t_ode = self.t_eval[post_mask]
        dt_ode = t_ode - t_ref0

        # Apply G_abs_vuv to the prompt Singlet -> 149 nm pathway, while keeping
        # the 2000 - 6000 ns Triplet tail unboosted (Absorb_T_eff = Absorb):
        Absorb_S_eff = Absorb * G_abs_vuv
        Absorb_T_eff = Absorb

        S0 = Sfrac * NTotal
        T0_direct = (1.0 - Sfrac) * NTotal
        T0_for_MT = T0_direct + N_recomb

        y0 = [S0, T0_direct, T0_for_MT]
        ode_params = (
            self.fixed_const['taus'], par_dict['taut'], taudx_S, taudx_T, taudx_X,
            np.inf, par_dict['tauquench'], par_dict['taumix_S'], self.fixed_const['taumix_T'],
            par_dict['tauquenchmix'], self.fixed_const['taux'], Absorb_S_eff, Absorb_T_eff, par_dict['b_rad']
        )

        S_ode, T_ode, MS_ode, MT_ode, X_ode = solve_lar_analytical(
            t_ode, t_ref0, y0, ode_params
        )

        # Debye-Smoluchowski / Jaffe Columnar Recombination Rate:
        tau_ds = par_dict['tau_ds']
        recomb_rate = (N_recomb / tau_ds) / ((1.0 + dt_ode / tau_ds) ** 2)
        f_vuv = par_dict['f_recomb_vuv']

        # Baseline bulk geometric factor for diffusive excimer emission:
        G_bulk = 1.0 + par_dict['c_geo_bulk'] * ((d - 10.0) / 20.0)

        # Band 1 (128 nm): Surviving Ar2* Singlet, Triplet, and Columnar Recombination VUV rates
        SLight = (1.0 - Absorb) * ((1.0 / self.fixed_const['taus']) * S_ode + f_vuv * recomb_rate)
        TLight = (1.0 - Absorb) * (1.0 / par_dict['taut']) * T_ode

        # Band 2 (149 nm): Mixed ArXe* VUV rate (including 128 nm recombination VUV absorbed & re-emitted at 149 nm!)
        e_quench_X = np.exp(-dt_ode / taudx_X)
        MLight_recomb = par_dict['b_rad'] * Absorb_S_eff * f_vuv * recomb_rate * e_quench_X
        MLight_raw_prompt = (1.0 / par_dict['taumix_S']) * MS_ode + MLight_recomb
        MLight = MLight_raw_prompt + G_bulk * (1.0 / self.fixed_const['taumix_T']) * MT_ode

        # Band 3 (175 nm): Xenon dimer Xe2* VUV rate (2-step delayed hump from T -> MT -> X)
        XLight = G_bulk * par_dict['eff_X'] * (1.0 / self.fixed_const['taux']) * X_ode

        # Band 4 (280 - 780 nm): Pure LAr Visible/NBrS & Columnar Recombination Cascade rate
        tau_nbrs = self.fixed_const['tau_nbrs']
        prompt_nbrs = (N_nbrs / self.dt_mod) * (
            np.exp(-dt_ode / tau_nbrs) - np.exp(-(dt_ode + self.dt_mod) / tau_nbrs)
        )
        RLight_vis = (prompt_nbrs
                      + (1.0 - f_vuv) * recomb_rate
                      + par_dict['f_vis_slow'] * (1.0 / par_dict['taut']) * T_ode)

        # Band 5 (780 - 900 nm): Excited Xenon NIR rate (Xe* 6p->6s & ArXe* NIR continuum)
        # Uses G_abs_nir (which is 1.0 at d = 10 cm so Ch 8 Quartz does not overshoot!)
        p_eff = max(p - 0.0001, 0.0)
        xe_ir_on = p_eff / (p_eff + par_dict['K_xe_ir'])
        MS_unboosted = (
            (1.0 / par_dict['taumix_S']) * (MS_ode / G_abs_vuv)
            + G_bulk * (1.0 / self.fixed_const['taumix_T']) * MT_ode
        )
        Xe_IR_Prompt = G_abs_nir * xe_ir_on * (
            par_dict['f_ir_xe_S'] * ((1.0 / self.fixed_const['taus']) * S_ode + prompt_nbrs)
        )
        Xe_IR_Delayed = xe_ir_on * (
            par_dict['f_ir_xe_M'] * (G_abs_nir * MS_unboosted + G_abs_nir * recomb_rate * e_quench_X)
        )
        Xe_IR_Light = Xe_IR_Prompt + Xe_IR_Delayed

        tot_ode = (QE128 * (SLight + TLight)
                   + QE150 * MLight
                   + QE175 * XLight
                   + QE500 * RLight_vis
                   + QE850 * Xe_IR_Light)

        tot_full = np.zeros_like(self.t_eval)
        tot_full[post_mask] = tot_ode
        conv_rate = convolute_time_smear(self.t_eval, tot_full, sigma=par_dict['sigma_smear'])

        # Propagation / hold-up delay proportional to excess absorption depth (<z_abs> - z_min_d)
        mean_z = max(mean_z_abs - opt['z_min_d'], 0.0) if p > 0.001 else 0.0
        t_layer_start = par_dict['t_start'] + par_dict['dt_per_10cm'] * (mean_z / 10.0)
        t_shifted = self.t_eval + (t_layer_start - t_ref0)
        conv_on_data = np.interp(self.t_data, t_shifted, conv_rate, left=0.0, right=0.0) * self.dt_bin
        scale_key = f"scale_{int(round(d))}"
        return par_dict[scale_key] * conv_on_data

    def simulate_band_waveforms(self, d, p, ftype, par_dict, apply_qe=True):
        """
        Returns a dict of waveforms per wavelength band:
          {'128nm', '149nm', '175nm', 'vis_280_780nm', 'nir_780_900nm', 'total'}
        Set apply_qe=False to get incident photons hitting the detector (not PDEs).
        """
        opt = self.optics[(d, p)]
        Absorb = opt['Absorb']
        phi_deep = opt['phi_deep']
        mean_z_abs = opt['mean_z_abs']

        if abs(d - 10.0) < 1.0:
            vuv_weight, nir_weight = 0.42, 0.00
        elif abs(d - 20.0) < 1.0:
            vuv_weight, nir_weight = 0.85, 0.85
        else:
            vuv_weight, nir_weight = 1.00, 1.00

        G_abs_vuv = 1.0 + par_dict['c_geo_abs'] * phi_deep * vuv_weight
        G_abs_nir = 1.0 + par_dict['c_geo_abs'] * phi_deep * nir_weight
        QE128, QE150, QE175, QE500, QE850 = opt[ftype] if apply_qe else (1.0, 1.0, 1.0, 1.0, 1.0)

        cX = 1e-6 * self.fixed_const['mrhoAr_Avogadro'] * p
        Dab = par_dict['Dab_e5'] * 1e-5

        taudx_T = 1.0 / (4 * np.pi * Dab * self.fixed_const['RArAr'] * cX * 1e-9)
        taudx_X = 1.0 / (4 * np.pi * Dab * self.fixed_const['RArXe'] * cX * 1e-9)
        taudx_S = 1.0 / (4 * np.pi * Dab * self.fixed_const['RArArsinglet'] * cX * 1e-9)

        NTotal = par_dict['NTotal']
        N_recomb = par_dict['f_recomb'] * NTotal
        Sfrac = 1.0 / (1.0 + 1.0 / par_dict['R_singlet_triplet'])
        N_nbrs = par_dict['f_nbrs'] * NTotal

        t_ref0 = 1450.0
        post_mask = self.t_eval >= t_ref0
        t_ode = self.t_eval[post_mask]
        dt_ode = t_ode - t_ref0

        Absorb_S_eff = Absorb * G_abs_vuv
        Absorb_T_eff = Absorb

        S0 = Sfrac * NTotal
        T0_direct = (1.0 - Sfrac) * NTotal
        T0_for_MT = T0_direct + N_recomb

        ode_params = (
            self.fixed_const['taus'], par_dict['taut'], taudx_S, taudx_T, taudx_X,
            np.inf, par_dict['tauquench'], par_dict['taumix_S'], self.fixed_const['taumix_T'],
            par_dict['tauquenchmix'], self.fixed_const['taux'], Absorb_S_eff, Absorb_T_eff, par_dict['b_rad']
        )
        S_ode, T_ode, MS_ode, MT_ode, X_ode = solve_lar_analytical(
            t_ode, t_ref0, [S0, T0_direct, T0_for_MT], ode_params
        )

        tau_ds = par_dict['tau_ds']
        recomb_rate = (N_recomb / tau_ds) / ((1.0 + dt_ode / tau_ds) ** 2)
        f_vuv = par_dict['f_recomb_vuv']
        G_bulk = 1.0 + par_dict['c_geo_bulk'] * ((d - 10.0) / 20.0)

        SLight = (1.0 - Absorb) * ((1.0 / self.fixed_const['taus']) * S_ode + f_vuv * recomb_rate)
        TLight = (1.0 - Absorb) * (1.0 / par_dict['taut']) * T_ode

        e_quench_X = np.exp(-dt_ode / taudx_X)
        MLight_recomb = par_dict['b_rad'] * Absorb_S_eff * f_vuv * recomb_rate * e_quench_X
        MLight = (1.0 / par_dict['taumix_S']) * MS_ode + MLight_recomb + G_bulk * (1.0 / self.fixed_const['taumix_T']) * MT_ode

        XLight = G_bulk * par_dict['eff_X'] * (1.0 / self.fixed_const['taux']) * X_ode

        tau_nbrs = self.fixed_const['tau_nbrs']
        prompt_nbrs = (N_nbrs / self.dt_mod) * (
            np.exp(-dt_ode / tau_nbrs) - np.exp(-(dt_ode + self.dt_mod) / tau_nbrs)
        )
        RLight_vis = (prompt_nbrs
                      + (1.0 - f_vuv) * recomb_rate
                      + par_dict['f_vis_slow'] * (1.0 / par_dict['taut']) * T_ode)

        p_eff = max(p - 0.0001, 0.0)
        xe_ir_on = p_eff / (p_eff + par_dict['K_xe_ir'])
        MS_unboosted = (
            (1.0 / par_dict['taumix_S']) * (MS_ode / G_abs_vuv)
            + G_bulk * (1.0 / self.fixed_const['taumix_T']) * MT_ode
        )
        Xe_IR_Light = xe_ir_on * G_abs_nir * (
            par_dict['f_ir_xe_S'] * ((1.0 / self.fixed_const['taus']) * S_ode + prompt_nbrs)
            + par_dict['f_ir_xe_M'] * (MS_unboosted + recomb_rate * e_quench_X)
        )

        raw_bands = {
            '128nm':         QE128 * (SLight + TLight),
            '149nm':         QE150 * MLight,
            '175nm':         QE175 * XLight,
            'vis_280_780nm': QE500 * RLight_vis,
            'nir_780_900nm': QE850 * Xe_IR_Light,
        }

        mean_z = max(mean_z_abs - opt['z_min_d'], 0.0) if p > 0.001 else 0.0
        t_layer_start = par_dict['t_start'] + par_dict['dt_per_10cm'] * (mean_z / 10.0)
        t_shifted = self.t_eval + (t_layer_start - t_ref0)

        scale_key = f"scale_{int(round(d))}"
        scale_val = par_dict.get(scale_key, par_dict['scale_30'])

        out = {}
        tot_wf = np.zeros_like(self.t_data)
        for bname, ode_arr in raw_bands.items():
            full_arr = np.zeros_like(self.t_eval)
            full_arr[post_mask] = ode_arr
            conv_rate = convolute_time_smear(self.t_eval, full_arr, sigma=par_dict['sigma_smear'])
            wf = scale_val * np.interp(self.t_data, t_shifted, conv_rate, left=0.0, right=0.0) * self.dt_bin
            out[bname] = wf
            tot_wf += wf

        out['total'] = tot_wf
        return out

    def __call__(self, NTotal, t_start, dt_per_10cm, sigma_smear,
                 R_singlet_triplet, taut, tauquench,
                 f_nbrs, f_recomb, tau_ds, f_recomb_vuv, f_vis_slow,
                 f_ir_xe_S, f_ir_xe_M, K_xe_ir, c_geo_abs, c_geo_bulk,
                 taumix_S, b_rad,
                 Dab_e5, tauquenchmix, eff_X,
                 scale_10, scale_20, scale_30):
        par_dict = locals()
        if not all(np.isfinite(float(par_dict[k])) for k in self.PARAM_NAMES):
            return 1e30

        chi2_total = 0.0
        for key in self.active_datasets:
            d, p, ftype = key
            mask = self.fit_mask_poly if ftype == 'poly' else self.fit_mask_vuv
            w = self.weights_poly if ftype == 'poly' else self.weights_vuv

            full_mod = self.simulate_waveform(d, p, ftype, par_dict)
            y_data = self.data[key][mask]
            y_mod = full_mod[mask]
            nf = self.noise_floors[key]

            log_mod = np.log10(np.maximum(y_mod, 0.0) + nf)
            log_dat = np.log10(np.maximum(y_data, 0.0) + nf)

            chi2_total += np.sum(w * ((log_mod - log_dat) / self.sigma_log) ** 2)

            # 1. Direct linear-amplitude constraint on the prompt peak maximum
            pk_dat = float(np.max(self.data[key][self.peak_window]))
            pk_mod = float(np.max(full_mod[self.peak_window]))
            chi2_total += 80.0 * (((pk_mod - pk_dat) / (0.08 * pk_dat)) ** 2)

            # 2. Direct constraint on the integrated PDE yield in the active signal window
            sum_dat = float(np.sum(y_data))
            sum_mod = float(np.sum(y_mod))
            chi2_total += 120.0 * (((sum_mod - sum_dat) / (0.06 * sum_dat)) ** 2)

        for s_val in (scale_20, scale_30):
            chi2_total += ((s_val - 1.0) / self.sigma_scale_prior) ** 2

        return float(chi2_total) if np.isfinite(chi2_total) else 1e30

    def create_minuit(self):
        m = Minuit(
            self,
            # --- 1. Global Normalization (NTotal = Direct Excimers ~ 1600) & Timing ---
            NTotal=1600.0,       # Direct excimers S0+T0; total quanta = (1+f_recomb)*NTotal ~ 2100!
            t_start=1492.5,
            dt_per_10cm=8.5,
            sigma_smear=8.5,

            # --- 2. Pure LAr Excimer Kinetics ---
            R_singlet_triplet=0.31,
            taut=1250.0,
            tauquench=3200.0,

            # --- 3. Pure LAr NBrS & Debye-Smoluchowski Columnar Recombination ---
            f_nbrs=0.090,
            f_recomb=0.33,
            tau_ds=260.0,
            f_recomb_vuv=0.80,
            f_vis_slow=0.0005,

            # --- 4. Excited Xenon NIR & (d, p)-Dependent Spatial Re-Emission Geometry ---
            f_ir_xe_S=1.40,
            f_ir_xe_M=0.62,
            K_xe_ir=0.0001,
            c_geo_abs=9.00,
            c_geo_bulk=1.25,

            # --- 5. Ar2* -> ArXe* -> Xe2* Energy Transfer Kinetics ---
            taumix_S=36.0,
            b_rad=0.82,
            Dab_e5=0.85,
            tauquenchmix=1890.0,
            eff_X=2.72,

            # --- 6. Layer Efficiency / Position Nuisance Scales ---
            scale_10=1.0,
            scale_20=1.08,
            scale_30=0.94,
        )

        m.errordef = Minuit.LEAST_SQUARES

        m.limits['NTotal']            = (1000.0, 2200.0)
        m.limits['t_start']           = (1488.0, 1498.0)
        m.limits['dt_per_10cm']       = (0.0, 16.0)
        m.limits['sigma_smear']       = (2.0, 12.0)

        m.limits['R_singlet_triplet'] = (0.18, 0.55)
        m.limits['taut']              = (1050.0, 1600.0)
        m.limits['tauquench']         = (1500.0, 20000.0)

        m.limits['f_nbrs']            = (0.0, 0.25)
        m.limits['f_recomb']          = (0.05, 0.60)
        m.limits['tau_ds']            = (20.0, 450.0)
        m.limits['f_recomb_vuv']      = (0.15, 0.90)
        m.limits['f_vis_slow']        = (0.0, 0.10)

        m.limits['f_ir_xe_S']         = (0.2, 12.0)
        m.limits['f_ir_xe_M']         = (0.0, 8.0)
        m.limits['K_xe_ir']           = (1e-6, 0.10)
        m.limits['c_geo_abs']         = (0.5, 18.0)
        m.limits['c_geo_bulk']        = (0.2, 2.5)

        m.limits['taumix_S']          = (6.0, 65.0)
        m.limits['b_rad']             = (0.45, 1.00)
        m.limits['Dab_e5']            = (0.65, 2.80)
        m.limits['tauquenchmix']      = (1000.0, 15000.0)
        m.limits['eff_X']             = (1.0, 5.0)

        m.limits['scale_10']          = (0.85, 1.25)
        m.limits['scale_20']          = (0.80, 1.25)
        m.limits['scale_30']          = (0.80, 1.25)
        m.fixed['scale_10']           = True

        return m


# =========================================================
# 5. Derived Columnar Diffusion & Shielding Physics Report
# =========================================================
def print_derived_columnar_physics(m, optics):
    ntot = float(m.values['NTotal'])
    frec = float(m.values['f_recomb'])
    n_recomb = frec * ntot
    n_quanta_total = (1.0 + frec) * ntot
    tau_ds_ns = float(m.values['tau_ds'])
    tau_ds_err = float(m.errors['tau_ds'])
    tau_ds_s = tau_ds_ns * 1e-9

    r_onsager_nm = 14.3996 / (1.505 * 8.6173e-5 * 87.0) * 0.1
    D_e_thermal = 3.90
    D_amb_screened = 0.39

    b_col_free_nm = np.sqrt(4.0 * D_e_thermal * tau_ds_s) * 1e7
    b_col_screened_nm = np.sqrt(4.0 * D_amb_screened * tau_ds_s) * 1e7

    print("\n================ DERIVED QUANTA & COLUMNAR RECOMBINATION PHYSICS ================")
    print(f"  Direct Excimers (NTotal = S0 + T0)            : {ntot:7.1f}")
    print(f"  Recombining Ion Pairs (f_recomb * NTotal)     : {n_recomb:7.1f} (f_recomb = {frec:.3f})")
    print(f"  Total Initial Luminescence Quanta (1+f)*NTotal: {n_quanta_total:7.1f} (Theoretical max ~ 2400)")
    print(f"  Debye-Smoluchowski Diffusion Time (tau_ds)    : {tau_ds_ns:7.2f} +/- {tau_ds_err:.2f} ns")
    print(f"  Initial Geminate Recomb Lifetime (tau_ds / 2) : {0.5 * tau_ds_ns:7.2f} ns (at dt -> 0)")
    print(f"  Instantaneous Decay Time at dt = 200 ns       : {0.5 * (tau_ds_ns + 200.0):7.2f} ns")
    print(f"  Onsager Coulomb Capture Radius in LAr (87 K)  : {r_onsager_nm:7.1f} nm (eps_r = 1.505)")
    print(f"  Track Shielding Radius b_col (screened D_amb) : {b_col_screened_nm:7.1f} nm ({b_col_screened_nm/r_onsager_nm:.2f} x r_Onsager)")
    print(f"  Unscreened Electron Diffusion Length (4*D_e)  : {b_col_free_nm:7.1f} nm (for D_e = 3.9 cm^2/s)")
    print("---------------------------------------------------------------------------------")
    c_abs = float(m.values['c_geo_abs'])
    print("  (d, p)-Dependent Spatial Absorption-Reemission Factor G_abs_vuv(d, p):")
    for p_check in (0.01, 0.1, 0.5, 2.0, 10.0, 20.0):
        phi = optics[(30.0, p_check)]['phi_deep']
        g10 = 1.0 + c_abs * phi * 0.42
        g20 = 1.0 + c_abs * phi * 0.85
        g30 = 1.0 + c_abs * phi * 1.00
        z30 = optics[(30.0, p_check)]['mean_z_abs']
        print(f"    p = {p_check:5.2f} ppm: G_vuv(10cm)={g10:4.2f}x, G_vuv(20cm)={g20:5.2f}x, G_vuv(30cm)={g30:5.2f}x (<z_abs>={z30:4.2f}cm)")
    print("=================================================================================")


# =========================================================
# 6. Plotting Functions (Waveforms, Yields, Photons & PMT)
# =========================================================
def plot_fit_results(fitter, init_par_dict, best_par_dict, ppmx_list, out_dir='BTB_fit_plots'):
    os.makedirs(out_dir, exist_ok=True)
    t = fitter.t_data
    plot_mask = (t >= 1000.0) & (t <= 9000.0)

    channel_configs = [
        (10.0, 'bare',   'top_10cm_bare',      'Top Layer (10 cm, Bare SiPM)'),
        (20.0, 'bare',   'middle_20cm_bare',   'Middle Layer (20 cm, Bare SiPM)'),
        (30.0, 'bare',   'bottom_30cm_bare',   'Bottom Layer (30 cm, Bare SiPM)'),
        (10.0, 'quartz', 'layer8_10cm_quartz', 'Channel 8 (10 cm, Quartz-Filtered SiPM)'),
        (30.0, 'poly',   'layer0_30cm_poly',   'Channel 0 (30 cm, Polycarbonate-Filtered SiPM)'),
    ]

    ymax = 1e-2
    for d, ftype, fname_tag, title_tag in channel_configs:
        for idx, p in enumerate(ppmx_list):
            key = (d, float(p), ftype)
            if key not in fitter.data:
                continue
            y_dat = fitter.data[key]
            ymax = max(ymax, float(np.max(y_dat[plot_mask])))

    for d, ftype, fname_tag, title_tag in channel_configs:
        ncols = 4
        nrows = int(np.ceil(len(ppmx_list) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(18, 3.6 * nrows), squeeze=False)
        for ax in axes.ravel():
            ax.set_visible(False)

        for idx, p in enumerate(ppmx_list):
            key = (d, float(p), ftype)
            if key not in fitter.data:
                continue
            ax = axes.ravel()[idx]
            ax.set_visible(True)

            y_dat = fitter.data[key]
            y_best = fitter.simulate_waveform(d, float(p), ftype, best_par_dict)

            ax.plot(t[plot_mask], y_dat[plot_mask], '.', ms=2.0, color='silver', label='Data')
            ax.plot(t[plot_mask], y_best[plot_mask], '-', lw=1.5, color='crimson', label='Best Fit')

            ax.set_yscale('log')
            ax.set_ylim(max(fitter.noise_floors[key] * 0.4, 1e-4), ymax * 2.5)
            ax.set_xlim(1350.0, 9000.0)
            ax.set_title(f"{p:g} ppm Xe", fontsize=10, fontweight='bold')
            ax.set_xlabel("Time (ns)", fontsize=8)
            ax.set_ylabel("PDEs / 2 ns bin", fontsize=8)
            ax.grid(True, which='both', ls='--', alpha=0.25)
            if idx == 0:
                ax.legend(fontsize=8, loc='upper right')

        fig.suptitle(f"{title_tag} — Data vs. Model Fit", fontsize=14, fontweight='bold', y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.985])
        save_path = os.path.join(out_dir, f"waveforms_{fname_tag}.jpg")
        fig.savefig(save_path, dpi=220)
        plt.close(fig)
        print(f"  Saved {save_path}")

    fig, ax = plt.subplots(figsize=(9, 6))
    color_map = {
        (10.0, 'bare'):   ('tab:blue',   'o', 'Top (10 cm, Bare)'),
        (20.0, 'bare'):   ('tab:orange', 's', 'Middle (20 cm, Bare)'),
        (30.0, 'bare'):   ('tab:green',  '^', 'Bottom (30 cm, Bare)'),
        (10.0, 'quartz'): ('tab:red',    'D', 'Ch 8 (10 cm, Quartz)'),
        (30.0, 'poly'):   ('tab:purple', 'v', 'Ch 0 (30 cm, Polycarb)'),
    }

    for (d, ftype), (col, mk, lbl) in color_map.items():
        dat_sums, mod_sums = [], []
        sum_mask = fitter.fit_mask_poly if ftype == 'poly' else fitter.fit_mask_vuv
        for p in ppmx_list:
            key = (d, float(p), ftype)
            y_dat = fitter.data[key][sum_mask]
            y_best = fitter.simulate_waveform(d, float(p), ftype, best_par_dict)[sum_mask]
            dat_sums.append(np.sum(y_dat))
            mod_sums.append(np.sum(y_best))

        ax.plot(ppmx_list, dat_sums, marker=mk, ls='none', color=col, ms=7, alpha=0.75, label=f"{lbl} Data")
        ax.plot(ppmx_list, mod_sums, ls='-', lw=2.0, color=col, label=f"{lbl} Fit")

    ax.set_xscale('log')
    ax.set_xlabel("Xenon Concentration (ppm)", fontsize=11)
    ax.set_ylabel("Total Integrated PDEs per Event", fontsize=11)
    ax.set_title("Integrated PDE Yield vs. Xenon Concentration (Data vs. Best-Fit Model)", fontsize=12)
    ax.grid(True, which='both', ls='--', alpha=0.3)
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
    fig.tight_layout()
    summary_path = os.path.join(out_dir, "integrated_yield_vs_ppm_fit.jpg")
    fig.savefig(summary_path, dpi=250)
    plt.close(fig)
    print(f"  Saved {summary_path}")


def plot_incident_photons_by_band(fitter, best_par_dict, ppmx_list, out_dir='BTB_fit_plots'):
    """
    Calculates and plots the integrated number of INCIDENT PHOTONS (no SiPM PDE)
    hitting the bare detectors at 10, 20, and 30 cm for each wavelength band.
    """
    os.makedirs(out_dir, exist_ok=True)
    sum_mask = fitter.fit_mask_vuv
    distances = [10.0, 20.0, 30.0]
    titles = ['Top (10 cm)', 'Middle (20 cm)', 'Bottom (30 cm)']

    band_styles = [
        ('128nm',         'tab:blue',   'o', '128 nm (Ar$_2^*$)'),
        ('149nm',         'tab:cyan',   's', '149 nm (ArXe$^*$)'),
        ('175nm',         'tab:red',    '^', '175 nm (Xe$_2^*$)'),
        ('vis_280_780nm', 'tab:green',  'D', '280–780 nm (Vis/NBrS)'),
        ('nir_780_900nm', 'tab:purple', 'v', '780–900 nm (Xe NIR)'),
        ('total',         'black',      '',  'Total Incident Photons'),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), sharey=True)

    for ax, d, title in zip(axes, distances, titles):
        band_integrals = {b[0]: [] for b in band_styles}
        for p in ppmx_list:
            wfs = fitter.simulate_band_waveforms(d, float(p), 'bare', best_par_dict, apply_qe=False)
            for bkey in band_integrals:
                band_integrals[bkey].append(float(np.sum(wfs[bkey][sum_mask])))

        for bkey, col, mk, lbl in band_styles:
            ls = '--' if bkey == 'total' else '-'
            lw = 2.4 if bkey == 'total' else 1.8
            ax.plot(ppmx_list, band_integrals[bkey], color=col, marker=mk,
                    ls=ls, lw=lw, ms=5, label=lbl)

        ax.set_xscale('log')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel("Xenon Concentration (ppm)", fontsize=10)
        ax.grid(True, which='both', ls='--', alpha=0.3)

    axes[0].set_ylabel("Integrated Incident Photons per Event", fontsize=11)
    axes[-1].legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
    fig.suptitle("Incident Photons Hitting Detectors by Wavelength Band (No SiPM PDE)",
                 fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 0.98, 0.95])

    save_path = os.path.join(out_dir, "incident_photons_by_band_vs_ppm.jpg")
    fig.savefig(save_path, dpi=250)
    plt.close(fig)
    print(f"  Saved {save_path}")


def plot_pmt_32cm_predictions(fitter, best_par_dict, ppmx_list,
                              pmt_solid_angle_scale=1.0, out_dir='BTB_fit_plots'):
    """
    Predicts waveforms for the 4-inch Hamamatsu PMT (KA0044) at d = 32 cm.
    Set pmt_solid_angle_scale = Omega_PMT(32cm) / Omega_SiPM_ref to scale
    from the SiPM reference normalization to absolute PMT photoelectrons.
    """
    os.makedirs(out_dir, exist_ok=True)
    t = fitter.t_data
    plot_mask = (t >= 1350.0) & (t <= 9000.0)

    ncols = 4
    nrows = int(np.ceil(len(ppmx_list) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 3.6 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.set_visible(False)

    all_pmt_wfs = {}
    ymax = 1e-2
    for p in ppmx_list:
        wfs = fitter.simulate_band_waveforms(32.0, float(p), 'pmt', best_par_dict, apply_qe=True)
        for k in wfs:
            wfs[k] = wfs[k] * pmt_solid_angle_scale
        all_pmt_wfs[p] = wfs
        ymax = max(ymax, float(np.max(wfs['total'][plot_mask])))

    for idx, p in enumerate(ppmx_list):
        ax = axes.ravel()[idx]
        ax.set_visible(True)
        wfs = all_pmt_wfs[p]

        ax.plot(t[plot_mask], wfs['total'][plot_mask], '-', lw=1.8, color='black', label='Total PMT')
        ax.plot(t[plot_mask], wfs['175nm'][plot_mask], '--', lw=1.3, color='crimson', label='175 nm (Xe$_2^*$)')
        ax.plot(t[plot_mask], wfs['vis_280_780nm'][plot_mask], ':', lw=1.3, color='tab:green', label='280–780 nm (Vis)')

        ax.set_yscale('log')
        ax.set_ylim(max(ymax * 1e-4, 1e-4), ymax * 2.5)
        ax.set_xlim(1350.0, 9000.0)
        ax.set_title(f"{p:g} ppm Xe (Sum: {np.sum(wfs['total'][fitter.fit_mask_vuv]):.1f} PE)",
                     fontsize=9.5, fontweight='bold')
        ax.set_xlabel("Time (ns)", fontsize=8)
        ax.set_ylabel("PEs / 2 ns bin", fontsize=8)
        ax.grid(True, which='both', ls='--', alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=7.5, loc='upper right')

    fig.suptitle(f"Predicted 4-inch Hamamatsu PMT (KA0044) Waveforms at 32 cm (Scale = {pmt_solid_angle_scale:g})",
                 fontsize=14, fontweight='bold', y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    save_path = os.path.join(out_dir, "waveforms_pmt_32cm_predicted.jpg")
    fig.savefig(save_path, dpi=220)
    plt.close(fig)
    print(f"  Saved {save_path}")

def plot_nsf_proposal_grid(fitter, best_par_dict, out_dir='BTB_fit_plots'):
    """
    Generates a single-page (US Letter portrait) 5-row x 3-column figure for an NSF proposal:
      - Rows (5): Top (10 cm Bare), Middle (20 cm Bare), Bottom (30 cm Bare),
                  Quartz (10 cm), and Polycarbonate (30 cm).
      - Columns (3): Undoped (0.0001 ppm), 1 ppm Xe, and 20 ppm Xe.
    """
    os.makedirs(out_dir, exist_ok=True)
    t = fitter.t_data
    plot_mask = (t >= 1350.0) & (t <= 9000.0)

    row_configs = [
        (10.0, 'bare',   'Top Layer\n(10 cm, Bare)'),
        (20.0, 'bare',   'Middle Layer\n(20 cm, Bare)'),
        (30.0, 'bare',   'Bottom Layer\n(30 cm, Bare)'),
        (10.0, 'quartz', 'Quartz\n(10 cm)'),
        (30.0, 'poly',   'Polycarbonate\n(30 cm)'),
    ]

    col_configs = [
        (0.0001, 'Undoped (Pure LAr)'),
        (1.0,    '1 ppm Xe'),
        (20.0,   '20 ppm Xe'),
    ]

    fig, axes = plt.subplots(
        nrows=5, ncols=3,
        figsize=(8.5, 10.5),
        sharex=True,
        sharey='row',
        gridspec_kw={'wspace': 0.08, 'hspace': 0.10}
    )

    for r_idx, (d, ftype, row_label) in enumerate(row_configs):
        # Determine consistent log y-limits across the 3 doping levels in this row
        row_ymax = 1e-2
        row_ymin = 1e-4
        valid_nfs = []
        for p, _ in col_configs:
            key = (d, float(p), ftype)
            if key in fitter.data:
                row_ymax = max(row_ymax, float(np.max(fitter.data[key][plot_mask])))
                valid_nfs.append(fitter.noise_floors[key])
        if valid_nfs:
            row_ymin = max(min(valid_nfs) * 0.4, 1e-4)

        for c_idx, (p, col_label) in enumerate(col_configs):
            ax = axes[r_idx, c_idx]
            key = (d, float(p), ftype)

            if key in fitter.data:
                y_dat = fitter.data[key]
                y_best = fitter.simulate_waveform(d, float(p), ftype, best_par_dict)

                ax.plot(t[plot_mask], y_dat[plot_mask], '.', ms=1.8, color='gray',
                        alpha=0.65, label='Data')
                ax.plot(t[plot_mask], y_best[plot_mask], '-', lw=1.4, color='crimson',
                        label='Model Fit')

            ax.set_yscale('log')
            ax.set_ylim(row_ymin, row_ymax * 2.8)
            ax.set_xlim(1350.0, 9000.0)
            ax.grid(True, which='major', ls='--', lw=0.5, alpha=0.35)
            ax.tick_params(axis='both', which='major', labelsize=9, direction='in', top=True, right=True)
            ax.tick_params(axis='both', which='minor', direction='in', top=True, right=True)

            # Column headers on top row
            if r_idx == 0:
                ax.set_title(col_label, fontsize=11, fontweight='bold', pad=8)

            # Y-axis labels on left column
            if c_idx == 0:
                ax.set_ylabel("Normalized PEs/\n2 ns bin", fontsize=9, fontweight='bold')

            # X-axis labels on bottom row
            if r_idx == len(row_configs) - 1:
                ax.set_xlabel("Time (ns)", fontsize=10, fontweight='bold')

            # Row labels on right margin of rightmost column
            if c_idx == len(col_configs) - 1:
                ax.text(
                    1.04, 0.5, row_label,
                    transform=ax.transAxes,
                    rotation=-90, va='center', ha='left',
                    fontsize=9.5, fontweight='bold'
                )

            # Single clean legend in the top-right panel
            if r_idx == 0 and c_idx == len(col_configs) - 1:
                ax.legend(fontsize=8.5, loc='upper right', frameon=True, framealpha=0.9)

    fig.subplots_adjust(left=0.12, right=0.92, top=0.94, bottom=0.06)

    pdf_path = os.path.join(out_dir, "nsf_proposal_5x3_waveforms.pdf")
    png_path = os.path.join(out_dir, "nsf_proposal_5x3_waveforms.png")
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"  Saved {pdf_path}")
    print(f"  Saved {png_path}")

# =========================================================
# 7. Run the 4-Stage Hierarchical Fit & Save Outputs
# =========================================================
def run_staged_minuit_fit(
    npz_path='./georgia/layer_timing_histograms_summary_ppm_trgevtsAC_7500bins_fillfactor.npz',
    out_dir='BTB_fit_plots'
):
    distances = [10.0, 20.0, 30.0, 32.0]
    ppmx_list = [0.0001, 0.01, 0.03, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0]

    print("2. Precomputing 5-band optical tables & (d, p) spatial re-emission integrals...")
    optics = precompute_optics(distances, ppmx_list)
    print(f"3. Loading waveforms from {npz_path}...")
    t_data, data_waveforms, noise_floors = load_npz_waveforms(npz_path, ppmx_list)

    fitter = LArXeMinuitFitter(t_data, optics, data_waveforms, noise_floors)
    m = fitter.create_minuit()
    init_par_dict = {k: float(m.values[k]) for k in fitter.PARAM_NAMES}
    all_keys = list(fitter.data.keys())

    def release_only(free_params):
        for p in fitter.PARAM_NAMES:
            m.fixed[p] = (p not in free_params)

    def print_stage_summary(stage_name):
        print(f"   -> {stage_name}: chi2 = {m.fval:.1f}, valid = {m.valid}, ncalls = {m.nfcn}")

    # Stage 1A: Pure Undoped (0.0001 ppm) Bare SiPMs ONLY (scale_10 fixed at 1.0)
    print("\n--- Running Stage 1A: Pure Undoped (0.0001 ppm) Bare SiPMs ---")
    fitter.active_datasets = [k for k in all_keys if k[2] == 'bare' and k[1] == 0.0001]
    release_only(['NTotal', 't_start', 'sigma_smear', 'R_singlet_triplet',
                  'tauquench', 'f_recomb', 'tau_ds', 'scale_20', 'scale_30'])
    m.migrad()
    print_stage_summary("Stage 1A")

    # Stage 1B: Undoped Polycarbonate 30 cm (Pure LAr Visible/NBrS & Recomb Partition)
    print("\n--- Running Stage 1B: Undoped Polycarbonate 30 cm (Pure LAr Visible/NBrS) ---")
    fitter.active_datasets = [k for k in all_keys if k[2] == 'poly' and k[1] == 0.0001]
    release_only(['f_nbrs', 'f_recomb_vuv', 'f_vis_slow'])
    m.migrad()
    print_stage_summary("Stage 1B")

    # Stage 2A: High Doping (5 - 20 ppm) Quartz + Bare FIRST!
    print("\n--- Running Stage 2A: High Doping (5 - 20 ppm) 175 nm Xe2* Hump (Quartz & Bare) ---")
    fitter.active_datasets = [k for k in all_keys if k[1] >= 5.0 and k[2] in ('quartz', 'bare')]
    release_only(['Dab_e5', 'eff_X', 'tauquenchmix', 'c_geo_bulk'])
    m.migrad()
    print_stage_summary("Stage 2A")

    # Stage 2B: Polycarbonate Across Doped Runs (Locks Excited-Xe NIR & Spatial Boost c_geo_abs)
    print("\n--- Running Stage 2B: Polycarbonate (0.01 - 20 ppm) Excited-Xe NIR Fit ---")
    fitter.active_datasets = [k for k in all_keys if k[2] == 'poly' and k[1] >= 0.01]
    release_only(['f_ir_xe_S', 'f_ir_xe_M', 'c_geo_abs', 'dt_per_10cm'])
    m.migrad()
    print_stage_summary("Stage 2B")

    # Stage 3: Low/Intermediate Doping (0.01 - 2.0 ppm) ALL Channels (Bare + Quartz + Poly!)
    print("\n--- Running Stage 3: Low/Intermediate Doping (0.01 - 2.0 ppm) Bare, Quartz & Poly ---")
    fitter.active_datasets = [k for k in all_keys if 0.01 <= k[1] <= 2.0]
    release_only(['taumix_S', 'b_rad', 'c_geo_abs', 'f_ir_xe_S', 'dt_per_10cm'])
    m.migrad()
    print_stage_summary("Stage 3")

    # Stage 4: Global Polish + HESSE Covariance
    print("\n--- Running Stage 4: Simultaneous Global Polish & Hesse ---")
    fitter.active_datasets = all_keys
    locked_in_stage4 = (
        'NTotal', 't_start', 'dt_per_10cm', 'sigma_smear', 'R_singlet_triplet', 'taut',
        'f_nbrs', 'f_recomb_vuv', 'f_vis_slow', 'f_ir_xe_S', 'K_xe_ir', 'scale_10'
    )
    for p in fitter.PARAM_NAMES:
        m.fixed[p] = (p in locked_in_stage4)
    m.migrad()
    m.hesse()
    print_stage_summary("Stage 4")

    print("\n================ FINAL BEST-FIT PARAMETERS ================")
    for p in fitter.PARAM_NAMES:
        at_lim = ""
        lo, hi = m.limits[p]
        if not m.fixed[p] and (abs(m.values[p] - lo) < 1e-3 * (hi - lo) or abs(hi - m.values[p]) < 1e-3 * (hi - lo)):
            at_lim = "  <-- [AT BOUND]"
        elif m.fixed[p]:
            at_lim = "  (fixed in Stage 4)"
        print(f"  {p:<20s} = {m.values[p]:12.5g} +/- {m.errors[p]:10.3g}{at_lim}")

    print_derived_columnar_physics(m, optics)

    best_par_dict = {k: float(m.values[k]) for k in fitter.PARAM_NAMES}
    os.makedirs(out_dir, exist_ok=True)
    json_out = os.path.join(out_dir, 'fit_results.json')
    with open(json_out, 'w') as f:
        json.dump({
            'values': best_par_dict,
            'errors': {k: float(m.errors[k]) for k in fitter.PARAM_NAMES},
            'chi2': float(m.fval),
            'valid': bool(m.valid)
        }, f, indent=2)
    print(f"\nSaved parameter dictionary to {json_out}")

    print("\n4. Generating Data vs. Model comparison plots...")
    plot_fit_results(fitter, init_par_dict, best_par_dict, ppmx_list, out_dir=out_dir)
    plot_incident_photons_by_band(fitter, best_par_dict, ppmx_list, out_dir=out_dir)
    plot_pmt_32cm_predictions(fitter, best_par_dict, ppmx_list,
                              pmt_solid_angle_scale=1.0, out_dir=out_dir)
    plot_nsf_proposal_grid(fitter, best_par_dict, out_dir=out_dir)
    print(f"All plots saved to {out_dir}/")
    return fitter, m


if __name__ == "__main__":
    run_staged_minuit_fit()
