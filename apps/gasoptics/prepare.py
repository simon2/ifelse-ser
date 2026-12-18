#!/usr/bin/env python3
"""Writes atmosphere.bin, the input of the kernel, from the gas tables of RRTMGP and the
atmospheres of the radiation intercomparison RFMIP (100 places, 18 experiments, 60 layers).
Needs numpy and h5py.

    python -I gasoptics/prepare.py GAS_TABLES.nc ATMOSPHERES.nc REFERENCE_FLUX.nc OUTDIR

It follows the preparation of rte-rrtmgp-cpp (src_cuda_rt/Gas_optics_rrtmgp_rt.cu and the
interpolation kernel). As a check of the tables and the gas amounts it also computes the major
gases and the downward thermal radiation at the ground and compares it with the published
reference. The optical depths of the minor gases that enter this computation are stored, for a
sample of the tasks, as reference for the kernel.
"""
import sys

import h5py
import numpy as np

lut, atm, ref = (h5py.File(p) for p in sys.argv[1:4])
names = lambda key: [b"".join(row).decode().strip().strip("\0").lower() for row in lut[key][:]]
gas = names("gas_names")
rfmip = {"h2o": "water_vapor", "co2": "carbon_dioxide_GM", "o3": "ozone", "n2o": "nitrous_oxide_GM", "co": "carbon_monoxide_GM",
         "ch4": "methane_GM", "o2": "oxygen_GM", "n2": "nitrogen_GM", "ccl4": "carbon_tetrachloride_GM", "cfc11": "cfc11_GM",
         "cfc12": "cfc12_GM", "cfc22": "hcfc22_GM", "hfc143a": "hfc143a_GM", "hfc125": "hfc125_GM", "hfc23": "hfc23_GM",
         "hfc32": "hfc32_GM", "hfc134a": "hfc134a_GM", "cf4": "cf4_GM"}
nexp, nsite, nlay = atm["temp_layer"].shape
ncol = nexp * nsite

# Fields by column and layer; a column is a place in an experiment.
site_field = lambda key: np.tile(atm[key][:].astype(float), (nexp,) + (1,) * (atm[key].ndim - 1))
play, plev = site_field("pres_layer"), site_field("pres_level")
tlay = atm["temp_layer"][:].astype(float).reshape(ncol, nlay)
tlev = atm["temp_level"][:].astype(float).reshape(ncol, nlay + 1)
vmr = np.zeros((len(gas) + 1, ncol, nlay))
for g, name in enumerate(gas):
    if name not in rfmip:
        continue
    v = atm[rfmip[name]]
    if v.ndim == 3:
        vmr[g + 1] = v[:].reshape(ncol, nlay)
    else:
        vmr[g + 1] = np.repeat(v[:].astype(float) * float(v.attrs["units"]), nsite)[:, None]
h2o = gas.index("h2o") + 1
fact = 1 / (1 + vmr[h2o])
m_air = (0.028964 + 0.018016 * vmr[h2o]) * fact
col_dry = 10 * np.abs(np.diff(plev, axis=1)) * 6.02214076e23 * fact / (1000 * m_air * 100 * 9.80665)
col_gas = vmr * col_dry
col_gas[0] = col_dry

# Interpolation in temperature, pressure and mixture.
temp_ref, press_log = lut["temp_ref"][:], np.log(lut["press_ref"][:])
ntemp, npres = len(temp_ref), len(press_log)
neta = lut["kmajor"].shape[2]
dt, dp = (temp_ref[-1] - temp_ref[0]) / (ntemp - 1), (press_log[-1] - press_log[0]) / (npres - 1)
jtemp = np.clip(((tlay - (temp_ref[0] - dt)) / dt).astype(int), 1, ntemp - 1)
ftemp = (tlay - temp_ref[jtemp - 1]) / dt
locpress = 1 + (np.log(play) - press_log[0]) / dp
jpress = np.clip(locpress.astype(int), 1, npres - 1)
fpress = locpress - jpress
tropo = np.log(play) > np.log(lut["press_ref_trop"][()])
itropo = 1 - tropo.astype(int)
key = lut["key_species"][:].copy()
key[(key == 0).all(axis=2)] = 2
vmr_ref = lut["vmr_ref"][:]
limits = lut["bnd_limits_gpt"][:]
nband, ngpt = len(limits), limits[-1, 1]
band_of_gpt = np.repeat(np.arange(nband), limits[:, 1] - limits[:, 0] + 1)
col, lay = np.meshgrid(np.arange(ncol), np.arange(nlay), indexing="ij")
fminor, jeta, col_mix = np.zeros((nband, ncol, nlay, 2, 2)), np.zeros((nband, ncol, nlay, 2), int), np.zeros((nband, ncol, nlay, 2))
for b in range(nband):
    g1, g2 = key[b, itropo, 0], key[b, itropo, 1]
    for t in range(2):
        ratio = vmr_ref[jtemp - 1 + t, g1, itropo] / vmr_ref[jtemp - 1 + t, g2, itropo]
        mix = col_gas[g1, col, lay] + ratio * col_gas[g2, col, lay]
        eta = np.where(mix > 2 * np.finfo(float).tiny, col_gas[g1, col, lay] / mix, 0.5) * (neta - 1)
        jeta[b, ..., t] = np.minimum(eta.astype(int) + 1, neta - 1)
        feta, part = np.fmod(eta, 1.0), ftemp if t else 1 - ftemp
        fminor[b, ..., t, 0], fminor[b, ..., t, 1] = (1 - feta) * part, feta * part
        col_mix[b, ..., t] = mix

# The minor gases of the lower (1) and the upper (0) atmosphere, without the absent ones.
identifier, minor_gas = names("identifier_minor"), names("gas_minor")
tables = {}
tau_minor = np.zeros((ngpt, ncol, nlay))
for below, part in ((1, "lower"), (0, "upper")):
    gases, scaling = names("minor_gases_" + part), names("scaling_gas_" + part)
    present = [m for m, g in enumerate(gases) if minor_gas[identifier.index(g)] in rfmip]
    k = lut["kminor_" + part][:]
    idx = np.array([gas.index(minor_gas[identifier.index(gases[m])]) + 1 for m in present])
    idx_scaling = np.array([gas.index(scaling[m]) + 1 if scaling[m] in gas else -1 for m in present])
    gpt = lut["minor_limits_gpt_" + part][:][present]
    density = lut["minor_scales_with_density_" + part][:][present]
    complement = lut["scale_by_complement_" + part][:][present]
    start = lut["kminor_start_" + part][:][present]
    first_last = np.full((ngpt, 2), -1)
    for m, (a, z) in enumerate(gpt):
        first_last[a - 1:z, 0] = np.where(first_last[a - 1:z, 0] < 0, m, first_last[a - 1:z, 0])
        first_last[a - 1:z, 1] = m
        here = tropo == bool(below)
        c, l = col[here], lay[here]
        amount = col_gas[idx[m], c, l]
        if density[m]:
            amount = amount * 0.01 * play[c, l] / tlay[c, l]
            if idx_scaling[m] > 0:
                share = col_gas[idx_scaling[m], c, l] / col_dry[c, l] / (1 + col_gas[h2o, c, l] / col_dry[c, l])
                amount = amount * (1 - share if complement[m] else share)
        b = band_of_gpt[a - 1]
        for g in range(a - 1, z):
            entry = start[m] - 1 + g - (a - 1)
            value = 0
            for t in range(2):
                for e in range(2):
                    value = value + fminor[b, c, l, t, e] * k[jtemp[c, l] - 1 + t, jeta[b, c, l, t] - 1 + e, entry]
            tau_minor[g, c, l] += value * amount
    # The kernel takes the gases of a g-point as one range.
    for g in range(ngpt):
        inside = [m for m, (a, z) in enumerate(gpt) if a - 1 <= g < z]
        assert inside == list(range(first_last[g, 0], first_last[g, 1] + 1)) if inside else first_last[g, 0] == -1
    tables[below] = (k.transpose(2, 1, 0), gpt, first_last, density, complement, idx, idx_scaling, start)

# Check: downward thermal radiation at the ground, one angle, no scattering.
kmajor, pfrac_table, planck = lut["kmajor"][:], lut["plank_fraction"][:], lut["totplnk"][:]
def planck_at(t, b):
    x = t - 160.0
    j = np.clip(x.astype(int), 0, planck.shape[1] - 2)
    return planck[b, j] + (x - j) * (planck[b, j + 1] - planck[b, j])
down = np.zeros(ncol)
for g in range(ngpt):
    b = band_of_gpt[g]
    tau, pfrac = tau_minor[g].copy(), 0
    for t in range(2):
        for p in range(2):
            for e in range(2):
                w = fminor[b, ..., t, e] * (fpress if p else 1 - fpress)
                at = (jtemp - 1 + t, jpress + itropo - 1 + p, jeta[b, ..., t] - 1 + e, g)
                tau += col_mix[b, ..., t] * w * kmajor[at]
                pfrac = pfrac + w * pfrac_table[at]
    tau = np.maximum(tau, 0) * 1.66
    layer = pfrac * planck_at(tlay, b)
    edge = np.empty((ncol, nlay + 1))
    edge[:, 1:-1] = np.sqrt(pfrac[:, :-1] * pfrac[:, 1:])
    edge[:, 0], edge[:, -1] = pfrac[:, 0], pfrac[:, -1]
    level = edge * planck_at(tlev, b)
    trans = np.exp(-tau)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(tau > 1.5e-8, (1 - trans) / tau - trans, tau * (0.5 - tau / 3))
    i = np.zeros(ncol)
    for l in (range(nlay) if plev[0, 0] < plev[0, -1] else range(nlay - 1, -1, -1)):
        out = level[:, l + 1] if plev[0, 0] < plev[0, -1] else level[:, l]
        i = trans[:, l] * i + (1 - trans[:, l]) * out + 2 * f[:, l] * (layer[:, l] - out)
    down += np.pi * i
published = ref["rld"][:].reshape(ncol, nlay + 1)[:, -1 if plev[0, 0] < plev[0, -1] else 0]
print(f"downward thermal radiation at the ground: mean {down.mean():.2f} W/m2, published {published.mean():.2f}, "
      f"largest difference {np.abs(down - published).max():.3f}")
assert np.abs(down - published).max() < 2

# Arrays in the order of the kernel: the column runs fastest, then the layer.
by_layer = lambda a: np.moveaxis(a, (-2, -1), (-1, -2))
with open(sys.argv[4] + "/atmosphere.bin", "wb") as f:
    def put(a, kind):
        a = np.ascontiguousarray(a, kind)
        np.array([a.size], "<u8").tofile(f)
        a.tofile(f)
    put([ncol, nlay, ngpt, ntemp, neta, h2o], "<i4")
    for below in (0, 1):
        for a, kind in zip(tables[below], ("<f8", "<i4", "<i4", "<i4", "<i4", "<i4", "<i4", "<i4")):
            put(a, kind)
    put(band_of_gpt, "<i4")
    for a, kind in ((play, "<f8"), (tlay, "<f8"), (col_gas, "<f8"), (jtemp, "<i4"), (tropo, "<i4")):
        put(by_layer(a), kind)
    put(fminor.transpose(0, 2, 1, 3, 4), "<f8")
    put(jeta.transpose(0, 2, 1, 3), "<i4")
    sample = np.random.default_rng(2026).choice(ngpt * ncol * nlay, 1 << 20, replace=False)
    put(sample, "<u4")
    put(tau_minor.reshape(-1)[sample], "<f8")
