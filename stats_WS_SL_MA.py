# -*- coding: utf-8 -*-
"""
Created on Tue Dec 16 09:57:01 2025

@author: merle
"""
# here I perform correlation analysis (Pearson) between
# SDSL ~ tau u
# SDSL ~ tau v
# SDSL ~ magnitude 
# all data is monthly anomaly data 

#loading packages
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.stats import pearsonr
import pandas as pd
from matplotlib import rcParams

# import data
sla_full = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\sla_full.nc") # seasonal anomalies SL (m)
tauu_seas = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\tauu_seasonal_anom.nc") # seasonal anomalies tauu
tauv_seas = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\tauv_seasonal_anom.nc") # seasonal anomalies tauu
mag_seas = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\mag_seasonal_anom.nc")# seasonal anomalies magnitude 
#mag_seas = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\mag_seasonal_anom_new.nc")  #new 
#%%

global_max = mag_seas["tau_mag"].max().values
global_min = mag_seas["tau_mag"].min().values

print("Global maximum value:", global_max)
print("Global minimum value:", global_min)
#Global maximum value: 0.45597022771835327
#Global minimum value: -0.3578137755393982

#new:
#Global maximum value: 0.2686423659324646
#Global minimum value: -0.22804312407970428

#%%
def rename_year_to_annual_year(obj):
    
    
    if isinstance(obj, xr.Dataset):
        # rename dimension if present
        if 'year' in obj.dims:
            obj = obj.rename_dims({'year': 'annual_year'})
        # rename coordinate if present (and not already renamed)
        if 'year' in obj.coords and 'annual_year' not in obj.coords:
            # rename may target coords/variables; use .rename for coord name
            obj = obj.rename({'year': 'annual_year'})
        return obj

sla_full = rename_year_to_annual_year(sla_full)

#%% prepare data variablezs 
# sea level seasonal anomalies
DJF_SA2 = sla_full['SDslc'].sel(season='DJF')
MAM_SA2 = sla_full['SDslc'].sel(season='MAM')
JJA_SA2 = sla_full['SDslc'].sel(season='JJA')
SON_SA2 = sla_full['SDslc'].sel(season='SON')

# magnitude wind stress seasonal anomalies 
mag_DJF = mag_seas['tau_mag'].sel(season='DJF')
mag_MAM = mag_seas['tau_mag'].sel(season='MAM')
mag_JJA = mag_seas['tau_mag'].sel(season='JJA')
mag_SON = mag_seas['tau_mag'].sel(season='SON')

#wind stress tauu anomalies
DJF_u = tauu_seas['tauu'].sel(season='DJF')
MAM_u = tauu_seas['tauu'].sel(season='MAM')
JJA_u = tauu_seas['tauu'].sel(season='JJA')
SON_u = tauu_seas['tauu'].sel(season='SON')

#wind stress tauv anomalies 
DJF_v = tauv_seas['tauv'].sel(season='DJF')
MAM_v = tauv_seas['tauv'].sel(season='MAM')
JJA_v = tauv_seas['tauv'].sel(season='JJA')
SON_v = tauv_seas['tauv'].sel(season='SON')

def pearson_r(x, y, dim='time'):
    
    xm = x.mean(dim=dim, skipna=True)
    ym = y.mean(dim=dim, skipna=True)
    num = ((x - xm) * (y - ym)).sum(dim=dim, skipna=True)
    den = np.sqrt(((x - xm)**2).sum(dim=dim, skipna=True) * ((y - ym)**2).sum(dim=dim, skipna=True))
    r = num / den
    return r

# (A) Magnitude vs SL
corr_DJF_mag = pearson_r(mag_DJF, DJF_SA2, dim='annual_year')
corr_MAM_mag = pearson_r(mag_MAM, MAM_SA2, dim='annual_year')
corr_JJA_mag = pearson_r(mag_JJA,JJA_SA2, dim='annual_year')
corr_SON_mag = pearson_r(mag_SON,SON_SA2,dim='annual_year')

# (B) Component correlations : tauu
corr_DJF_u = pearson_r(DJF_u, DJF_SA2, dim='annual_year')
corr_MAM_u = pearson_r(MAM_u, MAM_SA2, dim="annual_year")
corr_JJA_u = pearson_r(JJA_u, JJA_SA2, dim="annual_year")
corr_SON_u = pearson_r(SON_u, SON_SA2, dim="annual_year")

# (B) Component correlations : tauv
corr_DJF_v = pearson_r(DJF_v, DJF_SA2, dim="annual_year")
corr_MAM_v = pearson_r(MAM_v, MAM_SA2, dim="annual_year")
corr_JJA_v = pearson_r(JJA_v, JJA_SA2, dim="annual_year")
corr_SON_v = pearson_r(SON_v, SON_SA2, dim="annual_year")


#%% compute r and p at the same time 

def pearson_r_pmap(x, y, dim='annual_year', min_periods=3, dask='parallelized'):
       
    
    other_dims = [d for d in x.dims if d != dim]
    x_st = x.stack(z=other_dims)
    y_st = y.stack(z=other_dims)

    def _pearson_1d(a, b):
        mask = np.isfinite(a) & np.isfinite(b)
        if mask.sum() < min_periods:
            return (np.nan, np.nan)   
        r, p = pearsonr(a[mask], b[mask])
        return (r, p)

    res = xr.apply_ufunc(
        _pearson_1d, x_st, y_st,
        input_core_dims=[[dim], [dim]],
        output_core_dims=[[], []],    
        vectorize=True,
        dask=dask,                     
        output_dtypes=[float, float]
    )

  
    r_flat = res[0].unstack('z')
    p_flat = res[1].unstack('z')
    return r_flat, p_flat

######################## MAGNITUDE ##############################
alpha = 0.05

mag_DJF_al, DJF_SA2_al = xr.align(mag_DJF, DJF_SA2, join='inner')
mag_MAM_al, MAM_SA2_al = xr.align(mag_MAM, MAM_SA2, join='inner')
mag_JJA_al, JJA_SA2_al = xr.align(mag_JJA, JJA_SA2, join='inner')
mag_SON_al, SON_SA2_al = xr.align(mag_SON, SON_SA2, join='inner')

# compute r and p maps 
r_DJF, p_DJF = pearson_r_pmap(mag_DJF_al, DJF_SA2_al, dim='annual_year')
r_MAM, p_MAM = pearson_r_pmap(mag_MAM_al, MAM_SA2_al, dim='annual_year')
r_JJA, p_JJA = pearson_r_pmap(mag_JJA_al, JJA_SA2_al, dim='annual_year')
r_SON, p_SON = pearson_r_pmap(mag_SON_al, SON_SA2_al, dim='annual_year')

# mask non-significant cells (keep only p < alpha)
r_DJF_sig = r_DJF.where(p_DJF < alpha)
r_MAM_sig = r_MAM.where(p_MAM < alpha)
r_JJA_sig = r_JJA.where(p_JJA < alpha)
r_SON_sig = r_SON.where(p_SON < alpha)

######################## U COMPONENT ############################

DJF_u_al, DJF_SA2_al = xr.align(DJF_u, DJF_SA2, join='inner')
MAM_u_al, MAM_SA2_al = xr.align(MAM_u, MAM_SA2, join='inner')
JJA_u_al, JJA_SA2_al = xr.align(JJA_u, JJA_SA2, join='inner')
SON_u_al, SON_SA2_al = xr.align(SON_u, SON_SA2, join='inner')

# compute r and p maps 
r_DJF_U, p_DJF_U = pearson_r_pmap(DJF_u_al, DJF_SA2_al, dim='annual_year')
r_MAM_U, p_MAM_U = pearson_r_pmap(MAM_u_al, MAM_SA2_al, dim='annual_year')
r_JJA_U, p_JJA_U = pearson_r_pmap(JJA_u_al, JJA_SA2_al, dim='annual_year')
r_SON_U, p_SON_U = pearson_r_pmap(SON_u_al, SON_SA2_al, dim='annual_year')

# mask non-significant cells (keep only p < alpha)
r_DJF_sig_U = r_DJF_U.where(p_DJF_U < alpha)
r_MAM_sig_U = r_MAM_U.where(p_MAM_U < alpha)
r_JJA_sig_U = r_JJA_U.where(p_JJA_U < alpha)
r_SON_sig_U = r_SON_U.where(p_SON_U < alpha)

######################### V COMPONENT #########################
# (B) Component correlations : tauv

#align
DJF_v_al, DJF_SA2_al = xr.align(DJF_v, DJF_SA2, join='inner')
MAM_v_al, MAM_SA2_al = xr.align(MAM_v, MAM_SA2, join='inner')
JJA_v_al, JJA_SA2_al = xr.align(JJA_v, JJA_SA2, join='inner')
SON_v_al, SON_SA2_al = xr.align(SON_v, SON_SA2, join='inner')

# compute r and p maps 
r_DJF_V, p_DJF_V = pearson_r_pmap(DJF_v_al, DJF_SA2_al, dim='annual_year')
r_MAM_V, p_MAM_V = pearson_r_pmap(MAM_v_al, MAM_SA2_al, dim='annual_year')
r_JJA_V, p_JJA_V = pearson_r_pmap(JJA_v_al, JJA_SA2_al, dim='annual_year')
r_SON_V, p_SON_V = pearson_r_pmap(SON_v_al, SON_SA2_al, dim='annual_year')

# mask non-significant cells (keep only p < alpha)
r_DJF_sig_V = r_DJF_V.where(p_DJF_V < alpha)
r_MAM_sig_V = r_MAM_V.where(p_MAM_V < alpha)
r_JJA_sig_V = r_JJA_V.where(p_JJA_V < alpha)
r_SON_sig_V = r_SON_V.where(p_SON_V < alpha)


#%% plotting wind stress magnitude ~ sea level correlation 

def plot_four_seasonal_correlations(
    corr_DJF, corr_MAM, corr_JJA, corr_SON,
    units="Correlation coefficient (r)",
    cmap="RdBu_r",
    projection=ccrs.Robinson(),
    maintitle = "Pearson correlation by season (SL vs wind stress anomalies)"
):
    
    seasons = ["DJF", "MAM", "JJA", "SON"]
    titles = [
        "(a) DJF",
        "(b) MAM",
        "(c) JJA",
        "(d) SON"
    ]
    corr_maps = [corr_DJF, corr_MAM, corr_JJA, corr_SON]

    fig, axes = plt.subplots(
        2, 2, figsize=(15, 8), dpi=120,
        subplot_kw={"projection": projection}
    )
    
    vmin, vmax = -1, 1
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    my_cmap = plt.get_cmap(cmap)
    
    rcParams['font.size'] = 14  # Set global font size to 12

    
    for ax, corr, title in zip(axes.flat, corr_maps, titles):
        im = corr.plot(
            ax=ax,
            cmap=my_cmap,
            vmin=vmin,
            vmax=vmax,
            add_colorbar=False,
            transform=ccrs.PlateCarree(),
        )
        ax.set_title(title, fontsize=14)
        ax.coastlines(linewidth=0.5)
        ax.add_feature(cfeature.LAND, facecolor="lightgray",
                       edgecolor="black", linewidth=0.3)
        ax.set_global()

    fig.subplots_adjust(bottom=0.12, top=0.88, wspace=0.04, hspace=0.13)
    

    # thinner + shorter colorbar
    cbar_ax = fig.add_axes([0.25, 0.06, 0.5, 0.02])
    sm = ScalarMappable(norm=norm, cmap=my_cmap)
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.set_label(f"{units}", fontsize=13)
    cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    cbar.ax.tick_params(labelsize=10)

    fig.suptitle(maintitle, fontsize=16, y=0.98)
    plt.show()

# plot (r values)
corr_mag_sl = plot_four_seasonal_correlations(corr_DJF_mag, corr_MAM_mag, corr_JJA_mag, corr_SON_mag, maintitle = "Pearson correlation by season (SL vs wind stress magnitude anomalies)")

#plot only significant values 
corr_mag_sl_sig = plot_four_seasonal_correlations(r_DJF_sig, r_MAM_sig, r_JJA_sig, r_SON_sig, maintitle = "Pearson by season (SL vs wind stress magnitude anomalies) - (p<0.05)")


#%% plotting wind stress component u and v ~ sea level correlation 

#all values
corr_tauu_sl = plot_four_seasonal_correlations(corr_DJF_u, corr_MAM_u, corr_JJA_u, corr_SON_u, maintitle = "Pearson correlation by season (SL vs wind stress (u) anomalies)" )
corr_tauv_sl = plot_four_seasonal_correlations(corr_DJF_v, corr_MAM_v, corr_JJA_v, corr_SON_v, maintitle = "Pearson correlation by season (SL vs wind stress (v) anomalies)" )

#only significant values
corr_tauu_sig = plot_four_seasonal_correlations(r_DJF_sig_U, r_MAM_sig_U, r_JJA_sig_U, r_SON_sig_U, maintitle = "Pearson by season (SL vs wind stress (u) anomalies) - (p<0.05)" )
corr_tauv_sig = plot_four_seasonal_correlations(r_DJF_sig_V, r_MAM_sig_V, r_JJA_sig_V, r_SON_sig_V, maintitle = "Pearson by season (SL vs wind stress (v) anomalies) - (p<0.05)" )


#%% statistics

alpha = 0.05
dims = ('lat', 'lon')

def frac_significant(pvals, weights):
    sig = (pvals < alpha)
    return sig.weighted(weights).mean(dim=dims)

def mean_abs_r(rvals, weights):
    return abs(rvals).weighted(weights).mean(dim=dims)

def weighted_median_abs_r(rvals, weights):
    r_flat = abs(rvals).stack(z=dims)
    w_flat = weights.broadcast_like(rvals).stack(z=dims)
    
    mask = np.isfinite(r_flat)
    r_sorted = r_flat[mask].values
    w_sorted = w_flat[mask].values

    idx = np.argsort(r_sorted)
    r_sorted = r_sorted[idx]
    w_sorted = w_sorted[idx]

    cdf = np.cumsum(w_sorted) / np.sum(w_sorted)
    return r_sorted[np.searchsorted(cdf, 0.5)]

data_mapping = {
    'tau_u': {
        'r': [r_DJF_U, r_MAM_U, r_JJA_U, r_SON_U],
        'p': [p_DJF_U, p_MAM_U, p_JJA_U, p_SON_U]
    },
    'tau_v': {
        'r': [r_DJF_V, r_MAM_V, r_JJA_V, r_SON_V],
        'p': [p_DJF_V, p_MAM_V, p_JJA_V, p_SON_V]
    },
    'tau_mag': {
        'r': [r_DJF, r_MAM, r_JJA, r_SON],
        'p': [p_DJF, p_MAM, p_JJA, p_SON]
    }
}

weights = np.cos(np.deg2rad(r_DJF.lat))
weights = weights / weights.mean()  # Normalize weights

results = {}
for var_name, corr_data in data_mapping.items():
    frac_list = []
    meanabs_list = []
    medabs_list = []
    for rvals, pvals in zip(corr_data['r'], corr_data['p']):
        frac_list.append(frac_significant(pvals, weights).item())
        meanabs_list.append(mean_abs_r(rvals, weights).item())
        medabs_list.append(weighted_median_abs_r(rvals, weights))

    # Store results for this variable in a DataFrame
    results[var_name] = pd.DataFrame({
        'Fraction significant (p < 0.05)': frac_list,
        'Area-weighted mean |r|': meanabs_list,
        'Area-weighted median |r|': medabs_list
    }, index=['DJF', 'MAM', 'JJA', 'SON'])
    
pd.set_option('display.max_columns', None)  # Show all columns
pd.set_option('display.max_rows', None)     # Show all rows

print(results['tau_u'])
print(results['tau_v'])
print(results['tau_mag'])
