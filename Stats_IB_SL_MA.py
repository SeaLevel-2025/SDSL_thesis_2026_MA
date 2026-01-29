# -*- coding: utf-8 -*-
"""
Created on Wed Nov 19 15:22:59 2025
@author: merle
In this script I perform a Pearson correlation analysis between IB anomalies and SL anomalies. 
"""
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import sys as sys
import pandas as pd
from matplotlib.cm import ScalarMappable
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.stats import pearsonr

#loading definitions from other files
sys.path.append(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Scripts\Code_introduction")

from my_functions import quickplot

#%%

#SDslc_stats = xr.open_dataset('C:/Users/merle/Coding_python/Projects/Thesis_2025/Data/Outputs/SDslc_ds.nc')
IB_monthly_stats = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\IB_monthly_mask.nc")
mask_3d =  xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\mask_3d.nc")
SSLA = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\SLA.nc")  #seasonal -> old
IB_SA = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\IB_seasonal_anomalies.nc")
SL_monthly = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\monthly_anoms.nc") #monthly, not seasonally 

corr_data = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\corr_IB_SL_monthly.nc") 
#SSLA, IB_SA = xr.align(SSLA, IB_SA["psl"], join="inner")

#sea level data
SL = SL_monthly["SDslc"]
#seasonal anomalies SL (# DataArray (year, lat, lon))
DJF_SA = SSLA['DJF']   
MAM_SA = SSLA['MAM']
JJA_SA = SSLA['JJA']
SON_SA = SSLA['SON']

#IB data
IB = IB_monthly_stats["psl"]
#seasonal anomalies IB (data Array of dataset (IB_SA))
DJF_IB = IB_SA["psl"].sel(season="DJF")
MAM_IB = IB_SA["psl"].sel(season="MAM")
JJA_IB = IB_SA["psl"].sel(season="JJA")
SON_IB = IB_SA["psl"].sel(season="SON")

check1 = quickplot(data=IB, title='IB')

# Flatten datasets into: (time: 1980, lat: 181, lon: 360)
IB_flat = IB_monthly_stats['psl']  # no action needed
print(IB_flat.shape)
SL_flat = SL.stack(time=('year','month')) 
print(SL_flat.shape)

#convert time for both data arrays, so they are aligned
SL_flat = SL_flat.assign_coords(
    time=pd.to_datetime(dict(year=SL_flat['year'], month=SL_flat['month'], day=15))
)

SL_flat = SL_flat.stack(space=('lat','lon'))  # (time=1980, space=181*360)
IB_flat = IB_flat.stack(space=('lat','lon'))     # same

#land mask 
mask = mask_3d["mask"]

#%%

# pearson correlation between IB seasonal anomalies and SL seasonal anomalies 
corr_DJF = xr.corr(DJF_SA, DJF_IB, dim="year")
corr_MAM = xr.corr(MAM_SA, MAM_IB, dim="year")
corr_JJA = xr.corr(JJA_SA, JJA_IB, dim="year")
corr_SON = xr.corr(SON_SA, SON_IB, dim="year")
seasonal_corrs = [corr_DJF, corr_MAM, corr_JJA, corr_SON]

# correlation between monthly anomalies globally, annually
corr = np.full(SL_flat.shape[1], np.nan) # empty array 

for i in range(SL_flat.shape[1]):
    x = SL_flat.values[:, i]
    y = IB_flat.values[:, i]
    mask = ~np.isnan(x) & ~np.isnan(y)
    if np.sum(mask) > 1:
        corr[i] = np.corrcoef(x[mask], y[mask])[0,1]

# Reshape back to lat/lon
lat = IB_monthly_stats['lat'].values
lon = IB_monthly_stats['lon'].values 
corr_grid = corr.reshape((181, 360)) 
corr_grid = xr.DataArray(corr_grid, coords=[lat, lon], dims=["lat", "lon"])

#save correlation dataset
#corr_grid.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\corr_IB_SL_monthly.nc", format='NETCDF4')

def plot_single_correlation_map(
    corr_grid,
    cmap='RdBu_r',
    projection=ccrs.Robinson(),
    units='Correlation coefficient',
    title="Pearson correlation per grid cell (SL vs IB monthly anomalies)"
):
    """
    Plots a single correlation map with map projection, Cartopy coastlines, and a thin/short colorbar.
    """
    fig = plt.figure(figsize=(12, 6))
    ax = plt.axes(projection=projection)

    vmin, vmax = -1, 1
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    my_cmap = plt.get_cmap(cmap)
    
    # Draw the map
    im = corr_grid.plot(
        ax=ax,
        transform=ccrs.PlateCarree(),
        cmap=my_cmap,
        vmin=vmin,
        vmax=vmax,
        add_colorbar=False
    )
    ax.set_title(title, fontsize=14)
    ax.coastlines(linewidth=0.5)
    ax.add_feature(cfeature.LAND, facecolor="lightgray", edgecolor="black", linewidth=0.3)
    ax.set_global()

    # thinner + shorter colorbar under the plot
    cbar_ax = fig.add_axes([0.25, 0.06, 0.5, 0.02])  # left, bottom, width, height in figure fraction
    sm = ScalarMappable(norm=norm, cmap=my_cmap)
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.set_label(f"{units}", fontsize=13)
    cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    cbar.ax.tick_params(labelsize=10)

    plt.show()


# plot
plot_single_correlation_map(corr_grid)

# singular seasonal plots
#winter
plt.figure(figsize=(12,6))
corr_DJF.plot(
    cmap='RdBu_r',
    vmin=-1, vmax=1,
    cbar_kwargs={'label': 'Correlation'}
)
plt.title("Pearson correlation (DJF) (SL vs IB monthly anomalies)")
plt.show()

#summer
plt.figure(figsize=(12,6))
corr_MAM.plot(
    cmap='RdBu_r',
    vmin=-1, vmax=1,
    cbar_kwargs={'label': 'Correlation'}
)
plt.title("Pearson correlation (MAM) (SL vs IB monthly anomalies)")
plt.show()

#JJA
plt.figure(figsize=(12,6))
corr_JJA.plot(
    cmap='RdBu_r',
    vmin=-1, vmax=1,
    cbar_kwargs={'label': 'Correlation'}
)
plt.title("Pearson correlation (JJA) (SL vs IB monthly anomalies)")
plt.show()

#SON
plt.figure(figsize=(12,6))
corr_SON.plot(
    cmap='RdBu_r',
    vmin=-1, vmax=1,
    cbar_kwargs={'label': 'Correlation'}
)
plt.title("Pearson correlation (SON) (SL vs IB monthly anomalies)")
plt.show()

#%%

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

    # res is a tuple (r_flat, p_flat) where each is a DataArray indexed by 'z'
    r_flat = res[0].unstack('z')
    p_flat = res[1].unstack('z')
    return r_flat, p_flat

######################## MAGNITUDE ##############################
alpha = 0.05

# Align IB and SLA seasonal anomalies
DJF_IB_al, DJF_SA2_al = xr.align(DJF_IB, DJF_SA, join='inner')
MAM_IB_al, MAM_SA2_al = xr.align(MAM_IB, MAM_SA, join='inner')
JJA_IB_al, JJA_SA2_al = xr.align(JJA_IB, JJA_SA, join='inner')
SON_IB_al, SON_SA2_al = xr.align(SON_IB, SON_SA, join='inner')

#compute r and p 
r_DJF_IB, p_DJF_IB = pearson_r_pmap(DJF_IB_al, DJF_SA2_al, dim='year')
r_MAM_IB, p_MAM_IB = pearson_r_pmap(MAM_IB_al, MAM_SA2_al, dim='year')
r_JJA_IB, p_JJA_IB = pearson_r_pmap(JJA_IB_al, JJA_SA2_al, dim='year')
r_SON_IB, p_SON_IB = pearson_r_pmap(SON_IB_al, SON_SA2_al, dim='year')


# Mask non-significant cells (keep only p < alpha)
r_DJF_IB_sig = r_DJF_IB.where(p_DJF_IB < alpha)
r_MAM_IB_sig = r_MAM_IB.where(p_MAM_IB < alpha)
r_JJA_IB_sig = r_JJA_IB.where(p_JJA_IB < alpha)
r_SON_IB_sig = r_SON_IB.where(p_SON_IB < alpha)


#%% four subplots for correlation maps 

def plot_four_seasonal_correlations(
    corr_DJF, corr_MAM, corr_JJA, corr_SON,
    units="Correlation coefficient (r)",
    cmap="RdBu_r",
    projection=ccrs.Robinson()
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
    
    for ax, corr, title in zip(axes.flat, corr_maps, titles):
        im = corr.plot(
            ax=ax,
            cmap=my_cmap,
            vmin=vmin,
            vmax=vmax,
            add_colorbar=False,
            transform=ccrs.PlateCarree(),
        )
        ax.set_title(title, fontsize=18)
        ax.coastlines(linewidth=0.5)
        ax.add_feature(cfeature.LAND, facecolor="lightgray",
                       edgecolor="black", linewidth=0.3)
        ax.set_global()

    fig.subplots_adjust(bottom=0.12, top=0.88, wspace=0.04, hspace=0.13)

    # thinner + shorter colorbar
    cbar_ax = fig.add_axes([0.25, 0.06, 0.5, 0.02])
    sm = ScalarMappable(norm=norm, cmap=my_cmap)
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.set_label(f"{units}", fontsize=15)
    cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    cbar.ax.tick_params(labelsize=10)

    fig.suptitle("Pearson correlation by season (SL vs IB monthly anomalies) - (p<0.001)", fontsize=15, y=0.98)
    plt.show()

# plot
corr_maps_seasonal = plot_four_seasonal_correlations(corr_DJF, corr_MAM, corr_JJA, corr_SON)

# plot significant values
corr_maps_seasonal = plot_four_seasonal_correlations(r_DJF_IB_sig, r_MAM_IB_sig, r_JJA_IB_sig, r_SON_IB_sig)


#%%
# how much of the variance can be explained by IB effect? 
r2_map = corr_grid ** 2

def plot_single_r2_map(
    corr_grid,
    cmap='viridis',
    projection=ccrs.Robinson(),
    units='Variance explained',
    title="R squared per grid cell (SL vs IB monthly anomalies)"
):
    fig = plt.figure(figsize=(12, 6))
    ax = plt.axes(projection=projection)

    vmin, vmax = 0, 1
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    my_cmap = plt.get_cmap(cmap)
    
    # Draw the map
    im = corr_grid.plot(
        ax=ax,
        transform=ccrs.PlateCarree(),
        cmap=my_cmap,
        vmin=vmin,
        vmax=vmax,
        add_colorbar=False
    )
    ax.set_title(title, fontsize=14)
    ax.coastlines(linewidth=0.5)
    ax.add_feature(cfeature.LAND, facecolor="lightgray", edgecolor="black", linewidth=0.3)
    ax.set_global()

    # thinner + shorter colorbar under the plot
    cbar_ax = fig.add_axes([0.25, 0.06, 0.5, 0.02])  # left, bottom, width, height in figure fraction
    sm = ScalarMappable(norm=norm, cmap=my_cmap)
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.set_label(f"{units}", fontsize=13)
    cbar.set_ticks([0, 0.5, 1])
    cbar.ax.tick_params(labelsize=10)

    plt.show()
    
plot_single_r2_map(r2_map)

#%%
# Cosine latitude weights
weights = np.cos(np.deg2rad(r_DJF_IB.lat))
weights = weights / weights.mean()   

alpha = 0.05
dims = ('lat', 'lon')

def frac_significant(pvals):
    sig = (pvals < alpha)
    return sig.weighted(weights).mean(dim=dims)

def mean_abs_r(rvals):
    return abs(rvals).weighted(weights).mean(dim=dims)

def weighted_median_abs_r(rvals):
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

frac_DJF = frac_significant(p_DJF_IB)
frac_MAM = frac_significant(p_MAM_IB)
frac_JJA = frac_significant(p_JJA_IB)
frac_SON = frac_significant(p_SON_IB)

meanabs_DJF = mean_abs_r(r_DJF_IB)
meanabs_MAM = mean_abs_r(r_MAM_IB)
meanabs_JJA = mean_abs_r(r_JJA_IB)
meanabs_SON = mean_abs_r(r_SON_IB)

medabs_DJF = weighted_median_abs_r(r_DJF_IB)
medabs_MAM = weighted_median_abs_r(r_MAM_IB)
medabs_JJA = weighted_median_abs_r(r_JJA_IB)
medabs_SON = weighted_median_abs_r(r_SON_IB)

print(frac_DJF, frac_MAM, frac_JJA, frac_SON)

summary = pd.DataFrame({
    'Fraction significant (p < 0.001)': [
        frac_DJF.item(),
        frac_MAM.item(),
        frac_JJA.item(),
        frac_SON.item()
    ],
    'Area-weighted mean |r|': [
        meanabs_DJF.item(),
        meanabs_MAM.item(),
        meanabs_JJA.item(),
        meanabs_SON.item()
    ],
    'Area-weighted median |r|': [
        medabs_DJF,
        medabs_MAM,
        medabs_JJA,
        medabs_SON
    ]
}, index=['DJF', 'MAM', 'JJA', 'SON'])
