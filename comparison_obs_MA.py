# -*- coding: utf-8 -*-
"""
Created on Tue Dec  9 11:15:02 2025
@author: merle
"""
'''
In this script, plots of the mean seasonal anomaly for 1993-2014 are created to compare with observational data.
Data used: UKESM and CNRM 
Final histogram plot is made in Eva's code, here I prepare the data and I make seasonal spatial plots.
'''
# import packages
import numpy as np
import matplotlib.pyplot as plt 
from cartopy import crs as ccrs  
import xarray as xr
import pandas as pd
import cartopy.feature as cfeature
from matplotlib import rcParams

# import data
SL_monthly = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\monthly_anoms.nc") # in cm
SL = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\CNRM-CM6.nc") # in cm
SL_anom_mon = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\SL_anom_mon.nc") # in cm

#%%
# slice dataset to 1993-2014
SLA_9314 = SL_monthly.sel(year=slice(1993, 2014))

time = pd.to_datetime(
    [f"{y}-{m:02d}-16" for y in SLA_9314.year.values for m in SLA_9314.month.values]
)

# Stack year and month into time
SLA_time = (
    SLA_9314
    .stack(time=("year", "month"))
    .assign_coords(time=time)
)

time2 = pd.to_datetime(
    [f"{y}-{m:02d}-16" for y in SL_monthly.year.values for m in SL_monthly.month.values]
)

SLA_whole = (
    SL_monthly
    .stack(time=("year", "month"))
    .assign_coords(time=time2)
)

SLA_time['SDslc'] = SLA_time['SDslc'] / 100
SLA_time['SDslc'].attrs['units'] = 'm'
sd2 = SLA_time["SDslc"]
SLA_time.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\comparison_model_obs.nc", format='NETCDF4')

SLA_9314['SDslc'] = SLA_9314['SDslc'] / 100
SLA_9314['SDslc'].attrs['units'] = 'm'
sd1 = SLA_9314["SDslc"]

SLA_whole['SDslc'] = SLA_whole['SDslc'] / 100
SLA_whole['SDslc'].attrs['units'] = 'm'
sd3 = SLA_whole["SDslc"]

SL_monthly['SDslc'] = SL_monthly['SDslc'] / 100
sd3_yrmon = SL_monthly["SDslc"]

#only difference sd1 and sd2 is the shape of SDslc (time,lat,lon) vs (year, month, lat, lon)
#sd1 = 1993-2014 (month, year, lat, lon)
#sd2 = 1993-2014 (time,lat,lon)
#sd3 = full 

############ for model 2 ##########################
#sd5 = 1993 -2014 model2
#sd6 = full model 2

SLA = SL_anom_mon.sel(time=slice("1993-01-01", "2014-12-31"))
SLA['__xarray_dataarray_variable__'] = SLA['__xarray_dataarray_variable__'] / 100
SLA['__xarray_dataarray_variable__'].attrs['units'] = 'm'

# Rename the variable to sla 
SLA = SLA.rename({"__xarray_dataarray_variable__": "sla"})

SLA = SLA.assign_coords(year=SLA['time'].dt.year, month=SLA['time'].dt.month)

reshaped_SLA = SLA['sla'].groupby(["time.year", "time.month"]).mean(dim="time")

# Reshape  dataset
reshaped_SLA = reshaped_SLA.rename({"year": "year", "month": "month"})
sd5 = reshaped_SLA.transpose("month", "year", "lat", "lon")

##### for whole data set ###########
SL_anom_mon['__xarray_dataarray_variable__'] = SL_anom_mon['__xarray_dataarray_variable__'] / 100
SL_anom_mon['__xarray_dataarray_variable__'].attrs['units'] = 'm'

# Rename variable to sla
SL_anom_mon = SL_anom_mon.rename({"__xarray_dataarray_variable__": "sla"})

# Add year and month 
SL_anom_mon = SL_anom_mon.assign_coords(year=SL_anom_mon['time'].dt.year, month=SL_anom_mon['time'].dt.month)

SL_anom_mon_reshaped = SL_anom_mon['sla'].groupby(["time.year", "time.month"]).mean(dim="time")

# Reshape  dataset
SL_anom_mon_reshaped = SL_anom_mon_reshaped.rename({"year": "year", "month": "month"})
sd6 = SL_anom_mon_reshaped.transpose("month", "year", "lat", "lon")

###########
SL['__xarray_dataarray_variable__'] = SL['__xarray_dataarray_variable__'] / 100
SL['__xarray_dataarray_variable__'].attrs['units'] = 'm'
sd4 = SL["__xarray_dataarray_variable__"]

####################################################
min_val = sd3_yrmon.min().item()
max_val = sd3_yrmon.max().item()
print("min:", min_val, "max:", max_val)
#min: -0.8412473797798157 max: 0.871 41777610779

#computing percentiles (not used in the end)
vmin_sd1 = sd1.quantile(0.01)
vmax_sd1 = sd1.quantile(0.99)

# Clip data for plotting
sd_clipped = sd1.clip(min=vmin_sd1, max=vmax_sd1)

min_val = sd_clipped.min().item()
max_val = sd_clipped.max().item()
print("min:", min_val, "max:", max_val)

#%% plot seasonal plots 
# mean seasonal anomalies 1993 - 2014
#sd6 for CNRM
#sd1 for UKESM
seasons = {
    "DJF": [12, 1, 2],
    "MAM": [3, 4, 5],
    "JJA": [6, 7, 8],
    "SON": [9, 10, 11],
}

titles = ['(a) DJF', ' (b) MAM', ' (c) JJA', ' (d) SON']

lat_clip_deg = 80.0

titles = ['(a) UKESM1-0-LL (DJF)', '(b) UKESM1-0-LL (MAM)', '(c) UKESM1-0-LL (JJA)', '(d) UKESM1-0-LL (SON)']
#titles = ['(a) CNRM-CM6-1 (DJF)', '(b) CNRM-CM6-1 (MAM)', '(c) CNRM-CM6-1 (JJA)', '(d) CNRM-CM6-1 (SON)']

fig, axes = plt.subplots(2, 2, figsize=(16, 10),
                         subplot_kw={"projection": ccrs.Robinson()})
cmap = plt.colormaps.get("coolwarm", plt.cm.coolwarm)
vmin, vmax = -0.15, 0.15

# Compute seasonal climatologies -> result is (lat, lon)
seasonal_means = {}
for name, months in seasons.items():
    sel = sd1.sel(month=months)
    seasonal_means[name] = sel.mean(dim="month").mean(dim="year")  # now 2D

# Use a stable iteration that keeps index in sync with titles and axes.
season_items = list(seasonal_means.items())

for idx, ax in enumerate(axes.flat):
    season, data = season_items[idx]

    # data is a DataArray (lat, lon)
    if lat_clip_deg is not None:
        data_plot = data.where(np.abs(data["lat"]) <= lat_clip_deg)
    else:
        data_plot = data

    # convert lon to -180..180 and sort
    lon_180 = ((data_plot["lon"] + 180) % 360) - 180
    data_plot = data_plot.assign_coords(lon=lon_180).sortby("lon")

    lon = data_plot["lon"].values
    lat = data_plot["lat"].values
    C = data_plot.values

    pcm = ax.pcolormesh(lon, lat, C, transform=ccrs.PlateCarree(),
                        cmap=cmap, vmin=vmin, vmax=vmax, shading='auto')
    
      

    rcParams['font.size'] = 14  

    ax.add_feature(cfeature.LAND, facecolor="lightgray", zorder=10)
    ax.coastlines()
    ax.set_global()
    # Set the correct subtitle for this specific axis
    ax.set_title(titles[idx], fontsize=16)

    # polar caps
    cap_lons = np.linspace(-180.0, 180.0, 721)
    if lat_clip_deg is not None:
        north_lats = np.concatenate([np.full_like(cap_lons, lat_clip_deg), np.full_like(cap_lons, 90.0)])
        north_lons = np.concatenate([cap_lons, cap_lons[::-1]])
        ax.fill(north_lons, north_lats, transform=ccrs.PlateCarree(),
                facecolor="white", edgecolor="none", zorder=20)

        south_lats = np.concatenate([np.full_like(cap_lons, -90.0), np.full_like(cap_lons, -lat_clip_deg)])
        south_lons = np.concatenate([cap_lons, cap_lons[::-1]])
        ax.fill(south_lons, south_lats, transform=ccrs.PlateCarree(),
                facecolor="white", edgecolor="none", zorder=20)

# Shared colorbar and show
cbar_ax = fig.add_axes([0.25, 0.06, 0.5, 0.02])
fig.colorbar(pcm, cax=cbar_ax, orientation="horizontal", label="SDSLA (m)")
plt.tight_layout(rect=[0, 0.04, 1, 0.96])
plt.show()



#%% histogram 

"""
Compute and plot normalized histograms of area-weighted 
seasonal mean SLA for 1850–2014.

Prints the percentage of grid cells outside min, max for each season.
"""

start_year = 1993
end_year = 2014
bins = 50
cmap = 'tab10'

def area_weights(da):
 
    lats = da['lat'].values
    lons = da['lon'].values

    lon_diff = np.gradient(lons)            # degrees
    lon_diff_rad = np.deg2rad(lon_diff)

    lat_rad = np.deg2rad(lats)
    w = np.cos(lat_rad)[:, None] * lon_diff_rad[None, :]
    return np.abs(w)

def print_cells_outside_range(season_means, vmin, vmax):
    
    print("\nPercentage of grid cells outside [{:.3f}, {:.3f}] m:".format(vmin, vmax))
    for season, da in season_means.items():
        vals = da.values.ravel()
        vals = vals[~np.isnan(vals)]

        if vals.size == 0:
            pct = np.nan
        else:
            outside = (vals < vmin) | (vals > vmax)
            pct = 100.0 * np.sum(outside) / vals.size

        print(f"{season}: {pct:.2f}%")

time = sd3['time']

seasons = {
    'DJF': [12, 1, 2],
    'MAM': [3, 4, 5],
    'JJA': [6, 7, 8],
    'SON': [9, 10, 11]
}

season_means = {}
season_year_counts = {}

for season_label, months_list in seasons.items():

    mask = time.dt.month.isin(months_list)
    sel = sd3.sel(time=time[mask])

    sel_month = sel['time'].dt.month
    sel_year = sel['time'].dt.year + (sel_month == 12).astype(int)

    per_year_means = []
    used_years = []

    for y in range(start_year, end_year + 1):
        times_for_y = sel['time'][sel_year == y]
        if times_for_y.size == 0:
            continue

        months_present = np.unique(times_for_y.dt.month.values)
        if set(months_list) != set(months_present):
            continue

        mean_for_y = sel.sel(time=times_for_y).mean(dim='time', skipna=True)
        per_year_means.append(mean_for_y)
        used_years.append(y)

    if len(per_year_means) == 0:
        raise RuntimeError(f"No complete season-year data for {season_label}")

    da_years = xr.concat(per_year_means, dim='year')
    da_years = da_years.assign_coords(year=('year', used_years))
    season_means[season_label] = da_years.mean(dim='year', skipna=True)

    season_year_counts[season_label] = len(used_years)
    print(f"{season_label}: used {len(used_years)} complete season-years")

# Histogram bins 
vmin, vmax = -0.05, 0.05
pad = 0.05 * (vmax - vmin)
bins_edges = np.linspace(vmin - pad, vmax + pad, bins + 1)

# Print percentages outside range
print_cells_outside_range(season_means, vmin, vmax)

# ---------------------------------------------------------------------------
# Plot histograms
fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
axes = axes.ravel()
season_order = ['DJF', 'MAM', 'JJA', 'SON']

for ax, season_label in zip(axes, season_order):
    da = season_means[season_label]

    w2d = area_weights(da)

    vals = da.values.ravel()
    wts = w2d.ravel()

    valid = ~np.isnan(vals)
    vals = vals[valid]
    wts = wts[valid]

    wts_norm = wts / np.sum(wts)

    ax.hist(
        vals,
        bins=bins_edges,
        weights=wts_norm,
        density=False,
        color='r',
        alpha=0.5,
        edgecolor='black'
    )

    ax.set_title(season_label)
    ax.set_xlabel("SLA (m)")
    ax.set_ylabel("Fraction of total ocean area")
    ax.grid(alpha=0.25)

plt.suptitle(
    f"Area-weighted distribution of seasonal mean SLA ({start_year}–{end_year})",
    fontsize=14,
    y=1.02
)

plt.show()

sd2.close()

#%% histogram -> used for histogram for full dataset (UKESM 1850-2014), not for model comparison

# histograms of all seasons of all gridcells, normalized (everything added = 100)
# split in seasons, mean SLA for each grid cell per season

# use ds3 for full data
start_year = 1850
end_year = 2014
bins = 50
cmap = 'tab10'   

time = sd3['time']

seasons = {
    'DJF': [12, 1, 2],
    'MAM': [3, 4, 5],
    'JJA': [6, 7, 8],
    'SON': [9, 10, 11]
}

season_means = {}
season_year_counts = {}

for season_label, months_list in seasons.items():
    # select only times that belong to the season months
    mask = time.dt.month.isin(months_list)
    sel = sd3.sel(time=time[mask])

    # For DJF we need to assign December to the next year's season-year
    sel_month = sel['time'].dt.month
    sel_year = sel['time'].dt.year + (sel_month == 12).astype(int)

    per_year_means = []
    used_years = []
    for y in range(start_year, end_year + 1):
        # select times for this season-year (e.g., DJF 1993 -> Dec 1992, Jan 1993, Feb 1993)
        times_for_y = sel['time'][sel_year == y]
        if times_for_y.size == 0:
            continue

        # check that all season months are present for this season-year
        months_present = np.unique(times_for_y.dt.month.values)
        # For DJF months_present will be e.g. [12,1,2] (order doesn't matter)
        if set(months_list) != set(months_present):
            # skip incomplete season-year to keep consistent sampling across years
            continue

        # compute mean over the season months for this season-year (time dimension)
        mean_for_y = sel.sel(time=times_for_y).mean(dim='time', skipna=True)
        per_year_means.append(mean_for_y)
        used_years.append(y)

    if len(per_year_means) == 0:
        raise RuntimeError(f"No complete season-year data for {season_label} in {start_year}-{end_year}")

    # concat along a synthetic 'year' dim and average across years
    da_years = xr.concat(per_year_means, dim='year')
    da_years = da_years.assign_coords(year=('year', used_years))
    mean_over_years = da_years.mean(dim='year', skipna=True)  # result: (lat, lon)

    season_means[season_label] = mean_over_years
    season_year_counts[season_label] = len(used_years)
    print(f"{season_label}: used {len(used_years)} complete season-years ({used_years[0]}..{used_years[-1]})")

# Prepare consistent histogram bins using the combined data range across seasons
all_vals = np.hstack([season_means[s].values.ravel() for s in ['DJF','MAM','JJA','SON']])
all_vals = all_vals[~np.isnan(all_vals)]
if all_vals.size == 0:
    raise RuntimeError("No valid grid-cell values found after averaging; check data/selection.")

vmin,vmax = -0.15, 0.15
#vmin, vmax = np.nanmin(all_vals), np.nanmax(all_vals)
# Expand range slightly for aesthetics
pad = 0.05 * (vmax - vmin) if (vmax - vmin) > 0 else 0.1
bins_edges = np.linspace(vmin - pad, vmax + pad, bins + 1)

# Create 2x2 figure with histograms (density)
fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
axes = axes.ravel()
season_order = ['DJF', 'MAM', 'JJA', 'SON']

for ax, season_label in zip(axes, season_order):
    da = season_means[season_label]
    vals = da.values.ravel()
    vals = vals[~np.isnan(vals)]
    n_cells = vals.size

    ax.hist(vals, bins=bins_edges, density=True, color='r', alpha=0.5, edgecolor='black')
    # ax.set_yscale('log')
    
    ax.set_title(f"{season_label}")
    ax.set_xlabel("SLA (m)")
    ax.set_ylabel("Fraction of total grid cells")
    ax.grid(alpha=0.25)

plt.suptitle(f"Distribution of per-grid-cell seasonal mean SLA ({start_year}-{end_year})", fontsize=14, y=1.02)
plt.show()

sd2.close()
