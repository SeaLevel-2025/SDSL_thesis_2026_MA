#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: vmalagonsantos
adjusted by: Merle van Antwerpen

"""
# run this script from environment: C:\Users\merle\anaconda3 (base)

# import packages
import numpy as np
import os
import matplotlib
import matplotlib.pyplot as plt 
from matplotlib.colors import TwoSlopeNorm
from cartopy import crs as ccrs
import xarray as xr
import pandas as pd
import cartopy.feature as cfeature
import regionmask
from matplotlib.patches import Polygon
import copy
from matplotlib import colors
import warnings
import matplotlib.patches as mpatches


#%% loading data

#load data as netCDF in xarray
path = 'C:/Users/merle/Coding_python/Projects/Thesis_2025/Data/Raw_data/zos_Omon_UKESM1-0-LL_historical_r1i1p1f2_gn_185001-201412_dedrifted_0mean_1deg_ibe.nc'
path2 = 'C:/Users/merle/Coding_python/Projects/Thesis_2025/Data/Raw_data/zostoga_Omon_UKESM1-0-LL_historical_r1i1p1f2_gm_185001-201412_dedrifted.nc'

ds1 = xr.open_dataset(path)          #zos
ds2 = xr.open_dataset(path2)        #zostoga

# datasets created in this script
SDslc = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\SDslc_data.nc") #meters
SL_monthly = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\monthly_anoms.nc") # in cm/month
SL = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\CNRM-CM6.nc") # in cm (raw sdsl data of second model)
mask_3d = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\mask_3d.nc")
sla_full = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\sla_full.nc")
#%% inspect datasets

zos = ds1['zos']
print("Total NaNs in zos:", np.isnan(zos.values).sum())

print("Fraction of NaNs in zos:", np.isnan(zos.values).mean())

# check if there are cells that are always nan:
if 'time' in zos.dims:
    nan_fraction = zos.isnull().mean(dim='time')  # Fraction NaN at each grid cell
    print("Nan fraction shape:", nan_fraction.shape)
    print("Grid cells always NaN (likely land):", (nan_fraction == 1.0).sum().item())
    print("Grid cells never NaN (likely ocean):", (nan_fraction == 0.0).sum().item())
else:
    # Just for lat/lon grids
    print("Land (NaN) grid cells:", np.isnan(zos.values).sum())
    
#conclusion: no nan values for land, but fill values for land

#%% Def to save land mask to use here and in other scripts 

def save_mask(mask: xr.DataArray, outpath: str, var_name: str = "land_mask") -> None:
    
    if not isinstance(mask, xr.DataArray):
        raise TypeError("mask must be an xarray.DataArray")
    dsout = mask.to_dataset(name=var_name)
    dsout[var_name].encoding.setdefault("dtype", "uint8")  
    dsout.to_netcdf(outpath)

#%% build and save land mask from fill values in ds1 (zos)

# fill_value = 9.96921e+36
# land_mask = xr.DataArray(np.isclose(zos.values, fill_value), dims=zos.dims, coords=zos.coords)
# save_mask(land_mask, r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Raw_data\mask_land.nc")
# print("saved to:", os.path.abspath("mask_land.nc"))

#%% plotting zos and zostoga
def plot_spatial(
    ds,                  # xarray.Dataset
    var_name='zos',      # variable to plot
    time_index=0,        # time index to plot
    title='',            # plot title
    vmin=None, vmax=None,          # colorbar range
    vcenter=0,           # normalization center
    cmap_name='coolwarm',# colormap name
    levels=None,         # contour levels (list)
    projection=None,     # cartopy projection
    figsize=(8,5),       # figure size
    dpi=150,             # figure resolution
    colorbar_label='SLC (m)', # colorbar label
    fontsize=10,         # font size for labels
    show=True,           # whether to call plt.show()
    save_path=None        #name of figure when saving 
):
    
    # Defaults
    if levels is None:
        levels = [-5,-4,-3,-2,-1,0,1,1.5,1.8,2,2.2,2.5,3,4,5]
    if projection is None:
        projection = ccrs.Robinson(central_longitude=0)
    cmap = matplotlib.colormaps[cmap_name]
    norm = TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
    
    arr = ds[var_name].isel(time=time_index)
    
    fig = plt.figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(1,1,1, projection=projection)
    
    # Main plot
    pc = arr.plot(
        ax=ax,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        norm=norm,
        transform=ccrs.PlateCarree(),
        add_colorbar=False
    )
    
    ax.set_global()
    ax.add_feature(cfeature.LAND, zorder=100, edgecolor='k', linewidth=0.5, facecolor=[0.8,0.8,0.8])
    ax.set_title(title, fontsize=fontsize)
    
    # Contour lines
    lon = ds['lon']
    lat = ds['lat']
    cp = ax.contour(lon, lat, arr, colors='k', levels=levels,
                    linestyles='dashed', linewidths=0.5,
                    transform=ccrs.PlateCarree(central_longitude=0))
    ax.clabel(cp, inline=True, fontsize=fontsize-2, colors='k', use_clabeltext=True, fmt='%1.1f')
    
    # Custom colorbar
    fig.subplots_adjust(right=0.9)
    cbar_ax = fig.add_axes([1, 0.25, 0.015, 0.5])
    cmap.set_under('blue')
    cb = fig.colorbar(pc, cax=cbar_ax)
    cb.set_label(colorbar_label, fontsize=fontsize)
    cb.ax.tick_params(labelsize=fontsize)
    cb.ax.set_yscale('linear')
    b = np.linspace(vmin, vmax, 13)
    cb.set_ticks(b)
    
        # Save if requested
    if save_path is not None:
        # Make directory if needed
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, transparent=False, bbox_inches='tight')
    if show:
        plt.show()
    return fig, ax


# plotting zos (ds1) and zostoga (ds2)
#convert fill values to NaN, so these points become white in plot 

# ds1   = ds1.where(ds1 != 9.96921e+36)
# ds2   = ds2.where(ds2 != 9.96921e+36)

# ds3 = ds3.where(ds1 != 9.96921e+36)
# ds4 = ds4.where(ds1 != 9.96921e+36)

# ds5 = ds5.where(ds1 != 9.96921e+36)
# ds6 = ds6.where(ds1 != 9.96921e+36)

#%%
# Normalize ds2
ds2_norm = ds2 - ds2.isel(time=0)

# Group data by month and compute the mean annual cycle for 'zostoga'
mean_annual_cycle = ds2_norm["zostoga"].groupby("time.month").mean()

# Plotting the mean annual cycle
plt.figure(figsize=(10, 6))
mean_annual_cycle.plot(
    marker="o",
    linestyle="-",
    color="blue")

plt.annotate(
    "(b)", xy=(0.02, 0.98), xycoords="axes fraction",
    fontsize=14, weight="bold", ha="left", va="top"
)

plt.title("Mean Annual Cycle of the Thermal Expansion Component of Sea Level Rise", fontsize=14)
plt.xlabel("Time (months)", fontsize=12)
plt.ylabel("Sea-level change (mm)", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.7)
plt.xticks(ticks=range(1, 13), labels=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
plt.legend(fontsize=12)
plt.tight_layout()

# Save figure 
plt.savefig("mean_annual_cycle_thermal_expansion.png", dpi=300)
plt.show()

#%% plotting

#ocean dynamic 
plot_zos = plot_spatial(SL, vmin=-2.5, vmax=2.5, var_name='__xarray_dataarray_variable__', time_index=1000, title='Ocean dynamic (DSL) - Jan 1850', save_path='figures/test_oceandynamic.png', show=True)
plt.show()

plot_ztoga = ds2["zostoga"].plot()
plt.show()

''' 
- normalizing zostoga so that initial value is zero 
- Adding zos and zos_toga -> ocean dynamic + thermal expansion = sterodynamic component of SLC
- Plotting SDslc

'''
#normalization
ds2_norm = ds2- ds2.isel(time=0)
ds2_norm_mm = ds2_norm * 1000

#check
plot_ztoga_norm = ds2_norm["zostoga"].plot()
plt.show()

plot_ztoga_norm_mm = ds2_norm_mm["zostoga"].plot()
plt.show()

# zostoga = ds2_norm["zostoga"]
# plot = plot_spatial(ds2_norm, var_name='zostoga')

SDslc = (ds1['zos'] + ds2_norm['zostoga']).rename('SDslc')
#print(type(SDslc))  # <class 'xarray.core.dataarray.DataArray'>

print(ds1['zos'].dims)    # ('time', 'lat', 'lon')
print(ds2_norm['zostoga'].dims)   # ('year',) or maybe ('time',)

print(SDslc.isel(time=0))      # First time step
print(SDslc.isel(time=0, lat=10, lon=10))  # Specific point

#convert fill values into NaN, so I can skip NaN values in computation
SDslc = SDslc.where(SDslc != 9.96921e+36)

#to decide vmax, vmin
print(SDslc.min(skipna=True).item())
print(SDslc.max(skipna=True).item())
# -2.038079023361206 1.5329803228378296 -> so -2.5 to 2.5 

#plot SDslc: Stero dynamic slc (zos + zostoga) (this is not change, it is just SL !!)
ds1['SDslc'] = SDslc      #add SDslc as variable to ds1 to plot via function (this function can only plot datasets, not arrays)
#assign attributes
SDslc.attrs = ds1.attrs  # variable attrs
SDslc['time'].attrs = ds1['time'].attrs  # variable attrs
SDslc['time'].attrs = ds1['time'].attrs  # variable attrs

# save
#SDslc.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\SDslc_data.nc", format='NETCDF4')
plot_SDslc = plot_spatial(ds1, vmin = -2.0, vmax = 2.0, var_name='SDslc', time_index=0, title='Sterodynamic slc - Jan 1850', save_path='figures/test_sdslc.png', show=True)

#%%
def plot_temporal(ds, var_name='zostoga', title='', figsize=(10, 6), dpi=300, fontsize=12, save_path=None):
    """
    Plots the temporal evolution of zostoga over time.
    """
    # Extract data for the variable
    arr = ds[var_name]
    
    # Create figure and axis
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    
    # Plot the time series
    ax.plot(ds["time"], arr, color="blue")
    
    ax.text(0.02, 0.95, "(a)", transform=ax.transAxes, fontsize=fontsize+2, verticalalignment="top", horizontalalignment="left", weight="bold")
    
    # Customize plot
    ax.set_title(title, fontsize=fontsize)
    ax.set_xlabel("Time (yrs)", fontsize=fontsize)
    ax.set_ylabel("Sea-level change (mm)", fontsize=fontsize)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=fontsize)
    
    ax.locator_params(axis="x", nbins=12)  # Adjust number of year ticks for clarity
    
    # Save the figure if needed
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight", transparent=False)
    
    # Show the plot
    plt.show()

    return fig, ax

plot_temporal(
    ds=ds2_norm_mm,
    var_name='zostoga',
    title='Thermal Expansion Component of Sea Level (1850–2014)'
)

#%% Annual mean sea-level  

annual_SL = SDslc.groupby('time.year').mean(dim='time').rename({'year': 'year'})

# Select which year to plot 
year_to_plot = 1900

# Select the data for that year 
data = annual_SL['SDslc'].sel(year=year_to_plot)

# Set up the map
fig = plt.figure(figsize=(10, 5))
ax = plt.axes(projection=ccrs.Robinson())

# Plot with filled contours 
pcm = ax.pcolormesh(
    annual_SL['lon'], annual_SL['lat'], data,
    cmap='RdBu_r', shading='auto',
    transform=ccrs.PlateCarree()
)

# Add map features
ax.coastlines()
ax.add_feature(cfeature.LAND, zorder=100, edgecolor='k', facecolor="lightgray")
ax.set_global()

# Colorbar 
plt.colorbar(pcm, orientation='horizontal', pad=0.04, label='SDslc')

plt.title(f'SDslc for Year {year_to_plot}', fontsize=14)
plt.show()

#%%
# make dataset of SDSL trend over whole time period (1850-2014)
# Suppose annual_SL is (year, lat, lon) 

# Trend calculation
coef = annual_SL.polyfit(dim='year', deg=1)
coef2 = annual_SL.polyfit(dim='year', deg=2)
trend = coef['SDslc_polyfit_coefficients'].sel(degree=1)
accel = coef2['SDslc_polyfit_coefficients'].sel(degree=2)

# Units conversion 
# trend will be in units of SDslc per year. If SDslc is in meters, convert to mm/year:
trend_mm_year = trend * 1e3           # meters to mm per year

# Assign attributes
trend_mm_year.attrs['units'] = 'mm/year'
trend_mm_year.attrs['long_name'] = 'Linear trend of annual mean SDslc'

print(trend_mm_year)

# Convert acceleration to mm/year²
acceleration_mm_year2 = accel * 1e3  # Convert to mm per year²
acceleration_mm_year2.attrs['units'] = 'mm/year²'
acceleration_mm_year2.attrs['long_name'] = 'Quadratic acceleration of annual mean SDslc'
print(acceleration_mm_year2)

min_acceleration = acceleration_mm_year2.min().item()  # Get the minimum value
max_acceleration = acceleration_mm_year2.max().item()  # Get the maximum value

#trend_mm_year.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\SL_trend_mmyear.nc", format='NETCDF4')

#plot 
lats = trend_mm_year['lat']
lons = trend_mm_year['lon']

# Set up figure  
fig = plt.figure(figsize=(10, 5))
ax = plt.axes(projection=ccrs.Robinson())

# Plotting 
pcm = ax.pcolormesh(
    lons, lats, trend_mm_year,
    cmap='RdBu_r', shading='auto', vmin=-1.5, vmax=1.5,    # Cuts +/-10 mm/yr
    transform=ccrs.PlateCarree()
)

# Map Features 
ax.coastlines()
ax.add_feature(cfeature.LAND, color='lightgray', zorder=1, edgecolor='black')
ax.set_global()

fig.text(
    0.15, 0.85,  # Relative position in figure x,y
    'A', 
    fontsize=15, color='black', ha='left', va='top'
)

# Colorbar
cbar_ax = fig.add_axes([0.27, 0.06, 0.46, 0.018])  
cbar = plt.colorbar(pcm, cax=cbar_ax, orientation='horizontal')
cbar.set_label('Sea Level trend (mm/year)')

# Title 
ax.set_title('Sterodynamic sea Level trend (1850-2014)', fontsize=15)

plt.show()

#%% plot acceleration
fig = plt.figure(figsize=(10, 5))
ax = plt.axes(projection=ccrs.Robinson())

# Plotting 
pcm = ax.pcolormesh(
    lons, lats, acceleration_mm_year2,  
    cmap='RdBu_r', shading='auto', vmin=-0.04, vmax=0.04,    
    transform=ccrs.PlateCarree()
)

# Map  
ax.coastlines(resolution='110m', linewidth=0.8)
ax.add_feature(cfeature.LAND, color='lightgray', zorder=1, edgecolor='black')
ax.set_global()

fig.text(
    0.15, 0.85,  
    'B', 
    fontsize=15, color='black', ha='left', va='top'
)

# Colorbar 
cbar_ax = fig.add_axes([0.27, 0.06, 0.46, 0.018])  
cbar = plt.colorbar(pcm, cax=cbar_ax, orientation='horizontal')
cbar.set_label('Sea-level acceleration (mm/year²)', fontsize=10)

# Title 
ax.set_title('Sterodynamic Sea-Level Acceleration (1850-2014)', fontsize=15)

plt.show()
#%% computing monthly trends
 
SDslc = SDslc["SDslc"]

if isinstance(SDslc, xr.Dataset):
    if len(SDslc.data_vars) != 1:
        raise ValueError("Dataset contains multiple variables; pass a single DataArray")
    da = next(iter(SDslc.data_vars.values()))
else:
    da = SDslc

if da.name is None:
    da = da.rename("data")

time_year = da.time.dt.year + (da.time.dt.dayofyear - 1) / 365.25
da = da.assign_coords(time_year=time_year)

# Fit a single long-term linear trend (deg=1 polynomial) along 
polyfit_full = da.polyfit(dim="time_year", deg=1)
coeff_name = list(polyfit_full.data_vars)[0]

slope_full = polyfit_full[coeff_name].sel(degree=1)      
intercept_full = polyfit_full[coeff_name].sel(degree=0)  

slope_full.attrs["units"] = f"{da.attrs.get('units','')}/year"
intercept_full.attrs["notes"] = "Intercept of linear fit (value at year==0)."


trend = intercept_full + slope_full * da.time_year

# Subtract the long-term trend from the original series to produce detrended data
detrended = da - trend
detrended.name = da.name + "_detrended"
detrended.attrs["description"] = "Original minus linear long-term trend"

monthly_slopes = []
months = np.arange(1, 13)

for m in months:
    m_mask = da.time.dt.month == int(m)
    da_m = da.where(m_mask, drop=True)

    if da_m.sizes.get("time", 0) == 0:
        # create DataArray of NaNs matching spatial dims and add month dim
        empty = (slope_full * np.nan).expand_dims(month=[m])
        monthly_slopes.append(empty)
        continue

    da_m = da_m.assign_coords(time_year=da_m.time_year)

    # fit trend
    fit_m = da_m.polyfit(dim="time_year", deg=1)
    coeff_m = list(fit_m.data_vars)[0]
    slope_m = fit_m[coeff_m].sel(degree=1)

    # add a month dimension
    slope_m = slope_m.expand_dims(month=[m])
    monthly_slopes.append(slope_m)

monthly_slopes = xr.concat(monthly_slopes, dim="month")
monthly_slopes.name = da.name + "_monthly_slope"
monthly_slopes.attrs["units"] = slope_full.attrs.get("units", "")

monthly_climatology = detrended.groupby("time.month").mean(dim="time")

# Compute fractional year
da = SDslc.assign_coords(time_year=SDslc.time.dt.year + (SDslc.time.dt.dayofyear-1)/365.25)

# Fit linear trend over entire record
fit = da.polyfit(dim="time_year", deg=1)
coeff_name = list(fit.data_vars)[0]
slope_full = fit[coeff_name].sel(degree=1)
slope_full.attrs["units"] = "m/year"  # if original data is in meters


monthly_slopes.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\detrended_monthly_sl.nc", format='NETCDF4')   
slope_full.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\slope_full.nc", format='NETCDF4')   

# check if detrending worked

# seasonal_slopes_original: computed from raw data (seasonal_slopes_original)
# seasonal_slopes_detrended: computed after subtracting the full-record linear trend (seasonal_slopes_detrended)

#%%
'''
Here I create polygons for ocean basins in coordinate system: -90-90 and -180-180 (this is what Robinson is based on)
(datasets are in this coord system: -90-90 lat and 0-360 lon)
I plot the polygons on a global map

'''
# coordinates for SDslc
#  * lat      (lat) float64 1kB -90.0 -89.0 -88.0 -87.0 ... 87.0 88.0 89.0 90.0
# * lon      (lon) float64 3kB 0.0 1.0 2.0 3.0 4.0 ... 356.0 357.0 358.0 359.0

# North Pacific 
north_pacific = [
    [120, 0], [120, 66.5], [180, 66.5], [180, 0], [120, 0],   # Eastern half
    [-180, 0], [-180, 66.5], [-70, 66.5], [-70, 0], [-180, 0]  # Western half
]

# South Pacific 
south_pacific = [
    [120, -60], [120, 0], [180, 0], [180, -60], [120, -60],    # Eastern half
    [-180, -60], [-180, 0], [-70, 0], [-70, -60], [-180, -60]  # Western half
]

# North Atlantic 
north_atlantic = [
    [-70, 0], [-70, 66.5], [20, 66.5], [20, 0], [-70, 0]
]

# South Atlantic
south_atlantic = [
    [-70, -60], [-70, 0], [20, 0], [20, -60], [-70, -60]
]

# Indian Ocean 
indian_ocean = [
    [20, -60], [20, 30], [120, 30], [120, -60], [20, -60]
]

# Arctic Ocean 
arctic_ocean = [
    [-180, 66.5], [-100, 66.5], [-30, 66.5], [60, 66.5], [180, 66.5], [180, 90], [-180, 90], [-180, 66.5]
]

# Southern Ocean 
southern_ocean = [
    [-180, -90], [180, -90], [180, -60], [120, -60], [60, -60], [0, -60], [-60, -60], [-120, -60], [-180, -60], [-180, -90]
]

polygons = [
    north_pacific,
    south_pacific,
    north_atlantic,
    south_atlantic,
    indian_ocean,
    arctic_ocean,
    southern_ocean,
]

names = [
    "North Pacific",
    "South Pacific",
    "North Atlantic",
    "South Atlantic",
    "Indian Ocean",
    "Arctic Ocean",
    "Southern Ocean",
]

abbrevs = ["NP", "SP", "NA", "SA", "IO", "AR", "SO"]

colors = [
    "#1f77b4", "#aec7e8",
    "#ff7f0e", "#ffbb78",
    "#2ca02c",
    "#9467bd",
    "#8c564b"
]

ocean_regions = regionmask.Regions(
    outlines=polygons,
    names=names,
    abbrevs=abbrevs,
)

print(ocean_regions)

# building mask for my dataset
# using dataset SDslc 
lat = SDslc.lat
lon = SDslc.lon

mask_3d = ocean_regions.mask_3D(lon, lat)

# mask is an xarray.DataArray with dims (lat, lon)
print(mask_3d)
mask_3d.to_netcdf("ocean_basins_mask.nc")

#mask_3d.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\mask_3d.nc", format='NETCDF4')

# plotting on Robinson map to check polygons 

fig = plt.figure(figsize=(16, 9))
ax = plt.axes(projection=ccrs.Robinson())

ax.set_global()
ax.add_feature(cfeature.LAND, facecolor="lightgray")
ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
ax.gridlines(draw_labels=False, linewidth=0.3)

# Draw each polygon
for poly, name, color in zip(polygons, names, colors):
    
    # Convert list to polygon object
    poly_geom = Polygon(
        poly,
        closed=True,
        facecolor=color,
        edgecolor="black",
        linewidth=0.8,
        alpha=0.6,
        transform=ccrs.PlateCarree(),  # transform from lon/lat
    )
    ax.add_patch(poly_geom)

# Legend
handles = [plt.Rectangle((0,0),1,1,color=c,alpha=0.6) for c in colors]
ax.legend(handles, names, loc="lower center", ncol=4, fontsize=10)

plt.title("Ocean basin polygons in Robinson projection", fontsize=16)
plt.show()
#%%
'''
These functions compute sea level anomalies over a dataset, averaged over seasons. 
-Globally or regionally.
-over the whole dataset and change in SLA (so difference between two periods)
'''
def ensure_datetime(da):
    if not np.issubdtype(da['time'].dtype, np.datetime64):
        da['time'] = xr.cftime_range(
            start=str(da['time'].values[0])[:7],
            periods=da.sizes['time'],
            freq='MS',
            calendar='standard'
        )
    return da

# Compute seasonal anomalies per year
def seasonal_anomalies_per_year(da):
    """
    Compute seasonal sea-level anomalies per year. (meters)
    Each seasonal anomaly = seasonal mean (for that season & year)
                            − annual mean (Dec–Nov) for that year.
    """
    # December counts toward the next year
    time_index = da['time'].to_index()
    season_year = np.array([t.year + 1 if t.month == 12 else t.year for t in time_index])
    da = da.assign_coords(season_year=('time', season_year))

    # Annual mean (Dec–Nov)
    annual = da.groupby('season_year').mean('time').rename({'season_year': 'year'})

    # Compute seasonal means per year and subtract annual mean
    seasons = {'DJF': [12, 1, 2], 'MAM': [3, 4, 5], 'JJA': [6, 7, 8], 'SON': [9, 10, 11]}
    out = {}
    for s, months in seasons.items():
        sel = da.sel(time=da['time.month'].isin(months))
        smean = sel.groupby('season_year').mean('time').rename({'season_year': 'year'})
        out[s] = smean - annual
    return out

# Compute difference between two time periods  (new - old)
def seasonal_difference(da, p1=(1850, 1880), p2=(1980, 2014)):
    """
    Compute mean seasonal anomaly difference between two periods.
   
    """
    seas_by_year = seasonal_anomalies_per_year(da)
    diff = {}
    for s in ['DJF', 'MAM', 'JJA', 'SON']:
        mean1 = seas_by_year[s].sel(year=slice(p1[0], p1[1])).mean('year')
        mean2 = seas_by_year[s].sel(year=slice(p2[0], p2[1])).mean('year')
        diff[s] = mean2 - mean1
    return diff

# Plot global seasonal anomalies (one period)
def plot_seasonal_anomalies_global(seasonal_anoms, varlabel="SLA (m)", vmin=-0.08, vmax=0.08, cmap="RdBu_r"):
    """
    Plot 4 global seasonal anomaly maps (DJF–SON) for a single period.
    These show the mean seasonal anomalies (not differences between periods).
    """
    seasons = ['DJF', 'MAM', 'JJA', 'SON']
    titles = ['Winter (DJF)', 'Spring (MAM)', 'Summer (JJA)', 'Autumn (SON)']

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 7),
        subplot_kw={'projection': ccrs.Robinson()},
        dpi=150
    )

    cmap = plt.get_cmap(cmap)
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)

    for ax, s, title in zip(axes.flat, seasons, titles):
        pcm = seasonal_anoms[s].plot(
            ax=ax,
            transform=ccrs.PlateCarree(),
            cmap=cmap,
            norm=norm,
            add_colorbar=False
        )
        ax.set_title(title, fontsize=10)
        ax.coastlines(linewidth=0.5)
        ax.add_feature(cfeature.LAND, facecolor="lightgray")
        ax.set_global()

    # Shared colorbar on right
    fig.subplots_adjust(right=0.88, wspace=0.02, hspace=0.02)
    cbar_ax = fig.add_axes([0.9, 0.25, 0.02, 0.5])
    cbar = fig.colorbar(pcm, cax=cbar_ax)
    cbar.set_label(varlabel)

    fig.suptitle("Mean Seasonal Sea-Level Anomalies (1850-2014)", fontsize=14, weight="bold", y=0.97)
    plt.show()

#%%  Plot differences in SSLA (Robinson projection or regional option)

'''
Plots four maps (seasons) with data that is used as input; for example diff_maps (seasonal anomalies diff between time periods)
This plots North and South Atlantic, Arctic and Southern Ocean 
''' 

def plot_seasonal_differences(
    diff_maps, 
    vmin=-5, 
    vmax=5, 
    units="cm", 
    region=None, 
    projection="robinson",
    title="Change in seasonal sea-level anomalies"
):
    
    
    #  Projection options 
    proj_dict = {
        "robinson": ccrs.Robinson(),
        "platecarree": ccrs.PlateCarree(),
        "platecarree_pacific": ccrs.PlateCarree(central_longitude=180),
        "northpolar": ccrs.NorthPolarStereo(),
        "southpolar": ccrs.SouthPolarStereo(),
        "mollweide": ccrs.Mollweide(),
        "mercator": ccrs.Mercator()
    }
    map_proj = proj_dict.get(projection.lower(), ccrs.Robinson())

    seasons = ["DJF", "MAM", "JJA", "SON"]
    titles = ["(a) DJF", "(b) MAM", "(c) JJA", "(d) SON"]

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 6),
        subplot_kw={"projection": map_proj},
        dpi=150
    )
    
    cmap = plt.cm.RdBu_r

    for ax, s, t in zip(axes.flat, seasons, titles):
        data = diff_maps[s] * 100  # convert from m to cm

        # --- Adaptive symmetric color scale ---
        if region:
            lon_min, lon_max, lat_min, lat_max = region
            data_sub = data.sel(lon=slice(lon_min, lon_max), lat=slice(lat_min, lat_max))
            local_min = float(data_sub.min())
            local_max = float(data_sub.max())

            # symmetric around zero
            bound = max(abs(local_min), abs(local_max))
            vmin_local, vmax_local = -bound, bound
            print(f"{s}: symmetric scale ±{bound:.2f} {units}")
        else:
            vmin_local, vmax_local = vmin, vmax

        norm = TwoSlopeNorm(vmin=vmin_local, vcenter=0, vmax=vmax_local)

        pcm = data.plot(
            ax=ax,
            transform=ccrs.PlateCarree(),
            cmap=cmap,
            norm=norm,
            add_colorbar=False
        )

        ax.set_title(t, fontsize=12, pad=6)
        ax.coastlines(linewidth=0.5)
        ax.add_feature(cfeature.LAND, facecolor="darkgrey", edgecolor="black", linewidth=0.2)
        
        def lon360_to_lon180(da):
            # da is an xarray DataArray or Dataset with 'lon'
            new_lon = (((da.lon + 180) % 360) - 180)
            da = da.assign_coords(lon=new_lon)
            da = da.sortby('lon')
            return da

        # --- Handle different projection types cleanly ---
        if projection.lower() == "southpolar":
            ax.set_extent([-180, 180, -90, -60], ccrs.PlateCarree())
            for season in diff_maps:
                if diff_maps[season].lon.max() > 180:
                    diff_maps[season] = lon360_to_lon180(diff_maps[season])

        elif projection.lower() == "northpolar":
            ax.set_extent([-180, 180, 60, 90], ccrs.PlateCarree())
            for season in diff_maps:
                if diff_maps[season].lon.max() > 180:
                     diff_maps[season] = lon360_to_lon180(diff_maps[season])

        elif projection.lower() == "platecarree_pacific":
            # use shifted projection center (180°E)
            if region:
                ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree(central_longitude=180))
            else:
                ax.set_global()
            gl = ax.gridlines(draw_labels=True, linewidth=0.2, color='gray', alpha=0.4)
            gl.top_labels = False
            gl.right_labels = False
            if ax not in [axes[0, 0], axes[1, 0]]:
                gl.left_labels = False
            if ax not in [axes[1, 0], axes[1, 1]]:
                gl.bottom_labels = False

        elif region:
            # all other region-specific maps (Atlantic, Indian,)
            ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
            gl = ax.gridlines(draw_labels=True, linewidth=0.2, color='gray', alpha=0.4)
            gl.top_labels = False
            gl.right_labels = False
            if ax not in [axes[0, 0], axes[1, 0]]:
                gl.left_labels = False
            if ax not in [axes[1, 0], axes[1, 1]]:
                gl.bottom_labels = False

        else:
            # global map (e.g., Robinson)
            ax.set_global()
            ax.gridlines(draw_labels=False, linewidth=0.2, color='gray', alpha=0.3)

    # --- Shared colorbar ---   
    # fig.subplots_adjust(right=0.88, wspace=0.05, hspace=0.1)
    # cbar_ax = fig.add_axes([0.85, 0.25, 0.012, 0.5])
    # cbar = fig.colorbar(pcm, cax=cbar_ax, shrink=0.7)
    # cbar.set_label(f"ΔSSLA ({units})", fontsize=12)
    # cbar.ax.tick_params(labelsize=10)
    
    fig.subplots_adjust(bottom=0.12, top=0.88, wspace=0.04, hspace=0.13)

    #fig.subplots_adjust(bottom=0.16, top=0.85, left=0.08, right=0.96, wspace=0.04, hspace=0.13)
    #    fig.subplots_adjust(bottom=0.12, top=0.88, left=0.07, right=0.92, wspace=0.04, hspace=0.13)
#    cbar_ax = fig.add_axes([0.15, 0.06, 0.7, 0.03])  # left, bottom, width, height

    cbar_ax = fig.add_axes([0.25, 0.06, 0.5, 0.02])  # left, bottom, width, height
    cbar = fig.colorbar(pcm, cax=cbar_ax, orientation='horizontal')
    cbar.set_label(f"ΔSSLA ({units})", fontsize=12)
    cbar.ax.tick_params(labelsize=10)

    # --- Title + subtitle ---
    fig.suptitle(title, fontsize=15, y=0.97)
    fig.text(
        0.5, 0.93,
        "(1984-2014 compared to 1850–1880)",
        ha="center", va="top", fontsize=10, color="dimgray"
    )

    plt.show()


#%%
   
sla_full = seasonal_anomalies_per_year(SDslc)

ds = xr.concat(
    [sla_full[s]['SDslc'] for s in ['DJF', 'MAM', 'JJA', 'SON']],
    dim='season'
)

ds = ds.assign_coords(season=['DJF', 'MAM', 'JJA', 'SON'])
ds = ds.to_dataset(name='SDslc')

    
ds.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\sla_full.nc", format='NETCDF4') # seasonal anomalies 
#tauv_regrid.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\tauv.nc", format='NETCDF4')#cut off above 65 degrees

seasonal_mean = {s: sla_full[s].sel(year=slice(1850,2014)).mean('year') for s in ['DJF','MAM','JJA','SON']}
#sla_full is anomaly per year of whole dataset in meters
#%%
# Compute differences between two time windows -> uses seasonal_anomalies_per_year
diff_maps = seasonal_difference(SDslc, p1=(1850, 1880), p2=(1984, 2014))
diff_maps2 = seasonal_difference(SDslc, p1=(1850, 1932), p2=(1932, 2014))
diff_maps3 = seasonal_difference(SDslc, p1=(1880, 1890), p2=(1990,2000))

## fix this: no difference just short period
SDslc_period = SDslc.sel(time=slice("1980-01-01", "2014-12-31"))
plot_seasonal_anomalies_global(SDslc_period)

## plotting change in SSLA global and regionally 
plot_seasonal_differences(diff_maps, projection= 'robinson')            
plot_seasonal_differences(diff_maps2, projection = 'robinson')
plot_seasonal_differences(diff_maps3, projection='robinson')
## plotting regionally on Robinson 

plot_seasonal_differences(diff_maps, projection='robinson')
plot_seasonal_differences(diff_maps, region=(-80, 20, 0, 70), projection="platecarree", title="North Atlantic - Sea-level anomalies")
plot_seasonal_differences(diff_maps, region=(-70, 20, -60, 0), projection="platecarree", title="South Atlantic - Sea-level anomalies")
#plot_seasonal_differences(diff_maps, region=(140, 200, 0, 60), projection="platecarree_pacific", title="North Pacific") # other code used 
#plot_seasonal_differences(diff_maps, region=(140, 240, -60, 0), projection="platecarree_pacific", title="South Pacific") # other code used 
#plot_seasonal_differences(diff_maps, region=(20, 120, -40, 30), projection="mercator", title="Indian Ocean") # other code used 
plot_seasonal_differences(diff_maps, region=(-180, 180, 60, 90), projection="northpolar", title="Arctic Ocean - Sea-level anomalies")
plot_seasonal_differences(diff_maps, region=(-180, 180, -90, -45), projection="southpolar", title="Southern Ocean - Sea-level anomalies")


#%%
'''
This function makes regional plots for: North Pacific, South pacific, Indian Ocean

'''
# def plot_seasonal_differences2(
#     diff_maps, 
#     vmin=-5, 
#     vmax=5, 
#     units="cm", 
#     region=None, 
#     region_mask=None,
#     projection="robinson",
#     title="Change in seasonal sea-level anomalies"
# ):
    
   

#     proj_dict = {
#         "robinson": ccrs.Robinson(),
#         "platecarree": ccrs.PlateCarree(),
#         "platecarree_pacific": ccrs.PlateCarree(central_longitude=180),
#         "northpolar": ccrs.NorthPolarStereo(),
#         "southpolar": ccrs.SouthPolarStereo(),
#         "mollweide": ccrs.Mollweide(),
#         "mercator": ccrs.Mercator()
#     }
#     map_proj = proj_dict.get(projection.lower(), ccrs.Robinson())

#     seasons = ["DJF", "MAM", "JJA", "SON"]
#     titles = ["(a) Winter (DJF)", "(b) Spring (MAM)", "(c) Summer (JJA)", "(d) Autumn (SON)"]

#     fig, axes = plt.subplots(
#         2, 2, figsize=(12, 6),
#         subplot_kw={"projection": map_proj},
#         dpi=150
#     )
#     cmap = plt.cm.RdBu_r

#     # -- Find zoom extent for the region mask --
#     if region_mask is not None:
#         mask_bool = region_mask.where(region_mask.notnull() & (region_mask != 0), drop=True)
#         lat_sub = mask_bool.lat.values
#         lon_sub = mask_bool.lon.values
#         if mask_bool.size > 0:
#             zoom_extent = [
#                 float(np.nanmin(lon_sub)),
#                 float(np.nanmax(lon_sub)),
#                 float(np.nanmin(lat_sub)),
#                 float(np.nanmax(lat_sub)),
#             ]
#         else:
#             zoom_extent = [-180, 180, -90, 90]  # fallback
#     elif region is not None:
#         zoom_extent = region
#     else:
#         zoom_extent = [-180, 180, -90, 90]  # global

#     # --- Compute symmetric color bound from region only ---
#     color_bounds = []
#     for s in seasons:
#         data = diff_maps[s] * 100  # m -> cm
#         if region_mask is not None:
#             data_plot = data.where(region_mask)
#         elif region is not None:
#             lon_min, lon_max, lat_min, lat_max = region
#             data_plot = data.sel(lon=slice(lon_min, lon_max), lat=slice(lat_min, lat_max))
#         else:
#             data_plot = data
#         vmin_local = float(data_plot.min(skipna=True))
#         vmax_local = float(data_plot.max(skipna=True))
#         bound = max(abs(vmin_local), abs(vmax_local))
#         color_bounds.append(bound)

#     vmax_plot = max(color_bounds) if color_bounds else vmax
#     vmin_plot = -vmax_plot

#     for i, (ax, s, t) in enumerate(zip(axes.flat, seasons, titles)):
#         data = diff_maps[s] * 100
#         if region_mask is not None:
#             data_plot = data.where(region_mask)
#         elif region is not None:
#             lon_min, lon_max, lat_min, lat_max = region
#             data_plot = data.sel(lon=slice(lon_min, lon_max), lat=slice(lat_min, lat_max))
#         else:
#             data_plot = data

#         norm = TwoSlopeNorm(vmin=vmin_plot, vcenter=0, vmax=vmax_plot)
#         pcm = data_plot.plot(
#             ax=ax,
#             transform=ccrs.PlateCarree(),
#             cmap=cmap,
#             norm=norm,
#             add_colorbar=False,
#             add_labels=False
#         )
#         ax.set_title(t, fontsize=12, pad=6)
#         ax.coastlines(linewidth=0.5)
#         ax.add_feature(cfeature.LAND, facecolor="darkgrey", edgecolor="black", linewidth=0.2)

#         # ZOOM in on region polygon, crop map
#         ax.set_extent(zoom_extent, crs=ccrs.PlateCarree())
#         gl = ax.gridlines(draw_labels=True, linewidth=0.2, color='gray', alpha=0.4)
#         gl.top_labels = False
#         gl.right_labels = False
#         if ax not in [axes[0, 0], axes[1, 0]]:
#             gl.left_labels = False
#         if ax not in [axes[1, 0], axes[1, 1]]:
#             gl.bottom_labels = False

#     # Colorbar
#     cbar_ax = fig.add_axes([0.25, 0.06, 0.5, 0.02])  # left, bottom, width, height
#     cbar = fig.colorbar(pcm, cax=cbar_ax, orientation='horizontal')
#     cbar.set_label(f"ΔSSLA ({units})", fontsize=12)
#     cbar.ax.tick_params(labelsize=10)

#     fig.suptitle(title, fontsize=15, y=0.97)
#     fig.text(
#         0.5, 0.93,
#         "(1984-2014 compared to 1850–1880)",
#         ha="center", va="top", fontsize=10, color="dimgray"
#     )
#     plt.show()
 
    
def plot_seasonal_differences2(
    diff_maps, 
    vmin=-5, 
    vmax=5, 
    units="cm", 
    region=None, 
    region_mask=None,
    projection="robinson",
    title="Change in seasonal sea-level anomalies"
):
    import matplotlib.pyplot as plt
    import numpy as np
    import xarray as xr
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from matplotlib.colors import TwoSlopeNorm

    proj_dict = {
        "robinson": ccrs.Robinson(),
        "platecarree": ccrs.PlateCarree(),
        "platecarree_pacific": ccrs.PlateCarree(central_longitude=180),
        "northpolar": ccrs.NorthPolarStereo(),
        "southpolar": ccrs.SouthPolarStereo(),
        "mollweide": ccrs.Mollweide(),
        "mercator": ccrs.Mercator()
    }
    map_proj = proj_dict.get(projection.lower(), ccrs.Robinson())

    seasons = ["DJF", "MAM", "JJA", "SON"]
    titles = ["(a) DJF", "(b) MAM", "(c) JJA", "(d) SON"]

    fig, axes = plt.subplots(
    2, 2, figsize=(12, 6),
    subplot_kw={"projection": map_proj},
    dpi=150
    )

    # Adjust the space between panels
    fig.subplots_adjust(wspace=0.1, hspace=0.2, top=0.92, bottom=0.12)  # Slightly increased hspace for titles
    cmap = plt.cm.RdBu_r
    
    # Ensure region_mask is a DataArray
    if region_mask is not None:
        if isinstance(region_mask, xr.Dataset):
            # Use the 'mask' variable or another valid one, depending on your needs
            region_mask = region_mask["mask"]

    # -- Find zoom extent for the region mask --
    if region_mask is not None:
        mask_bool = region_mask.where(region_mask.notnull() & (region_mask != 0), drop=True)
        lat_sub = mask_bool.lat.values
        lon_sub = mask_bool.lon.values
        if mask_bool.size > 0:  # OPERATES ON A DATAARRAY NOW
            zoom_extent = [
                float(np.nanmin(lon_sub)),
                float(np.nanmax(lon_sub)),
                float(np.nanmin(lat_sub)),
                float(np.nanmax(lat_sub)),
            ]
        else:
            zoom_extent = [-180, 180, -90, 90]  # fallback
    elif region is not None:
        zoom_extent = region
    else:
        zoom_extent = [-180, 180, -90, 90]  # global

    # --- Compute symmetric color bound from region only ---
    color_bounds = []
    for s in seasons:
        data = diff_maps[s]['SDslc'] * 100  # Ensure SDslc exists
        if region_mask is not None:
            data_plot = data.where(region_mask)
        elif region is not None:
            lon_min, lon_max, lat_min, lat_max = region
            data_plot = data.sel(lon=slice(lon_min, lon_max), lat=slice(lat_min, lat_max))
        else:
            data_plot = data
        vmin_local = float(data_plot.min(skipna=True))
        vmax_local = float(data_plot.max(skipna=True))
        bound = max(abs(vmin_local), abs(vmax_local))
        color_bounds.append(bound)

    vmax_plot = max(color_bounds) if color_bounds else vmax
    vmin_plot = -vmax_plot

    for i, (ax, s, t) in enumerate(zip(axes.flat, seasons, titles)):
        data = diff_maps[s]['SDslc'] * 100  # Convert from meters to centimeters
        if region_mask is not None:
            data_plot = data.where(region_mask)
        elif region is not None:
            lon_min, lon_max, lat_min, lat_max = region
            data_plot = data.sel(lon=slice(lon_min, lon_max), lat=slice(lat_min, lat_max))
        else:
            data_plot = data

        norm = TwoSlopeNorm(vmin=vmin_plot, vcenter=0, vmax=vmax_plot)
        pcm = data_plot.plot(
            ax=ax,
            transform=ccrs.PlateCarree(),
            cmap=cmap,
            norm=norm,
            add_colorbar=False,
            add_labels=False
        )
        ax.set_title(t, fontsize=14, pad=6)
        ax.coastlines(linewidth=0.5)
        ax.add_feature(cfeature.LAND, facecolor="darkgrey", edgecolor="black", linewidth=0.2)
        ax.set_extent(zoom_extent, crs=ccrs.PlateCarree())
        gl = ax.gridlines(draw_labels=True, linewidth=0.2, color='gray', alpha=0.4)
        gl.top_labels = False
        gl.right_labels = False
        if ax not in [axes[0, 0], axes[1, 0]]:
            gl.left_labels = False
        if ax not in [axes[1, 0], axes[1, 1]]:
            gl.bottom_labels = False

    # # Colorbar
    # cbar_ax = fig.add_axes([0.25, 0.06, 0.5, 0.02])  # left, bottom, width, height
    # cbar = fig.colorbar(pcm, cax=cbar_ax, orientation='horizontal')
    # cbar.set_label(f"ΔSSLA ({units})", fontsize=14)
    # cbar.ax.tick_params(labelsize=10)

    
    # fig.suptitle(title, fontsize=15, y=0.97)
    # fig.text(
    #     0.5, 0.93,
    #     "(1984-2014 compared to 1850–1880)",
    #     ha="center", va="top", fontsize=10, color="dimgray"
    # )
    # plt.show()
    
    # Adjust subplot layout to reduce whitespace
    fig.subplots_adjust(wspace=0.1, hspace=0.1, top=0.92, bottom=0.12)  # Modify wspace, hspace, top, and bottom

    # Wide and lower colorbar
    cbar_ax = fig.add_axes([0.25, 0.06, 0.5, 0.02])  # Wide but lower
    cbar = fig.colorbar(pcm, cax=cbar_ax, orientation='horizontal')
    cbar.set_label(f"ΔSSLA ({units})", fontsize=12)
    cbar.ax.tick_params(labelsize=10)
    
    #Title placement
    fig.suptitle(title, fontsize=15, y=0.97)
    fig.text(
        0.5, 0.94,
        "(1984-2014 compared to 1850–1880)",
        ha="center", va="top", fontsize=10, color="dimgray"
    )
    plt.show()
    


mask_np = mask_3d.sel(region=0)
mask_sp = mask_3d.sel(region=1)
mask_na = mask_3d.sel(region=2)
mask_sa = mask_3d.sel(region=3)
mask_io = mask_3d.sel(region=4)  
mask_ar = mask_3d.sel(region=5)
mask_so = mask_3d.sel(region=6)

plot_seasonal_differences2(
    diff_maps, 
    region_mask=mask_np,
    projection="platecarree_pacific",
    title="North Pacific - Sea-Level Anomalies"
)    

plot_seasonal_differences2(
    diff_maps, 
    region_mask=mask_sp,
    projection="platecarree_pacific",
    title="South Pacific - Sea-Level Anomalies"
)    

plot_seasonal_differences2(
    diff_maps, 
    region_mask=mask_io,
    projection="mercator",
    # title="Indian Ocean - Sea-Level Anomalies"
)



#%%
'''
Here I will make time series of monthly seasonal anomalies for seperate ocean basins using the polygons
-function for monthly SLA
-take mean monthly anomalies for 1980-2014
-work with polygons
-compute basin monthly anomalies
-make subplots in one big plot
(-add boxplots per month)
'''
def monthly_anomalies_per_year(da):
    """
    Compute monthly sea-level anomalies per year.
    Each monthly anomaly = monthly mean (for that month & year)
                           − annual mean (Dec–Nov) for that year.

    """
    
    # December counts toward the next year
    time_index = da['time'].to_index()
    season_year = np.array([t.year + 1 if t.month == 12 else t.year for t in time_index])
    da = da.assign_coords(season_year=('time', season_year))

    # Compute monthly means
    month_list = np.arange(1, 13)
    monthly_means = []
    for m in month_list:
        sel = da.sel(time=da['time.month'] == m)
        mmean = sel.groupby('season_year').mean('time')
        mmean = mmean.rename({'season_year': 'year'})
        mmean = mmean.expand_dims(dim={'month': [m]})
        monthly_means.append(mmean)

    monthly = xr.concat(monthly_means, dim='month')

    # Compute annual mean for each year
    annual = da.groupby('season_year').mean('time').rename({'season_year': 'year'})

    # Subtract annual mean from each monthly mean
    anom = monthly - annual
    
    # Convert from meters to cm
    anomalies = anom * 100.0

    return anomalies

monthly_anoms = monthly_anomalies_per_year(SDslc)       #for each grid cell, each monthly anomaly  (in cm (see def!!))
monthly_anoms = monthly_anoms.sel(year=slice(1850, 2014)) # since 2015 was still in the dataset (only has dec values from 2014)
monthly_mean_1980_2014 = monthly_anoms.sel(year=slice(1980, 2014)).mean(dim='year') # Averages the monthly anomalies for each month, latitude, and longitude across years within that period.
monthly_mean_1850_1880 = monthly_anoms.sel(year=slice(1850,1880)).mean(dim='year')
#monthly_anoms.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\monthly_anoms.nc", format='NETCDF4')

#%% This code makes time series of monthly mean anomalies at a singular lat, lon (here I plot a point between Greenland and Iceland)

def _nearest_index(array, value):
    """Return index of nearest value in 1D numpy array."""
    return int(np.abs(array - value).argmin())

def _choose_lon_input(lon_input, lon_coords):
    """Adjust input lon to dataset convention (0-360 vs -180..180)."""
    lon_coords = np.asarray(lon_coords)
    if lon_coords.max() > 180:
        # dataset uses 0..360
        return lon_input % 360
    else:
        # dataset uses -180..180
        if lon_input > 180:
            return lon_input - 360
        if lon_input < -180:
            return (lon_input + 360)
        return lon_input

def plot_point_monthly_climatologies(monthly_mean_1850_1880,
                                     monthly_mean_1980_2014,
                                     lat, lon,
                                     label_early="1850-1880",
                                     label_recent="1980-2014",
                                     show_month_names=False,
                                     figsize=(8,4),
                                     savepath=None):
    
    # sanity
    if 'lat' not in monthly_mean_1850_1880.dims or 'lon' not in monthly_mean_1850_1880.dims:
        raise ValueError("monthly_mean_1850_1880 must have dims including 'lat' and 'lon'")
    if 'lat' not in monthly_mean_1980_2014.dims or 'lon' not in monthly_mean_1980_2014.dims:
        raise ValueError("monthly_mean_1980_2014 must have dims including 'lat' and 'lon'")

    monthly_mean_1850_1880, monthly_mean_1980_2014 = xr.align(
        monthly_mean_1850_1880, monthly_mean_1980_2014, join='outer', copy=False)

    # choose lon input according to dataset convention
    lon_input_1850 = _choose_lon_input(lon, monthly_mean_1850_1880['lon'].values)
    lon_input_1980 = _choose_lon_input(lon, monthly_mean_1980_2014['lon'].values)
    # find nearest index in each dataset (they should be same grid typically)
    ilay_1850 = _nearest_index(monthly_mean_1850_1880['lat'].values, lat)
    ilon_1850 = _nearest_index(monthly_mean_1850_1880['lon'].values, lon_input_1850)
    ilay_1980 = _nearest_index(monthly_mean_1980_2014['lat'].values, lat)
    ilon_1980 = _nearest_index(monthly_mean_1980_2014['lon'].values, lon_input_1980)

    pt_1850 = monthly_mean_1850_1880.isel(lat=ilay_1850, lon=ilon_1850, drop=True)
    pt_1980 = monthly_mean_1980_2014.isel(lat=ilay_1980, lon=ilon_1980, drop=True)

    if 'month' in pt_1850.coords:
        month_coord = np.asarray(pt_1850['month'].values).astype(int)
    elif 'month' in pt_1850.dims:
        month_coord = np.arange(1, pt_1850.sizes['month'] + 1)
    else:
        # fallback: assume length-12 months in order
        month_coord = np.arange(1, min(12, pt_1850.size) + 1)

    y_1850 = np.asarray(pt_1850.values).squeeze()
    y_1980 = np.asarray(pt_1980.values).squeeze()

    if y_1850.ndim != 1:
        if 'month' in pt_1850.dims:
            y_1850 = pt_1850.sel({d: slice(None) for d in pt_1850.dims}).values.squeeze()
            y_1850 = y_1850.reshape(-1)[:len(month_coord)]
        else:
            y_1850 = y_1850.reshape(-1)[:len(month_coord)]
    if y_1980.ndim != 1:
        if 'month' in pt_1980.dims:
            y_1980 = pt_1980.sel({d: slice(None) for d in pt_1980.dims}).values.squeeze()
            y_1980 = y_1980.reshape(-1)[:len(month_coord)]
        else:
            y_1980 = y_1980.reshape(-1)[:len(month_coord)]

    # Build plot
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(month_coord, y_1850, marker='o', linestyle='-', label=label_early)
    ax.plot(month_coord, y_1980, marker='s', linestyle='--', label=label_recent)
    ax.set_xticks(np.arange(1, len(month_coord)+1))
    if show_month_names:
        month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
        # If month_coord not exactly 1..12, map short
        labels = [month_names[m-1] if 1 <= m <= 12 else str(m) for m in month_coord]
        ax.set_xticklabels(labels)
    else:
        ax.set_xticklabels([str(int(m)) for m in month_coord])

    ax.set_xlabel("Month")
    ax.set_ylabel(getattr(pt_1850, 'units', 'SSLA (units)') if 'units' in pt_1850.attrs else "SSLA (cm)")
    ax.set_title(f"Monthly mean SSLA at (lat={lat:.2f}, lon={lon:.2f})")
    ax.grid(True)
    ax.legend()
    plt.tight_layout()

    # optionally save
    if savepath is not None:
        fig.savefig(savepath, dpi=200, bbox_inches='tight')

    # return also the actual lat/lon of the chosen grid cell
    lat_nearest = monthly_mean_1850_1880['lat'].values[ilay_1850]
    lon_nearest = monthly_mean_1850_1880['lon'].values[ilon_1850]
    return fig, ax, lat_nearest, lon_nearest

# for example a point between Greenland and Iceland
fig, ax, lat_n, lon_n = plot_point_monthly_climatologies(
    monthly_mean_1850_1880, monthly_mean_1980_2014, lat=-30.0, lon=200.0,
    label_early="1850-1880", label_recent="1980-2014",
    show_month_names=True, savepath="point_monthly_comparison.png")
print("plotted at nearest grid cell:", lat_n, lon_n)
plt.show()

# the point time series usually have more extreme values, it is correct that it is not similar range as mean anomaly in a basin 
# since it averages over the whole basin. shape is similar though 
#%%

def normalize_longitudes_to_180(da):
    
    lon = da['lon'] if 'lon' in da.coords else da.coords.get('longitude', None)
    if lon is None:
        return da
    if float(lon.max()) > 180:
        newlon = ((lon + 180) % 360) - 180
        da = da.assign_coords(lon=newlon).sortby('lon')
    return da

def compute_basin_monthly(da, mask_3d, region_names=None, lon_name='lon', lat_name='lat'):
    """
    Compute area-weighted basin-mean anomalies using a regionmask 3D mask.

    """
    # Normalize longitude
    da = normalize_longitudes_to_180(da)

    # time dimension
    time_dim = 'time' if 'time' in da.dims else ('month' if 'month' in da.dims else None)
    if time_dim is None:
        raise ValueError("Input must have a 'time' or 'month' dimension")

    # Area weights
    weights = np.cos(np.deg2rad(da[lat_name]))
    weights = weights.broadcast_like(da)

    # Region names
    regions = mask_3d.region.values
    if region_names is None:
        region_names = [str(r) for r in regions]

    basin_series = []  # will hold xarray basin time series

    # Compute basin means
    for i, reg_name in enumerate(region_names):
        mask = mask_3d.isel(region=i)              # (lat, lon)
        mask_full = mask.broadcast_like(da)        # (time, lat, lon)

        num = (da * weights * mask_full).sum(dim=(lat_name, lon_name))
        denom = (weights * mask_full).sum(dim=(lat_name, lon_name))

        basin_mean = num / denom                   # (time)
        basin_series.append(basin_mean)

    da_out = xr.concat(basin_series, dim="basin")
    da_out = da_out.assign_coords(basin=region_names)
    da_out.name = "basin_mean"
    return da_out

#pass mean monthly anomalies (this function only computes mean over basin, not the anomalies itself)
# this is the monthly mean anomaly per ocean basin (all months from all years, 7 columns (so no lat,lon))
basin_monthly = compute_basin_monthly(monthly_anoms, mask_3d, names) #SL_monthly = monthly_anoms when I saved it 

# computes the mean seasonal anomaly per basin per month (1,2,3,4 etc) -> averages over all month 1 over whole dataset
basin_clim = basin_monthly.mean(dim="year")  # shape: (basin, month)

flat_zero_years = []
for yr in basin_monthly.year.values:
    vals = basin_monthly.sel(basin='North Pacific', year=yr).values
    if np.allclose(vals, 0.0):
        flat_zero_years.append(yr)

print("Years with all-zero anomalies:", flat_zero_years)
#output: 2015 has all zero values
#monthly_anoms has all zero or nan for that year

#%% boxplot singular ocean basins 

def compute_monthly_boxplot_data(basin_monthly):
    
    basins = basin_monthly.basin.values
    months = basin_monthly.month.values

    boxplot_dict = {}
    for basin in basins:
        month_box_data = []
        for month in months:
            # Select all years for this basin & month
            vals = basin_monthly.sel(basin=basin, month=month).values
            month_box_data.append(vals)
        boxplot_dict[basin] = month_box_data
    return boxplot_dict, months


def plot_basin_seas_anom_boxpl(basin_clim, months, boxplot_data, basin_name):
    """
    Plot the mean cycle (line) + boxplot per month for one ocean basin.
    
    """
    # Get mean value for each month
    mean_vals = basin_clim.sel(basin=basin_name).values

    plt.figure(figsize=(8, 4))
    plt.boxplot(boxplot_data, positions=months, widths=0.5, patch_artist=True,
                boxprops=dict(facecolor='lightgrey', color='grey'),
                medianprops=dict(color='red'))
    plt.plot(months, mean_vals, marker='o', color='black', linewidth=2, label="Mean")
    plt.xlabel("Month")
    plt.ylabel("SLA (cm)")
    plt.title(f"Monthly mean SLA – {basin_name}")
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.xticks(months)
    plt.legend()
    plt.tight_layout()
    plt.show()

boxplot_dict, months = compute_monthly_boxplot_data(basin_monthly)

plot_basin_seas_anom_boxpl(
    basin_clim, months, boxplot_dict["North Pacific"], "North Pacific"
)

plot_basin_seas_anom_boxpl(
    basin_clim, months, boxplot_dict["Southern Ocean"], "Southern Ocean"
)

#%% subplots per ocean basins:  monthly anomalies and boxplots

def plot_basin_seas_anom_boxpl_subplots(basin_clim, months, boxplot_dict, ncols=3, figsize=(16,10), xlabel="Month", ylabel="SLA (cm)", suptitle="Monthly mean SLA in ocean basins"):
    """
    Subplot grid of mean seasonal cycle + boxplot per month across all basins.

    """
    basins = list(basin_clim.basin.values)
    nbas = len(basins)
    nrows = int(np.ceil(nbas / ncols))

    # For shared y-axis: get overall min/max from all boxes + means
    yall = []
    for basin in basins:
        yall.extend(np.concatenate(boxplot_dict[basin]))
        yall.extend(basin_clim.sel(basin=basin).values)
    ymin = np.min(yall)
    ymax = np.max(yall)
    pad = 0.05 * (ymax - ymin) if ymax != ymin else 1.0
    ylim = (ymin - pad, ymax + pad)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=True)
    axes = axes.ravel()

    for i, basin in enumerate(basins):
        ax = axes[i]
        mean_vals = basin_clim.sel(basin=basin).values
        box_data = boxplot_dict[basin]
        # Plot the boxplot for each month
        ax.boxplot(box_data, positions=months, widths=0.5, patch_artist=True,
                   boxprops=dict(facecolor='lightblue', color='blue'),
                   medianprops=dict(color='red'))
        # Plot the mean line
        ax.plot(months, mean_vals, marker='o', color='black', linewidth=2, label="Mean")
        ax.set_title(basin, fontsize=11)
        ax.set_xticks(months)
        ax.set_xlim(months[0], months[-1])
        ax.set_ylim(*ylim)
        ax.grid(True, linestyle='--', alpha=0.4)
        # Only label y axis on leftmost plots
        if i % ncols == 0:
            ax.set_ylabel(ylabel)
        else:
            ax.set_ylabel("")
        # Only label x axis on bottom row
        if i // ncols == nrows - 1:
            ax.set_xlabel(xlabel)
        else:
            ax.set_xlabel("")
        if i == 0:
            ax.legend(loc="upper right", fontsize=8)
    # Hide empty panels
    for j in range(nbas, len(axes)):
        axes[j].set_visible(False)
    if suptitle:
        fig.suptitle(suptitle, fontsize=15)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

plot_basin_seas_anom_boxpl_subplots(basin_clim, months, boxplot_dict, ncols=3)


#%% amplitude maps

period_start = 1850
period_end = 2015
season_order = ["DJF", "MAM", "JJA", "SON"]
varname = "SDslc"

# Build seasonal mean maps 
# seasonal_mean_period = {}
# for s in season_order:
#     ds = sla_full[s]
#     da = ds[varname]
#     seasonal_mean_period[s] = da.sel(year=slice(period_start, period_end)).mean(dim="year")

seasonal_mean_period = {}

for s in season_order:
    da = sla_full[varname].sel(season=s)
    seasonal_mean_period[s] = da.sel(year=slice(period_start, period_end)).mean(dim="year")
        
seasons_da = xr.concat([seasonal_mean_period[s] for s in season_order], dim="season")
seasons_da = seasons_da.assign_coords(season=season_order)

# Amplitude map 
range_map = seasons_da.max(dim="season") - seasons_da.min(dim="season")

# Recenter longitude to [-180,180) 
if "lon" in range_map.coords:
    lon_180 = ((range_map["lon"] + 180) % 360) - 180
    range_map = range_map.assign_coords(lon=lon_180).sortby("lon")

# extract arrays for plotting
lon = range_map["lon"].values
lat = range_map["lat"].values
data = range_map.values

# Print full absolute min/max
vals = data.ravel()
vals = vals[np.isfinite(vals)]
true_min = float(vals.min())
true_max = float(vals.max())
print(f"True min  = {true_min:.6f}")
print(f"True max  = {true_max:.6f}")

#  Compute 1st + 99th percentiles
p1, p99 = np.nanpercentile(vals, [1, 99])
print(f"1st percentile  = {p1:.6f}")
print(f"99th percentile = {p99:.6f}")

# Min/max after excluding 1–99% values ---
masked_vals = vals[(vals >= p1) & (vals <= p99)]
masked_min = float(masked_vals.min())
masked_max = float(masked_vals.max())
print(f"Masked min (within 1–99%) = {masked_min:.6f}")
print(f"Masked max (within 1–99%) = {masked_max:.6f}")  
#Masked min (within 1–99%) = 0.018130
#Masked max (within 1–99%) = 0.242496

# Choose color limits 
vmin, vmax = 0.0, 0.25  # these were min and max after excluding 1 and 99th percentile: always set these according to min/max!!
norm = colors.Normalize(vmin=vmin, vmax=vmax, clip=True)  # clip=True:  values outside are mapped to end colors

base_cmap = plt.get_cmap("viridis")
cmap = copy.copy(base_cmap)
top_color = cmap(1.0)
bottom_color = cmap(0.0)
cmap.set_over(top_color)    
cmap.set_under(bottom_color)

#plot
fig = plt.figure(figsize=(12, 6))
ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())

pcm = ax.pcolormesh(
    lon, lat, data,
    transform=ccrs.PlateCarree(),
    cmap=cmap,
    norm=norm,
    shading="auto"
)

ax.add_feature(cfeature.LAND, facecolor="lightgray")
ax.coastlines()
ax.set_title("(a) UKESM1-0-LL", fontsize=14)

gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="gray", alpha=0.6, linestyle="--")
gl.top_labels = False
gl.right_labels = False
gl.xlabel_style = {'size': 10}  # Longitude label font size
gl.ylabel_style = {'size': 10}  # Latitude label font size

cbar = fig.colorbar(pcm, orientation='horizontal', pad=0.05, fraction=0.06)
cbar.set_label("Seasonal SDSL Range (m)", fontsize=12)

try:
    cbar.formatter.set_useOffset(False)
except Exception:
    pass

cbar.ax.xaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
cbar.ax.tick_params(labelsize=10)

# Use tight layout and show
plt.tight_layout()
plt.show()

#%% phase plot
# Select period 
SL_9314 = SL_monthly.sel(year=slice(1993, 2014))

monthly_clim_full = SL_monthly["SDslc"].mean(dim="year")
monthly_clim = SL_9314["SDslc"].mean(dim="year")   # (month, lat, lon)

# Mask invalid grid cells (all months NaN)
valid_mask = monthly_clim_full.notnull().any(dim="month")
monthly_valid = monthly_clim_full.where(valid_mask)

# Fill NaNs with very small number
monthly_filled = monthly_valid.fillna(-1e10)

# Month of maximum
phase_idx = monthly_filled.argmax(dim="month")   # 0–11
phase_map = (phase_idx + 1).astype(int)          # convert to 1–12 months

# Recenter longitude 
lon = (((phase_map["lon"] + 180) % 360) - 180)
phase_map = phase_map.assign_coords(lon=lon).sortby("lon")

lat = phase_map["lat"].values
data = phase_map.values

# Plot with land overlay and smaller colorbar
fig = plt.figure(figsize=(10, 5))
ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())

pcm = ax.pcolormesh(
    phase_map["lon"], phase_map["lat"], phase_map.values,
    transform=ccrs.PlateCarree(),
    cmap="twilight_shifted",
    vmin=1, vmax=12,
    shading="auto",
    zorder=2
)

# Land overlay on top so land covers land pixels (zorder higher)
ax.add_feature(cfeature.LAND, facecolor="lightgrey", zorder=4)
ax.coastlines(zorder=5)

ax.set_title(f"Phase of Seasonal Cycle (Month of Maximum Sea Level)\n{period_start}–{period_end}")

cbar = fig.colorbar(pcm, orientation='horizontal', pad=0.05, fraction=0.06)
cbar.set_label("Months")
cbar.set_ticks(np.arange(1, 13))
cbar.set_ticklabels([str(m) for m in range(1, 13)])
cbar.ax.tick_params(labelsize=10)

plt.tight_layout()
plt.show()

#%% 
'''  
computing the linear trend (and the acceleration) of the trend for four seasons at given time period.
It computes the linear trend for each grid cell. 
Linear trend (deg=1, first derivative) and accelaration (deg=2, second derivative)
'''

def seasonal_trend(ds_or_da, start_year, end_year):
    """
    Compute linear trends (slope per year) for the four  seasons
    DJF, MAM, JJA, SON over the specified season-year range.

    - Accepts a dataset or datarray 
    - Handles DJF by mapping December -> next year so the winter (Dec Y-1, Jan Y, Feb Y)
      all have the same season_year = Y.
    """
    if isinstance(ds_or_da, xr.Dataset):
        if len(ds_or_da.data_vars) != 1:
            raise ValueError("Dataset contains multiple variables; pass a single DataArray")
        da = next(iter(ds_or_da.data_vars.values()))
    else:
        da = ds_or_da

    if da.name is None:
        da = da.rename("data")

    season_dict = {
        "DJF": [12, 1, 2],
        "MAM": [3, 4, 5],
        "JJA": [6, 7, 8],
        "SON": [9, 10, 11],
    }

    results = []
    time_index_full = da['time'].to_index()  # reuse once

    for season, months in season_dict.items():
        da_season = da

        # For DJF: map December -> next year so Dec(Y-1), Jan(Y), Feb(Y) -> season_year = Y
        if season == "DJF":
            season_year = np.where(time_index_full.month == 12,
                                   time_index_full.year + 1,
                                   time_index_full.year)
            da_season = da_season.assign_coords(season_year=('time', season_year))
        else:
            da_season = da_season.assign_coords(season_year=('time', da_season.time.dt.year.values))

        year_coord = da_season['season_year'].values
        month_coord = time_index_full.month  # np.ndarray
        mask = (
            (year_coord >= start_year) &
            (year_coord <= end_year) &
            np.isin(month_coord, months)
        )

        if mask.sum() == 0:
            warnings.warn(f"No data for season {season} in requested range; skipping")
            continue

        time_inds = np.nonzero(mask)[0]
        filtered = da_season.isel(time=time_inds)

        # Restore name if lost
        if filtered.name is None:
            filtered = filtered.rename(da.name or "data")

        # ((month % 12) - 1) / 12 yields Dec -> -1/12, Jan -> 0, Feb -> 1/12 for DJF season_year Y.
        time_index_f = filtered['time'].to_index()
        season_year_vals = filtered['season_year'].values
        time_year = season_year_vals + ((time_index_f.month % 12) - 1) / 12.0

        filtered = filtered.assign_coords(time_year=('time', time_year)).swap_dims({"time": "time_year"})

        if filtered.sizes.get('time_year', 0) < 2:
            warnings.warn(f"Not enough time points for season {season} to fit a slope; skipping")
            continue

        # Linear polyfit  
        fit = filtered.polyfit(dim="time_year", deg=1)

        coeff_varname = next(iter(fit.data_vars))
        slope = fit[coeff_varname].sel(degree=1)

        slope = slope.expand_dims(season=[season])

        orig_units = da.attrs.get("units") or getattr(da, "units", None)
        if orig_units:
            slope.attrs["units"] = f"{orig_units}/year"
        else:
            slope.attrs["units"] = "units/year"

        results.append(slope)

    if len(results) == 0:
        raise ValueError("No seasonal results produced (check input data and year range).")

    return xr.concat(results, dim="season")


############# acceleration ###################
def seasonal_acc(ds_or_da, start_year, end_year):
    """
    Compute quadratic acceleration for the four  seasons
    DJF, MAM, JJA, SON over the specified season-year range.

    - Accepts dataset or dataarray
    - Handles DJF by mapping December -> next year, so Dec(Y-1), Jan(Y), Feb(Y) => season_year = Y.
    - Returns seasonal acceleration with the new dimension.
    """
    if isinstance(ds_or_da, xr.Dataset):
        if len(ds_or_da.data_vars) != 1:
            raise ValueError("Dataset contains multiple variables; pass a single DataArray")
        da = next(iter(ds_or_da.data_vars.values()))
    else:
        da = ds_or_da

    # Ensure it has a name
    if da.name is None:
        da = da.rename("data")

    season_dict = {
        "DJF": [12, 1, 2],
        "MAM": [3, 4, 5],
        "JJA": [6, 7, 8],
        "SON": [9, 10, 11],
    }

    results = []
    time_index_full = da['time'].to_index()  # reuse once

    for season, months in season_dict.items():
        da_season = da

        # Map December to next year for DJF
        if season == "DJF":
            season_year = np.where(time_index_full.month == 12,
                                   time_index_full.year + 1,
                                   time_index_full.year)
            da_season = da_season.assign_coords(season_year=('time', season_year))
        else:
            da_season = da_season.assign_coords(season_year=('time', da_season.time.dt.year.values))

        year_coord = da_season['season_year'].values
        month_coord = time_index_full.month
        mask = (
            (year_coord >= start_year) &
            (year_coord <= end_year) &
            np.isin(month_coord, months)
        )

        if mask.sum() == 0:
            warnings.warn(f"No data for season {season} in requested range; skipping")
            continue

        time_inds = np.nonzero(mask)[0]
        filtered = da_season.isel(time=time_inds)

        if filtered.name is None:
            filtered = filtered.rename(da.name or "data")

        time_index_f = filtered['time'].to_index()
        season_year_vals = filtered['season_year'].values
        time_year = season_year_vals + ((time_index_f.month % 12) - 1) / 12.0

        filtered = filtered.assign_coords(time_year=('time', time_year)).swap_dims({"time": "time_year"})

        if filtered.sizes.get('time_year', 0) < 3:
            warnings.warn(f"Not enough time points for season {season} to fit acceleration; skipping")
            continue

        # Fit quadratic polynomial (degree=2) for acceleration
        fit = filtered.polyfit(dim="time_year", deg=2)

        # Retrieve the coefficient for degree=2  -> acceleration
        coeff_varname = next(iter(fit.data_vars))
        acceleration = fit[coeff_varname].sel(degree=2)

        acceleration = acceleration.expand_dims(season=[season])

        orig_units = da.attrs.get("units") or getattr(da, "units", None)
        if orig_units:
            acceleration.attrs["units"] = f"{orig_units}/year²"
        else:
            acceleration.attrs["units"] = "units/year²"

        results.append(acceleration)

    if len(results) == 0:
        raise ValueError("No seasonal results produced (check input data and year range).")

    return xr.concat(results, dim="season")

# compute linear trend (deg=1) during first 30 years
trend_first30 = seasonal_trend(SDslc, 1850, 1881)
print(trend_first30.min(skipna=True).item())
print(trend_first30.max(skipna=True).item())

# compute linear trend (deg=1) during last 30 years
trend_last30 = seasonal_trend(SDslc, 1945, 2015)
print(trend_last30.min(skipna=True).item())
print(trend_last30.max(skipna=True).item())

#compute linear trend during whole time period, seasonally (m/year)
trend_whole = seasonal_trend(SDslc, 1850,2015)

trend_whole_mm = trend_whole * 1000
print(trend_whole_mm.min(skipna=True).item())
print(trend_whole_mm.max(skipna=True).item())

#trend_whole_mm.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\trend_whole_mm.nc", format='NETCDF4')

#%%
def convert_year_month_to_time(ds):
    """
    Convert a dataset with dimensions (month, year, ...) to (time, ...).
    Expects 'month' and 'year' coordinate variables.
    """
    months = ds['month'].values
    years  = ds['year'].values

    # Build a time index for every (year, month):
    time = pd.to_datetime(
        [f"{y}-{m:02d}-01" for y in years for m in months]
    )

    # Reindex data so month is the fastest dimension:
    ds2 = ds.transpose("year", "month", "lat", "lon")

    # Stack into time
    ds_time = ds2.stack(time=("year", "month"))

    # Assign the datetime index
    ds_time = ds_time.assign_coords(time=("time", time))

    # Sort: (year, month) -> chronological order
    ds_time = ds_time.sortby("time")

    return ds_time

SL_monthly_new = convert_year_month_to_time(SL_monthly)

# now do this for seasonal monthly anomalies, to study trend in anomalies (bigger differences?)
trend_whole_anom = seasonal_trend(SL_monthly_new, 1850, 2015)  # in cm/month
accel_whole_anom = seasonal_acc(SL_monthly_new, 1850, 2015) # in cm/month2

#trend_whole_anom.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\trend_anom_SL.nc", format='NETCDF4')

# Find 1st and 99th percentile across all grid points
vmin_trend = trend_whole_anom.quantile(0.01)
vmax_trend = trend_whole_anom.quantile(0.99)

vmin_acc = accel_whole_anom.quantile(0.01)
vmax_acc = accel_whole_anom.quantile(0.99)

# Clip data for plotting
trend_anom_clipped = trend_whole_anom.clip(min=vmin_trend, max=vmax_trend)
#trend_anom_clipped.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\trend_anom_SL_clipped.nc", format='NETCDF4')
acc_anom_clipped = accel_whole_anom.clip(min=vmin_acc, max=vmax_acc)

#When you clip at the 1st and 99th percentiles: Roughly 1% of your data values (the lowest) will be set to the 1st percentile value.
# Roughly 1% of your data values (the highest) will be set to the 99th percentile value. The remaining 98% of values (those between the percentiles) are unchanged.

# SL_monthly in cm so multiply by 10 to get mm
trend_whole_anom_mm = trend_whole_anom * 10 # mm/year
trend_anom_clipped_mm = trend_anom_clipped * 10 #mm/year

# Assuming seasonal_acc is an xarray.DataArray with units in cm/year²
accel_whole_anom_mm = accel_whole_anom * 10  # Conversion from cm/year² to mm/year²
accel_whole_anom_mm.attrs["units"] = "mm/year²"  # Update units metadata
acc_anom_clipped_mm = acc_anom_clipped * 10 

# Minimum value
min_val = acc_anom_clipped_mm.min().item()
print("Minimum value:", min_val)

# Maximum value
max_val = acc_anom_clipped_mm.max().item()
print("Maximum value:", max_val)


trend_anom_clipped_mm.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\trend_anom_clipped_final.nc", format='NETCDF4')

# not clipped:
#Minimum value: -0.05582859756587363 cm/year 
#Maximum value: 0.033152972157668256

#clipped
#Minimum value: -0.1211253682023198 -> with below 1st percentile set to 1st percentile 
#Maximum value: 0.14100669132843743 -> without bpttom (both in mm/year)

# acceleration clipped
#Minimum value: -0.03211343991370868
#Maximum value: 0.0307037277596941

def print_max_min_per_season(da, label):
    """
    Prints the maximum and minimum values for each season in the given DataArray.
    
    Parameters:
    - da: xarray.DataArray (should have a 'season' dimension)
    - label: str (label to identify the dataset being printed)
    """
    print(f"\nMax and Min values for: {label}")
    for season in da['season'].values:
        season_data = da.sel(season=season)
        max_value = season_data.max().item()
        min_value = season_data.min().item()
        print(f"Season: {season} | Max: {max_value:.6f}, Min: {min_value:.6f}")

# Example usage for trend_anom_clipped_mm and seasonal_acc
print_max_min_per_season(trend_whole_anom_mm, "Trend (mm/year)")
print_max_min_per_season(accel_whole_anom_mm, "Acceleration (mm/year²)")

#%% Plotting the trend of SLC per season
'''
This creates seasonal maps of SLC trend (deg=1) for early and recent period.
'''

def plot_seasonal_maps(
    da,                      # xarray.DataArray with "season" coordinate
    title='',                # plot title (kept for compatibility)
    vmin=None, vmax=None,    # colorbar range
    vcenter=0,               # normalization center
    cmap_name="coolwarm",    # colormap
    levels=None,             # contour levels (unused but kept)
    projection=None,         # cartopy projection
    figsize=(14, 8),         # figure size
    dpi=150,                 # resolution
    colorbar_label='Trend (mm/year)', 
    fontsize=10,
    show=True,
    save_path=None,
    suptitle='plot'
):
    """
    Plot seasonal maps (DJF, MAM, JJA, SON) in a 2x2 layout.
    """

    import numpy as np
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.ticker import FormatStrFormatter
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    # Defaults
    if projection is None:
        projection = ccrs.Robinson(central_longitude=0)

    if vmin is None or vmax is None:
        raise ValueError("Please provide vmin and vmax for the normalization.")

    cmap = matplotlib.colormaps[cmap_name]
    norm = TwoSlopeNorm(vmin=float(vmin), vcenter=float(vcenter), vmax=float(vmax))

    # Setup figure
    fig, axes = plt.subplots(
        2, 2,
        figsize=figsize,
        dpi=dpi,
        subplot_kw={"projection": projection}
    )

    seasons = ["DJF", "MAM", "JJA", "SON"]

    for ax, season in zip(axes.flat, seasons):
        arr = da.sel(season=season).where(np.isfinite)

        pc = arr.plot(
            ax=ax,
            cmap=cmap,
            norm=norm,
            transform=ccrs.PlateCarree(),
            add_colorbar=False
        )

        ax.set_global()
        ax.add_feature(
            cfeature.LAND,
            zorder=100,
            edgecolor='k',
            linewidth=0.5,
            facecolor=[0.8, 0.8, 0.8]
        )
        ax.set_title(season, fontsize=fontsize)

    # Layout (reserve space for colorbar)
    fig.tight_layout(rect=[0, 0, 0.9, 0.93])
    fig.suptitle(suptitle, fontsize=15)

    # Colorbar
    cbar_ax = fig.add_axes([0.92, 0.25, 0.015, 0.5])
        
    cb = fig.colorbar(pc, cax=cbar_ax)
    cb.set_label(colorbar_label, fontsize=fontsize)
    cb.ax.tick_params(labelsize=fontsize)
    
    # Explicit ticks
    ticks = np.linspace(vmin, vmax, 13)
    cb.set_ticks(ticks)
    
    # FORCE formatter (xarray-safe way)
    cb.formatter = FormatStrFormatter('%.2f')
    cb.update_ticks()

    # Save
    if save_path is not None:
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')

    if show:
        plt.show()

    return fig, axes


# plot_first30 = plot_seasonal_maps(da=trend_first30, title= 'Rate of SLC 1850-1880 (deg=1)')
plot_first30 = plot_seasonal_maps(da=trend_first30, vmin=-0.008, vmax=0.008, title = '1850-1880 - Rate of SLC ')
plot_last30 = plot_seasonal_maps(da=trend_last30, vmin=-0.008, vmax=0.008, title = '1985-2014 - Rate of SLC ')
plot_whole = plot_seasonal_maps(da=trend_whole_mm,vmin=-2, vmax=2, title='Sasonal sea-level trends (1850-2014)')
plot_anom = plot_seasonal_maps(da=trend_anom_clipped_mm, vmin=-15, vmax=15,colorbar_label='Trend (mm/year)', suptitle = 'Trends in seasonal sea-level anomalies (1850-2014)')
plot_anom_no_extremes = plot_seasonal_maps(da=trend_anom_clipped, vmin=-0.015, vmax=0.015,colorbar_label='Trend (m/year)', suptitle = 'Trends in seasonal sea-level anomalies (1850-2014)')
plot_trend_final = plot_seasonal_maps(da=trend_anom_clipped_mm, vmin=-0.15, vmax=0.15, colorbar_label='Trend (mm/year)', suptitle = 'Trends in seasonal sea-level anomalies (1850-2014) - final' )
plot_trend_final = plot_seasonal_maps(da=trend_whole_anom_mm, vmin=-0.60, vmax=0.60, colorbar_label='Trend (mm/year)', suptitle = 'Trends in seasonal sea-level anomalies (1850-2014)' )
plot_acceleration = plot_seasonal_maps(da=acc_anom_clipped_mm, vmin=-0.03, vmax = 0.03, colorbar_label="Acceleration (mm/year²)", suptitle = 'Acceleration in seasonal sea-level anomalies (1850-2014)')
#%% Map of location of extreme SLA trends 

vmin = trend_whole_anom.quantile(0.01, skipna=True).item()
vmax = trend_whole_anom.quantile(0.99, skipna=True).item()

outliers = trend_whole_anom.where(
    (trend_whole_anom <= vmin) | (trend_whole_anom >= vmax)
)
if 'season' in outliers.dims:
    outliers = outliers.max(dim='season', skipna=True)

sign_map = xr.where(outliers > 0, 1,
            xr.where(outliers < 0, -1, np.nan))

import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import ListedColormap, BoundaryNorm

# Bright, unambiguous colors
cmap = ListedColormap(['#4575b4', '#d73027'])
norm = BoundaryNorm([-1.5, 0, 1.5], cmap.N)

fig = plt.figure(figsize=(10, 5), dpi=150)
ax = plt.axes(projection=ccrs.Robinson())

sign_map.plot(
    ax=ax,
    transform=ccrs.PlateCarree(),
    cmap=cmap,
    norm=norm,
    add_colorbar=False
)

ax.set_global()
ax.add_feature(cfeature.LAND, facecolor='lightgray', edgecolor='k', linewidth=0.3)
ax.set_title('Extreme SLA trends')

handles = [
    mpatches.Patch(color='#4575b4', label=r'$\leq 1\%$'),
    mpatches.Patch(color='#d73027', label=r'$\geq 99\%$'),
]
ax.legend(handles=handles, loc='lower right')

plt.show()
