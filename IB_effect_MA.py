# -*- coding: utf-8 -*-
"""
Created on Wed Oct 29 15:28:12 2025
@author: merle

"""
# load packages
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt 
from cartopy import crs as ccrs
import pandas as pd
import cartopy.feature as cfeature
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.animation import FuncAnimation

#loading definitions from other files
import sys
sys.path.append(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Scripts\Code_introduction")

from my_functions import seasonal_trend 

#%% load data
path4 = 'C:/Users/merle/Coding_python/Projects/Thesis_2025/Data/Outputs/SDslc_ds.nc'
path5 = 'C:/Users/merle/Coding_python/Projects/Thesis_2025/Data/Raw_data/zos_Omon_UKESM1-0-LL_historical_r1i1p1f2_gn_185001-201412_dedrifted_0mean_1deg_ibe.nc'
path6 = 'C:/Users/merle/Coding_python/Projects/Thesis_2025/Data/Raw_data/zostoga_Omon_UKESM1-0-LL_historical_r1i1p1f2_gm_185001-201412_dedrifted.nc'
path7 = 'C:/Users/merle/Coding_python/Projects/Thesis_2025/Data/Raw_data/psl_Amon_UKESM1-0-LL_historical_r1i1p1f2_gn_185001-194912.nc'
path8 = 'C:/Users/merle/Coding_python/Projects/Thesis_2025/Data/Raw_data/psl_Amon_UKESM1-0-LL_historical_r1i1p1f2_gn_195001-201412.nc'
path9 = 'C:/Users/merle/Coding_python/Projects/Thesis_2025/Data/Raw_data/mask_land.nc'

ds4 = xr.open_dataset(path4)        # SDslc
ds5 = xr.open_dataset(path5)          #zos
ds6 = xr.open_dataset(path6)        #zostoga
ds7 = xr.open_dataset(path7)        # psl part 1
ds8 = xr.open_dataset(path8)        #psl part 2
ds9 = xr.open_dataset(path9)       #land mask 

#%% loading datasets created in this script
psl = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\psl_merged.nc")
IB_monthly_data = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\IB_monthly_mask.nc")
IB_seasonal_data = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\IB_seasonal_anomalies.nc")
SL_monthly = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\monthly_anoms.nc") # in cm

#run only these two for plotting seasonal trends. Data above is for computing trends. 
trend_anom_clipped_final =  xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\trend_anom_clipped_final.nc") # sl trend through anomalies mm/year
IB_trend_anom_clipped_mm = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\trend_anom_clipped_mm.nc") # mm/year

#%% 
'''
Here I merged two psl datasets to one and saved it to data output folder.
'''
# join='outer' will create union of coords; missing variable/time combos become NaN
# psl = xr.concat([ds7, ds8], dim="time", join="outer", combine_attrs="override")
# psl = psl.sortby("time")        # in Pa: standard atmospheric pressure in Pascals (~101,325 Pa). 1 mbar = 100 Pa.

# # collapse duplicates if any:
# psl = psl.groupby("time").first()

# psl.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\psl_merged.nc", format='NETCDF4')

#%%
# check data at different steps in computation 

def quickplot(data, title="Data Map", cmap="viridis"):
    plt.figure(figsize=(10, 5))
    ax = plt.subplot(1, 1, 1, projection=ccrs.Robinson())
    data_plot = data.isel(time=0) if 'time' in data.dims else data  # Pick first timestep if time exists
    im = ax.pcolormesh(
        data_plot['lon'], data_plot['lat'], data_plot.values,
        transform=ccrs.PlateCarree(),
        cmap=cmap
    )
    ax.coastlines()
    plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.05)
    plt.title(title)
    plt.show()
    
#### computation of inverse barometer effect ####
# Constants

rho = 1025.0    # in kg/m3
g = 9.81        # in m/s2
fill = 9.96921e36

press = psl["psl"]   

# regridding land mask
land_mask = ds9["land_mask"]  
print(np.unique(land_mask.values)) # should be two values (true, false or 0,1 etc.)
ocean_mask = ~land_mask   # True = ocean, False = land
ocean_mask.name = "ocean_mask"
ocean_mask = (land_mask == 0)
print(np.unique(ocean_mask.values))  #now true,false (only true at first)

quickplot(data=ocean_mask, title="Ocean mask")

#ocean_mask is True where there is ocean (1); False where there is land (0).
#ocean_mask.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\ocean_mask.nc")
# Interpolate press to the land mask grid, instead of the mask to the press grid

# Reindex press to mask's coordinates
# pressure (psl) has lat = -90 - 90 and lon = 0.9 - 359.1, land_mask has lat = -90 - 90 and lon = 0 - 359
# type psl.coords in console
press_new = press.interp(lat=land_mask['lat'], lon=land_mask['lon'])  # Linear interpolation

# #set to -180/180 (to avoid white line at 0 E) 
# lon = press_new['lon']
# lon_fixed = ((lon + 180) % 360) - 180
# press_new = press_new.assign_coords(lon=lon_fixed)
# press_new = press_new.sortby('lon')

# # Ocean mask (True = ocean, False = land), using mask values
# ocean_mask = (land_mask == 0)

# Replace fill values with NaN -> almost none
press_new = xr.where(np.isclose(press_new, fill), np.nan, press_new)
press_new = press_new.astype("float64")

check1 = quickplot(data=press_new, title='pressure before masking (press_new)')

# Build cos(lat) weights for new grid
coslat_1d = xr.DataArray(
    np.cos(np.deg2rad(land_mask['lat'].values)),
    coords={'lat': land_mask['lat']},
    dims=['lat'],
    name='coslat'
)

spatial_template = press_new.isel(time=0)
weights = coslat_1d * xr.ones_like(spatial_template)
weights.name = "weights"

# Mask land: where pressure at first time is NaN -> set weight to 0
weights = weights.where(ocean_mask, other=0.0)
press_new = press_new.where(ocean_mask)

check1 = quickplot(data=press_new, title='pressure after masking (press_new)')

# Align coords
weights, press_new = xr.align(weights, press_new, join='inner')

# Calculate global mean pressure time series using weights
global_mean_psl = press_new.weighted(weights).mean(dim=("lat", "lon"))

# Monthly anomalies
psl_anom_monthly = press_new - global_mean_psl

check4 = quickplot(data=psl_anom_monthly, title='monthly anomalies of pressure')

#now I use the following equation for computing the Inverse Barometer effect:
# 'pa (press) is the spatiotemporally varying atmospheric pressure at sea level, pa(t) (global_mean_psl) its mean over the ocean, ρ the density of
# sea water (1025 kg/m3) (rho) and g the gravitational constant (9.81 m/s2) (g).
#first substract (pressure at each grid cell) with (global mean pressure) to get anomaly

# Compute global mean pressure time series
# compute the ocean-area-weighted global mean pressure at each time step, since weights
# = 0 over land, the mean is indeed over ocean only.

# Inverse barometer effect (m)
IB_monthly = -psl_anom_monthly / (rho * g)  # in meters
IB_monthly.attrs.update({
    "long_name": "Inverse Barometer effect (cos(lat) weighted)",
    "units": "m",
    "description": "Local sea-level response to air pressure anomalies (using cos(lat) weights)"
})

quickplot(data=IB_monthly, title="Inverse Barometer Effect (Masked)")

print("Pressure min (Pa):", press_new.min().values)
print("Pressure max (Pa):", press_new.max().values)

print("IB min (m):", IB_monthly.min().values)
print("IB max (m):", IB_monthly.max().values)


# Seasonal & annual
IB_annual_mean = IB_monthly.groupby("time.year").mean(dim="time")
IB_seasonal = IB_monthly.groupby("time.year").apply(
    lambda x: x.groupby("time.season").mean(dim="time")
)
IB_seasonal_anom = IB_seasonal - IB_annual_mean

IB_seasonal_max = IB_seasonal.max(dim="year")
IB_seasonal_min = IB_seasonal.min(dim="year")

data_DJF = IB_seasonal_anom.sel(season="DJF").isel(year=0)
data_JJA = IB_seasonal_anom.sel(season="JJA").isel(year=99)

quickplot(data_DJF, title='DJF in 1850 (seasonal anom IB)')
quickplot(data_JJA, title='JJA in 1950 (seasonal anom IB)')

# Save new datasets of monthly and seasonal anomalies 
#IB_seasonal_anom.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\IB_seasonal_anomalies.nc", format='NETCDF4')
IB_monthly.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\IB_monthly_mask.nc", format='NETCDF4')

print("✅ Computed monthly and seasonal IB anomalies on mask grid (cos(lat) weighted).")

### checks ###

#check ocean mask
print(np.unique(np.isnan(press_new.isel(time=0))))  # Should be [True, False]
# Should show True for land points, False for ocean -> correct

print("Min:", IB_monthly_data.min().values)
print("Max:", IB_monthly_data.max().values)

#%% checking magnitude of IB effect

lat_point = 5.0  # example latitude
lon_point = 5.0  # example longitude

lat_idx = abs(IB_monthly_data['lat'] - lat_point).argmin().item()
lon_idx = abs(IB_monthly_data['lon'] - lon_point).argmin().item()

# Extract time series at this grid point
ib_series = IB_monthly_data[:, lat_idx, lon_idx] # shape: time
psl_series = psl['psl'][:, lat_idx, lon_idx]

# Convert psl to mbar (instead of Pa)
psl_mbar = psl_series / 100

# Compute theoretical IB effect: 1 mbar drop = +0.01 m sea level rise
psl_anom = psl_mbar - psl_mbar.mean()      # deviation from mean
ib_theory = -psl_anom * 0.01               # expected sea level anomaly from IB effect

time_pd = pd.to_datetime([str(t) for t in ib_series['time'].values])

# Plot both time series
plt.figure(figsize=(10,5))
plt.plot(time_pd, ib_series, label='IB_monthly (m)')
plt.plot(psl_series['time'], ib_theory, label='-Δpsl (mbar) × 0.01 = IB_theory (m)')
plt.legend()
plt.title(f"IB Effect and Pressure at lat={lat_point}, lon={lon_point}")
plt.ylabel("Sea level (m)")
plt.show()

# Print values for inspection
print("First 5 IB_monthly values (m):", ib_series.values[:5])
print("First 5 IB_theory values (m):", ib_theory.values[:5])

print("Min:", IB_monthly_data.min().item())
print("Max:", IB_monthly_data.max().item())

print("Min:", ib_theory.min().item())
print("Max:", ib_theory.max().item())

#%% seasonal trend (same method as seasonal trend through sea level anomalies)

#IB_monthly_data in m, so trend in m/year 
IB_trend_anom = seasonal_trend(IB_monthly_data, 1850, 2015)

#1st and 99th percentile across all grid points
vmin_trend = IB_trend_anom.quantile(0.01)
vmax_trend = IB_trend_anom.quantile(0.99)

# Clip data for plotting
trend_anom_clipped = IB_trend_anom.clip(min=vmin_trend, max=vmax_trend)

# Ib_monthly in m/year so multiply by 1000 to get mm
trend_anom_clipped_mm = trend_anom_clipped * 1000 #mm/year
IB_trend_anom_mm = IB_trend_anom * 1000 # mm/year

# max and min value
min_val = IB_trend_anom_mm.min().item()
print("Minimum value:", min_val)
max_val = IB_trend_anom_mm.max().item()
print("Maximum value:", max_val)

# clipped:
# Minimum value: -0.17282993839607524
# Maximum value: 0.3364914065502495

# #normal:
# Minimum value: -0.2856745473082498
# Maximum value: 0.431133546401348

#trend_anom_clipped_mm.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\trend_anom_clipped_mm.nc", format='NETCDF4')

#%% In this code I create 4-panel seasonal plot for SL trend (shading) and IB trend (contour) 

def lon_360_to_180(da):
    lon = da['lon']
    lon_new = ((lon + 180) % 360) - 180
    return da.assign_coords(lon=lon_new).sortby('lon')

def extract_slope_from_polyfit(ds):
 
    varname = 'polyfit_coefficients'
    da = ds[varname]
    if 'degree' in da.dims:
        slope = da.sel(degree=1)
    else:
        slope = da
    return slope

# Extract slope for SLA and IB trends
sla_slope1 = extract_slope_from_polyfit(trend_anom_clipped_final)  # units: mm/year
ib_slope1 = extract_slope_from_polyfit(IB_trend_anom_clipped_mm)  # units: mm/year

# Convert longitude coordinates from 0–360 to -180–180
sla_slope = lon_360_to_180(sla_slope1)
ib_slope = lon_360_to_180(ib_slope1)

# max and min value
min_val = ib_slope.min().item()
print("Minimum value:", min_val)
max_val = ib_slope.max().item()
print("Maximum value:", max_val)
#Minimum value: -0.17282993839607524
#Maximum value: 0.3364914065502495

season_order = ['DJF', 'MAM', 'JJA', 'SON']

season_labels = {
    'DJF': '(A) DJF',
    'MAM': '(B) MAM',
    'JJA': '(C) JJA',
    'SON': '(D) SON',
}

# Colorbar range and colormap
vmin, vmax = -0.20, 0.20  # mm/year
cmap = plt.get_cmap("RdBu_r")
norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
cmap.set_bad("lightgray")  # Color for NaNs (land)

contour_levels = [-0.3, -0.2, -0.15, -0.10, 0.0, 0.10, 0.15, 0.20, 0.30]

# make 4 panel figure 
fig, axes = plt.subplots(2, 2, figsize=(16, 10),  
                         subplot_kw={'projection': ccrs.Robinson()})  
axes = axes.ravel()

fig.subplots_adjust(top=0.93)   

for ax, season in zip(axes, season_order):
    # Select seasonal arrays ( season, lat, lon) -> (lat, lon)
    sla_da = sla_slope.sel(season=season)
    ib_da = ib_slope.sel(season=season)

    im = sla_da.plot(
        ax=ax,
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        norm=norm,
        add_colorbar=False,
        add_labels=False,
        zorder=1,
    )

    # Overlay IB contours 
    lon = sla_da['lon'].values
    lat = sla_da['lat'].values
    LON, LAT = np.meshgrid(lon, lat)

    # IB values 
    Z = ib_da.values

    # # Draw dashed contours 
    # cs = ax.contour(
    #     LON, LAT, Z,
    #     levels=contour_levels,
    #     colors=['0.5', 'k', '0.5'],
    #     linestyles=['--', '-', '--'],
    #     linewidths=[0.6, 1.2, 0.6],
    #     transform=ccrs.PlateCarree(),
    #     zorder=3
    # )
    
    cs = ax.contour(
        LON, LAT, Z,
        levels=contour_levels,
        colors='k',
        linestyles=['-' if lev == 0 else '--' for lev in contour_levels],
        linewidths=0.8,
        transform=ccrs.PlateCarree(),
        zorder=3
    )

    # Add contour label only for zero
    #ax.clabel(cs, levels=[0], fmt='%.1f', fontsize=8, inline=True)
    
    # Label every other contour level (+ zero explicitly)
    ax.clabel(cs, levels=cs.levels[::2], fmt='%.1f', fontsize=8, inline=True, inline_spacing=10)
    ax.clabel(cs, levels=[0], fmt='0.0', fontsize=9, colors='black')
    #ax.clabel(cs, levels=[-0.2], fmt='-0.2', fontsize=7, colors='black')

    # Add map features
    ax.coastlines(linewidth=0.5)
    ax.add_feature(cfeature.LAND, facecolor='lightgray', edgecolor='none', zorder=100)
    ax.set_global()
    ax.set_title(season_labels[season], fontsize=16, pad=6)

# # Adjust layout & colorbar
# fig.subplots_adjust(bottom=0.12, top=0.92, wspace=0.04, hspace=0.09)

# # Horizontal colorbar
# #cbar_ax = fig.add_axes([0.22, 0.06, 0.56, 0.02])  # [left, bottom, width, height] in figure coords
# cbar_ax = fig.add_axes([0.25, 0.06, 0.5, 0.02])  # Adjust position

# sm = ScalarMappable(norm=norm, cmap=cmap)
# sm.set_array([])
# cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
# cbar.set_label("Sea level trend (mm/year)", fontsize=14)
# cbar.set_ticks(np.linspace(vmin, vmax, 5))
# cbar.ax.tick_params(labelsize=12)

# # cbar_ax = fig.add_axes([0.25, 0.06, 0.5, 0.02])  # Adjust position
# # cbar = fig.colorbar(cs, cax=cbar_ax, orientation="horizontal", label="IB trends (mm/year)")
# # ticks = np.linspace(vmin, vmax, 7)   # Create evenly spaced ticks
# # cbar.set_ticks(ticks)
# # cbar.ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))  # Format tick labels as two decimals

# # Adjust layout and add title
# plt.tight_layout(rect=[0, 0.04, 1, 0.96])

# fig.suptitle("Seasonal Sea Level Trend (shading) with IB Trend Contours (zero line emphasized)", fontsize=16, y=0.97)
# plt.show()

# Adjust layout & colorbar
fig.subplots_adjust(bottom=0.12, top=0.92, wspace=0.04, hspace=0.09)

# Horizontal colorbar
cbar_ax = fig.add_axes([0.25, 0.06, 0.5, 0.02])  # Adjust position

sm = ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])
cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
cbar.set_label("Sea level trend (mm/year)", fontsize=15)  # Enlarged scale title
cbar.set_ticks(np.linspace(vmin, vmax, 5))
cbar.ax.tick_params(labelsize=12)  # Enlarged tick labels

# Modify subtitle font size and padding for subplots
for ax, season in zip(axes, season_order):
    ax.set_title(season_labels[season], fontsize=20, pad=10)  # Larger text for subtitles
    ax.coastlines(linewidth=0.5)
    ax.add_feature(cfeature.LAND, facecolor='lightgray', edgecolor='none', zorder=100)
    ax.set_global()

# Remove the figure title
# fig.suptitle("Seasonal Sea Level Trend (shading) with IB Trend Contours (zero line emphasized)", fontsize=16, y=0.97)
plt.tight_layout(rect=[0, 0.04, 1, 0.96])

plt.show()

#%% make a video of data to study changes in patterns

IB_annual_mean = IB_monthly_data.groupby("time.year").mean(dim="time")
IB_annual = IB_annual_mean
years = IB_annual_mean['year'].values

#Choose number of frames
n_frames = 50
years_to_plot = np.linspace(years.min(), years.max(), n_frames, dtype=int)

# Find nearest years
years_idx = [np.argmin(abs(years - y)) for y in years_to_plot]
frames = [years[i] for i in years_idx]

# Create animation
fig, ax = plt.subplots(figsize=(8,5), subplot_kw=dict(projection=ccrs.Robinson()))

def update(year):
    ax.clear()
    arr = IB_annual.sel(year=year)
    plot_title = f"Mean IB Effect, Year {year}"
    vmin = float(IB_annual.min())
    vmax = float(IB_annual.max())
    vext = max(abs(vmin), abs(vmax))
    vmin, vmax = -vext, vext
    levels = np.linspace(vmin, vmax, 9)
    cmap = plt.get_cmap("RdBu_r")
    from matplotlib.colors import TwoSlopeNorm
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
    pc = ax.pcolormesh(
        arr['lon'], arr['lat'], arr,
        cmap=cmap, norm=norm,         # <<<< Fix is here!
        transform=ccrs.PlateCarree()
    )
    ax.set_global()
    ax.set_title(plot_title, fontsize=10)
    cp = ax.contour(arr['lon'], arr['lat'], arr, colors='k', levels=levels, linestyles='dashed', linewidths=0.5, transform=ccrs.PlateCarree())
    ax.clabel(cp, inline=True, fontsize=8, colors='k', use_clabeltext=True, fmt='%1.1f')
    return [pc, cp]

ani = FuncAnimation(fig, update, frames=frames, blit=False, repeat=False)

# Save animation as mp4 or GIF
# Requires ffmpeg for mp4, pillow for gif
#ani.save(r'C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\IB_seasonal_anomalies.mp4', writer="ffmpeg", dpi=150)# Or, for gif:

plt.close(fig)
