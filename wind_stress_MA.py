# -*- coding: utf-8 -*-
"""
Created on Mon Dec  1 19:01:35 2025
@author: merle
In this file I process wind stress data and compute trends over wind stress anomalies.

"""
#import packages
import numpy as np
import matplotlib.pyplot as plt # these for plotting
from cartopy import crs as ccrs  
import xarray as xr
import cartopy.feature as cfeature
import xesmf as xe
from matplotlib.ticker import FormatStrFormatter

#load data -> load data as netCDF in xarray
path1 = 'C:/Users/merle/Coding_python/Projects/Thesis_2025/Data/Raw_data/tauu_Amon_UKESM1-0-LL_historical_r1i1p1f2_gn_185001-194912.nc'
path2 = 'C:/Users/merle/Coding_python/Projects/Thesis_2025/Data/Raw_data/tauu_Amon_UKESM1-0-LL_historical_r1i1p1f2_gn_195001-201412.nc'
path3 = 'C:/Users/merle/Coding_python/Projects/Thesis_2025/Data/Raw_data/tauv_Amon_UKESM1-0-LL_historical_r1i1p1f2_gn_185001-194912.nc'
path4 = 'C:/Users/merle/Coding_python/Projects/Thesis_2025/Data/Raw_data/tauv_Amon_UKESM1-0-LL_historical_r1i1p1f2_gn_195001-201412.nc'
path9 = 'C:/Users/merle/Coding_python/Projects/Thesis_2025/Data/Raw_data/mask_land.nc'

tauu_first = xr.open_dataset(path1)    
tauu_second = xr.open_dataset(path2) 
tauv_first = xr.open_dataset(path3) 
tauv_second = xr.open_dataset(path4) 
land_mask = xr.open_dataset(path9)

#sea level data
SL_trends = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\trends_season_win10.nc") 
SL_monthly = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\monthly_anoms.nc")   
trend_seas_sl = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\trend_whole_mm.nc")  #mm/year !! seasonal trends in sl 
trend_anom_sl = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\trend_anom_SL.nc")  #m/year -> seasonal trend in anom sl
trend_anom_sl_clipped = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\trend_anom_SL_clipped.nc")  #m/year -> seasonal trend in anom sl clipped
SL_trend_annual = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\SL_trend_mmyear.nc")  #mm/year -> annual trend in sl
ocean_mask =  xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\ocean_mask.nc")

detrended_sl = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\detrended_monthly_sl.nc") #m/year 
# each value tells you the slope (trend in m/year) for that particular month, across all years. (so 12 values per grid cell)
#detrended_full = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\slope_full.nc") #m/year 

# after 15/12
trend_anom_clipped_final =  xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\trend_anom_clipped_final.nc") # mm/year
tau_mag_seas_anom =  xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\mag_seasonal_anom.nc") # mm/year

#%% grouping seasons in monthly detrended sea level data

# Define the seasons explicitly as month lists
season_dict = {
    "DJF": [12, 1, 2],
    "MAM": [3, 4, 5],
    "JJA": [6, 7, 8],
    "SON": [9, 10, 11],
}

seasonal_list = []

for season, months in season_dict.items():
    # select the months belonging to this season
    ds_season = detrended_sl.sel(month=months)
    # take mean over the month dimension
    ds_season_mean = ds_season.mean(dim="month")
    # assign season coordinate
    ds_season_mean = ds_season_mean.expand_dims("season")
    ds_season_mean = ds_season_mean.assign_coords(season=[season])
    seasonal_list.append(ds_season_mean)

# concatenate along the new season dimension
trend_seas_sl = xr.concat(seasonal_list, dim="season")

# Now shape is (season=4, lat, lon)
print(trend_seas_sl)

trend_seas_sl_mm = trend_seas_sl * 1000

# Update the units attribute for all data variables in the Dataset
for var in trend_seas_sl_mm.data_vars:
    trend_seas_sl_mm[var].attrs['units'] = 'mm/year'

# Now trend_seas_sl_mm has the same shape (season, lat, lon)
# but in mm/year
print(trend_seas_sl_mm)

#this is the new dataset of seasonal sea level trends (so four trend values per gridcell).
#after the trend was computed, the long term trend was removed.

#%% 
tauu = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\tauu.nc") #created after merging
tauv = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\tauv.nc") #created after merging
#%% create regridded wind stress datasets (or only run tauu, tauv above)
#merge into one
tauu = xr.concat([tauu_first, tauu_second], dim="time", join="outer", combine_attrs="override")
tauu = tauu.sortby("time") # sorts by time
tauu = tauu.groupby("time").first() # collapses duplicates (but there are none)

tauv = xr.concat([tauv_first, tauv_second], dim="time", join="outer", combine_attrs="override")
tauv = tauv.sortby("time") # sorts by time
tauv = tauv.groupby("time").first() # collapses duplicates (but there are none)

#check coordinate system: not a regular 1 degree grid, but a Gaussian grid 
print(tauu.coords)
print(tauv.coords)

#regridding to (181, 360)-> (-90,90) (0,360)

# Define the 1-degree target grid
lat_out = np.arange(-90, 91, 1)       # 181 latitudes: -90, -89, ..., 90
lon_out = np.arange(0, 360, 1)        # 360 longitudes: 0, 1, ..., 359

target_grid = xr.Dataset({
    'lat': (['lat'], lat_out),
    'lon': (['lon'], lon_out)
})

regridder = xe.Regridder(tauu, target_grid, "bilinear", periodic=True)
regridder_2 = xe.Regridder(tauv, target_grid, "bilinear", periodic=True)

# Apply the regridder
tauu_regrid = regridder(tauu)
tauv_regrid = regridder_2(tauv)

tauu_regrid.attrs = tauu_first.attrs 
tauu_regrid['tauu'].attrs = tauu_first['tauu'].attrs  # variable attrs
tauv_regrid.attrs = tauv_first.attrs 
tauv_regrid['tauv'].attrs = tauv_first['tauv'].attrs  # variable attrs

print(tauu_regrid.coords)
print(tauv_regrid.coords)

#save  datasets
#tauv_regrid.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\tauv.nc", format='NETCDF4')#cut off above 65 degrees
#tauu_regrid.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\tauu.nc", format='NETCDF4')

#check units -> in Pa = N/m2

#%% compute monthly anomalies 

def monthly_anomalies_dec_to_nov(da):
  
    time_index = da['time'].to_index()
    annual_year = np.where(time_index.month == 12, time_index.year + 1, time_index.year)
    da = da.assign_coords(annual_year=('time', annual_year))

    # compute annual mean for each annual_year 
    annual_mean = da.groupby('annual_year').mean(dim='time')

    anomalies = da.groupby('annual_year') - annual_mean

    return anomalies

# Apply to tauu and tauv
tauu_anom = monthly_anomalies_dec_to_nov(tauu['tauu'] if isinstance(tauu, xr.Dataset) else tauu)
tauv_anom = monthly_anomalies_dec_to_nov(tauv['tauv'] if isinstance(tauv, xr.Dataset) else tauv)

tauu_anom.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\tauu_anom.nc", format='NETCDF4')
tauv_anom.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\tauv_anom.nc", format='NETCDF4')
# now just run these two or seasonal trends, do not compute like code above 

global_max = tauu_anom.max().values
global_min = tauu_anom.min().values

global_max2 = tauv_anom.max().values
global_min2 = tauv_anom.min().values
print(global_max, global_min,global_max2, global_min2)

#%% compute seasonal anomalies tauu and tauv 

tauu_da = tauu["tauu"]
tauv_da = tauv["tauv"]

annual_year = xr.where(
    tauu_da.time.dt.month == 12,
    tauu_da.time.dt.year + 1,
    tauu_da.time.dt.year
)

tauu_da = tauu_da.assign_coords(
    annual_year=("time", annual_year.data)
)
tauv_da = tauv_da.assign_coords(
    annual_year=("time", annual_year.data)
)
# Annual mean for each year
tauu_annual_mean = tauu_da.groupby("annual_year").mean("time")
tauv_annual_mean = tauv_da.groupby("annual_year").mean("time")

# Seasonal means for each year
tauu_seasonal = tauu_da.groupby("annual_year").apply(
    lambda x: x.groupby("time.season").mean("time")
)

tauv_seasonal = tauv_da.groupby("annual_year").apply(
    lambda x: x.groupby("time.season").mean("time")
)

# Seasonal anomalies relative to that year's mean
tauu_seasonal_anom = tauu_seasonal - tauu_annual_mean
tauv_seasonal_anom = tauv_seasonal - tauv_annual_mean

tauu_seasonal_anom.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\tauu_seasonal_anom.nc", format='NETCDF4')
tauv_seasonal_anom.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\tauv_seasonal_anom.nc", format='NETCDF4')

#%%  
#compute seasonal anomalies magnitude wind stress
#tauu and tauv variables as defined above 

# Compute seasonal anomalies magnitude wind stress (tauu and tauv used as input)
tau_mag = np.sqrt(tauu_da**2 + tauv_da**2)  # Compute magnitude
tau_mag.name = "tau_mag"

# Assign annual year as coordinate
tau_mag = tau_mag.assign_coords(
    annual_year=("time", annual_year.data)
)

# Compute annual mean of magnitude
tau_mag_annual = tau_mag.groupby("annual_year").mean("time")

# Compute seasonal mean
tau_mag_seasonal = tau_mag.groupby(
    ["annual_year", "time.season"]
).mean("time")

# Compute seasonal anomalies relative to annual mean
tau_mag_seasonal_anom = tau_mag_seasonal - tau_mag_annual

#tau_mag_seasonal_anom.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\mag_seasonal_anom.nc", format='NETCDF4')

# Find max and min values for each season
max_mag = tau_mag_seasonal_anom.max
min_mag = tau_mag_seasonal_anom.min
print(max_mag, min_mag)

#%% 
#function to compute seasonal trends from monthly anomalies  

def seasonal_trends_from_monthly_anoms(u_anom, v_anom, seasons=['DJF','MAM','JJA','SON']):
 
    if not np.array_equal(u_anom['time'].values, v_anom['time'].values):
        raise ValueError("u_anom and v_anom must share identical time coordinates.")
    time_index = u_anom['time'].to_index()

    season_year = np.where(time_index.month == 12, time_index.year + 1, time_index.year)
    u = u_anom.assign_coords(season_year=('time', season_year))
    v = v_anom.assign_coords(season_year=('time', season_year))

    season_months = {'DJF':[12,1,2], 'MAM':[3,4,5], 'JJA':[6,7,8], 'SON':[9,10,11]}

    u_slist = []
    v_slist = []
    valid_seasons = []

    for s in seasons:
        months = season_months[s]

        time_inds = np.nonzero(np.isin(time_index.month, months))[0]
        if time_inds.size == 0:
            # no data for this season
            continue

        u_sel = u.isel(time=time_inds)
        v_sel = v.isel(time=time_inds)

        try:
            u_per_year = u_sel.groupby('season_year').mean(dim='time', skipna=True)
            v_per_year = v_sel.groupby('season_year').mean(dim='time', skipna=True)
        except Exception as e:
            raise RuntimeError(f"Grouping by season_year failed for {s}: {e}")

        if u_per_year.sizes.get('season_year', 0) < 2:
            # skip seasons with too-few years
            continue

        # do linear fit along the season_year dimension
        fit_u = u_per_year.polyfit(dim='season_year', deg=1)
        fit_v = v_per_year.polyfit(dim='season_year', deg=1)

        # extract the slope (degree=1)
        coeff_u_name = next(iter(fit_u.data_vars))
        coeff_v_name = next(iter(fit_v.data_vars))

        u_slope = fit_u[coeff_u_name].sel(degree=1)
        v_slope = fit_v[coeff_v_name].sel(degree=1)

        # Ensure consistent names and attach season coordinate later
        u_slope = u_slope.expand_dims(season=[s])
        v_slope = v_slope.expand_dims(season=[s])

        u_slist.append(u_slope)
        v_slist.append(v_slope)
        valid_seasons.append(s)

    if len(u_slist) == 0:
        raise ValueError("No seasonal slopes computed (check data/time coverage).")

    # concatenate in the order of valid_seasons
    u_trend_seas = xr.concat(u_slist, dim='season')
    v_trend_seas = xr.concat(v_slist, dim='season')

    try:
        u_trend_seas = u_trend_seas.reindex(season=seasons)
        v_trend_seas = v_trend_seas.reindex(season=seasons)
    except Exception:
        # if reindex fails, just keep computed order
        pass

    return u_trend_seas, v_trend_seas

# compute seasonal trends from your tauu_anom/tauv_anom 

# tauu_anom and tauv_anom assumed defined already (monthly anomalies, DataArray)
tauu_season_trend, tauv_season_trend = seasonal_trends_from_monthly_anoms(tauu_anom, tauv_anom,
                                                                         seasons=['DJF','MAM','JJA','SON'])

min_val = tauu_season_trend.min().values      
max_val = tauv_season_trend.max().values

print("min:", min_val, "max:", max_val)

units_str = "N/m^2/yr"
tauu_season_trend.attrs["units"] = units_str
tauv_season_trend.attrs["units"] = units_str

tauu_season_trend.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\tauu_seasonal_trend.nc", format='NETCDF4')
tauv_season_trend.to_netcdf(r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\tauv_seasonal_trend.nc", format='NETCDF4')

# Find max and min values for each season
max_values = tauu_season_trend.max(dim=['lat', 'lon'])
min_values = tauu_season_trend.min(dim=['lat', 'lon'])

# Print the results
print("Maximum values per season:")
print(max_values)

print("Minimum values per season:")
print(min_values)

#%% compute seasonal trends for magnitude 

def seasonal_trends_from_magnitude_anoms(mag_anom, seasons=['DJF', 'MAM', 'JJA', 'SON']):
   
    trend_list = []
    for season in seasons:
        # Select data for the current season
        mag_seas = mag_anom.sel(season=season)
        
        fit = mag_seas.polyfit(dim="annual_year", deg=1)

        # Extract slope (degree=1)
        coeff_name = next(iter(fit.data_vars))
        mag_slope = fit[coeff_name].sel(degree=1)

        mag_slope = mag_slope.expand_dims(dim={"season": [season]})
        trend_list.append(mag_slope)

    # Combine seasonal trends into a single dataset
    mag_trend_seas = xr.concat(trend_list, dim="season")

    return mag_trend_seas

# Compute the trend over tau_mag anomalies
tau_mag_season_trend = seasonal_trends_from_magnitude_anoms(tau_mag_seas_anom)

# Save the trend output 
tau_mag_season_trend.to_netcdf(
    r"C:\Users\merle\Coding_python\Projects\Thesis_2025\Data\Outputs\tau_mag_season_trend.nc",
    format='NETCDF4'
)

# Find max and min values for each season
max_mag = tau_mag_season_trend.max(dim=['lat', 'lon'])
min_mag = tau_mag_season_trend.min(dim=['lat', 'lon'])
print("Max magnitude trend per season:", max_mag) #[0.00038998, 0.00028619, 0.00018233, 0.00016991])
print("Min magnitude trend per season:", min_mag) #[-0.00025793, -0.00021457, -0.00028631, -0.00030922])

#%% plotting 4 panel plot with sl trends and wind stress vectors

seasons = ['DJF', 'MAM', 'JJA', 'SON']
season_titles = ['(a) DJF', '(b) MAM', '(c) JJA', ' (d) SON']

fig, axes = plt.subplots(2, 2, figsize=(16, 10),
                        subplot_kw={'projection': ccrs.Robinson()})
axes = axes.ravel()

fig.subplots_adjust(top=0.93)   

vmin, vmax = -0.20, 0.20              # colorbar range (mm/year)
levels = np.linspace(vmin, vmax, 31)  # contour levels 

# SL grid
lat_sl = trend_anom_clipped_final['lat']
lon_sl = trend_anom_clipped_final['lon']

# plotting params for quiver
stride = 6               # subsampling of grid for arrows
quiver_scale = 0.008      # fixed scale (smaller -> longer arrows); 0.01 is good
quiver_width = 0.0022

# Manual quiverkey settings 
ref_mag = 0.0005  # data units (N/m^2/yr or Pa/year) to show in the key
ref_label_text = rf'${ref_mag:.4g}\ \mathrm{{N\,m^{{-2}}\,yr^{{-1}}}}$'
ref_key_x, ref_key_y = 0.07, 0.92
ref_coords = 'axes'  

for idx, season in enumerate(seasons):
    ax = axes[idx]

    SL = trend_anom_clipped_final['polyfit_coefficients'].sel(season=season)

    #seasonal wind-trend fields 
    u_seas = tauu_season_trend.sel(season=season)
    v_seas = tauv_season_trend.sel(season=season)

    tauu_interp = u_seas.interp(lat=lat_sl, lon=lon_sl, method='linear')
    tauv_interp = v_seas.interp(lat=lat_sl, lon=lon_sl, method='linear')

    U_full = tauu_interp.values     
    V_full = tauv_interp.values
    Lats = lat_sl.values
    Lons = lon_sl.values

    # Subsample for quiver
    lat_q = Lats[::stride]
    lon_q = Lons[::stride]
    U_q = U_full[::stride, ::stride]
    V_q = V_full[::stride, ::stride]

    #  Plot SL shading 
    pcm = ax.contourf(
        lon_sl, lat_sl, SL,
        levels=levels, cmap='RdBu_r', extend='both',
        transform=ccrs.PlateCarree(), vmin=vmin, vmax=vmax
    )

    # Quiver: 
    scale = quiver_scale

    # Plot arrows in black
    Q = ax.quiver(
        lon_q, lat_q, U_q, V_q,
        color='k', scale=scale, width=quiver_width,
        transform=ccrs.PlateCarree()
    )

    ax.quiverkey(Q, X=ref_key_x, Y=ref_key_y, U=ref_mag,
                 label=ref_label_text,
                 labelpos='N', coordinates=ref_coords, fontproperties={'size': 11})

    # Styling
    ax.set_title(season_titles[idx], fontsize=17)
    ax.coastlines(linewidth=0.5)
    ax.add_feature(cfeature.LAND, facecolor="lightgray", zorder=100)
    ax.set_global()
    ax.axis('off')

cbar_ax = fig.add_axes([0.25, 0.06, 0.5, 0.02])
cb = fig.colorbar(pcm, cax=cbar_ax, orientation="horizontal", label="SDSLA trends (mm/year)", extendrect=True)
ticks = np.linspace(vmin, vmax, 7)   # e.g. 7 ticks across the range
cb.ax.set_xlabel("SDSLA trends (mm/year)", fontsize=15)
cb.ax.tick_params(labelsize=12) 
cb.set_ticks(ticks)

cb.ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))

plt.tight_layout(rect=[0, 0.04, 1, 0.96])

plt.show()



