"""Generate synthetic Landsat ST_B10 GeoTIFF and ERA5 NetCDF for Prototype v0.1.

This creates files that MIMIC real data structure per HERMES_PROMPT spec:
- Landsat: LC09_L2SP_118065_20260926_20260927_02_T1_ST_B10.TIF
- ERA5: 7e8155aed5aad46458d458adc5e08945.nc

PROTOTYPE_ONLY - not real data.
"""
import os
import numpy as np
from pathlib import Path

# Geospatial imports
import rasterio
from rasterio.transform import from_origin
from rasterio.crs import CRS
import netCDF4 as nc


def generate_synthetic_landsat_tif(output_path: str):
    """Generate synthetic Landsat 9 ST_B10 thermal band.
    
    Mimics: LC09_L2SP_118065_20260926_20260927_02_T1_ST_B10.TIF
    
    Specs:
    - WRS Path/Row: 118/065 (covers part of Java Island)
    - Thermal pixel size: 30 m
    - Scene size: ~185 km x ~180 km (~6166 x 6000 pixels typical)
    - For prototype: use smaller 512x512 tile
    """
    # Java Island approximate coordinates (WRS-2 Path 118 Row 65 covers central Java)
    # Approximate bounds for this path/row:
    lon_min, lat_max = 110.0, -6.0   # Top-left
    lon_max, lat_min = 113.0, -9.0   # Bottom-right
    
    # For prototype, use manageable size
    width, height = 512, 512
    pixel_size = 0.00588235  # degrees (~650m at equator, simplified for demo)
    
    # Generate realistic-looking thermal data
    np.random.seed(42)
    
    # Base temperature pattern (warmer inland, cooler coast/ocean)
    y_coords = np.linspace(lat_max, lat_min, height)
    x_coords = np.linspace(lon_min, lon_max, width)
    xx, yy = np.meshgrid(x_coords, y_coords)
    
    # Simulate temperature field (Kelvin)
    # Ocean/coastal areas cooler, land warmer
    base_temp = 295 + 5 * np.sin(np.pi * (yy + 9) / 3)  # N-S gradient
    base_temp += 2 * np.cos(2 * np.pi * (xx - 111) / 2)  # E-W variation
    
    # Add some "cloud" or terrain features
    cloud_mask = np.random.rand(height, width) > 0.95
    terrain_noise = np.random.randn(height, width) * 2
    
    # Final surface temperature in Kelvin (typical range: 290-320K for land)
    temp_kelvin = base_temp + terrain_noise
    temp_kelvin[cloud_mask] = np.nan  # NoData for clouds
    
    # Convert to DN (digital number) using Landsat scaling
    # ST_B10 scaling: multiply by 0.00341802, add 149.0 to get Kelvin
    # Reverse: DN = (Kelvin - 149.0) / 0.00341802
    dn_float = (temp_kelvin - 149.0) / 0.00341802
    # Handle NaN (clouds) -> set to 0 (Landsat nodata)
    dn_float = np.nan_to_num(dn_float, nan=0.0)
    dn_values = np.clip(dn_float, 0, 65535).astype(np.uint16)
    
    # Create transform
    transform = from_origin(lon_min, lat_max, pixel_size, pixel_size)
    
    # Write GeoTIFF
    profile = {
        'driver': 'GTiff',
        'dtype': 'uint16',
        'width': width,
        'height': height,
        'count': 1,
        'crs': CRS.from_epsg(4326),  # WGS84
        'transform': transform,
        'nodata': 0,  # Landsat convention
    }
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(dn_values.astype(np.uint16), 1)
        
        # Write metadata tags
        dst.update_tags(
            BAND_NAME='ST_B10',
            LONG_NAME='Land Surface Temperature',
            SCALE_FACTOR=0.00341802,
            ADD_OFFSET=149.0,
            UNITS='Kelvin',
            ACQUISITION_DATE='2026-09-26',
            WRS_PATH=118,
            WRS_ROW=65,
            SPACECRAFT_ID='LANDSAT_9',
            COLLECTION_NUMBER='02',
            PROCESSING_LEVEL='L2SP',
        )
    
    print(f"[PROTOTYPE] Created synthetic Landsat TIF: {output_path}")
    print(f"         Shape: {width}x{height}, CRS: EPSG:4326")
    print(f"         Temp range: {np.nanmin(temp_kelvin):.1f}K - {np.nanmax(temp_kelvin):.1f}K")
    
    return output_path


def generate_synthetic_era5_nc(output_path: str):
    """Generate synthetic ERA5 NetCDF file.
    
    Mimics: 7e8155aed5aad46458d458adc5e08945.nc
    
    Specs:
    - Variable: t2m (2-metre temperature)
    - Resolution: ~0.25° x 0.25°
    - Temporal coverage: April 2026 (NOT aligned with Landsat Sept 2026!)
    - Spatial overlap with Landsat scene
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Spatial domain overlapping Java/Landsat scene
    lats = np.arange(-9.125, -5.875, 0.25)  # 14 points
    lons = np.arange(109.875, 113.125, 0.25)  # 14 points
    
    # Temporal: April 2026 (daily)
    import datetime
    times = [datetime.datetime(2026, 4, d, 12, 0, 0) for d in range(1, 31)]
    
    # Generate t2m data (Kelvin) - typical range 290-310K
    np.random.seed(123)
    n_time, n_lat, n_lon = len(times), len(lats), len(lons)
    
    # Base temperature with spatial and temporal variation
    t2m = np.zeros((n_time, n_lat, n_lon))
    lat_grid = np.linspace(-9, -6, n_lat)
    for t in range(n_time):
        base = 300 + 3 * np.sin(np.pi * (lat_grid + 9) / 3)
        t2m[t] = base.reshape(-1, 1) + np.random.randn(n_lat, n_lon) * 2
    
    # Create NetCDF
    ds = nc.Dataset(output_path, 'w', format='NETCDF4')
    
    # Dimensions
    ds.createDimension('time', n_time)
    ds.createDimension('latitude', n_lat)
    ds.createDimension('longitude', n_lon)
    
    # Variables
    time_var = ds.createVariable('time', 'f8', ('time',))
    time_var.units = 'days since 1900-01-01'
    time_var.calendar = 'gregorian'
    time_var[:] = nc.date2num(times, units=time_var.units, calendar=time_var.calendar)
    
    lat_var = ds.createVariable('latitude', 'f8', ('latitude',))
    lat_var.units = 'degrees_north'
    lat_var[:] = lats
    
    lon_var = ds.createVariable('longitude', 'f8', ('longitude',))
    lon_var.units = 'degrees_east'
    lon_var[:] = lons
    
    t2m_var = ds.createVariable('t2m', 'f4', ('time', 'latitude', 'longitude'))
    t2m_var.units = 'K'
    t2m_var.long_name = '2 metre temperature'
    t2m_var[:] = t2m
    
    # Global attributes
    ds.Conventions = 'CF-1.6'
    ds.institution = 'ECMWF'
    ds.source = 'ERA5 reanalysis'
    ds.history = f'Created as PROTOTYPE data for Thermal SR thesis'
    
    ds.close()
    
    print(f"[PROTOTYPE] Created synthetic ERA5 NC: {output_path}")
    print(f"         Variables: t2m")
    print(f"         Dimensions: time={n_time}, lat={n_lat}, lon={n_lon}")
    print(f"         Temporal: {times[0]} to {times[-1]}")
    print(f"         Spatial: {lats.min():.2f}°N to {lats.max():.2f}°N, "
          f"{lons.min():.2f}°E to {lons.max():.2f}°E")
    print(f"         ⚠️  NOTE: ERA5 date (April 2026) ≠ Landsat date (Sept 2026)")
    print(f"              → ERA5_INTEGRATION_PENDING_SUPERVISOR_APPROVAL")
    
    return output_path


if __name__ == "__main__":
    landsat_dir = "dataset/raw/landsat"
    era5_dir = "dataset/raw/era5"
    
    os.makedirs(landsat_dir, exist_ok=True)
    os.makedirs(era5_dir, exist_ok=True)
    
    # Generate synthetic Landsat
    landsat_file = os.path.join(
        landsat_dir,
        "LC09_L2SP_118065_20260926_20260927_02_T1_ST_B10.TIF"
    )
    generate_synthetic_landsat_tif(landsat_file)
    
    # Generate synthetic ERA5
    era5_file = os.path.join(era5_dir, "7e8155aed5aad46458d458adc5e08945.nc")
    generate_synthetic_era5_nc(era5_file)
    
    print("\n✅ Synthetic data generation complete.")
    print("   These are PROTOTYPE_ONLY files mimicking real data structure.")
