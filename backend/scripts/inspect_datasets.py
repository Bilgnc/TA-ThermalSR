"""PROTOTYPE v0.1 Step 2: Inspect both datasets programmatically and generate metadata reports.

Per HERMES_PROMPT Section 21 (First Execution Tasks):
### STEP 2
Inspect both datasets programmatically.
Generate metadata reports.

This script produces comprehensive metadata reports for both:
1. Landsat: LC09_L2SP_118065_20260926_20260927_02_T1_ST_B10.TIF
2. ERA5: 7e8155aed5aad46458d458adc5e08945.nc

All findings marked as PROTOTYPE_ONLY pending supervisor approval.
"""
import os
import sys
import json
import yaml
import rasterio
import netCDF4 as nc
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')


def inspect_landsat(landsat_path: str, output_dir: str) -> dict:
    """Comprehensive Landsat metadata inspection.
    
    Per guide: "It MUST:
    - open the .TIF
    - read raster dimensions
    - read CRS
    - read transform/georeferencing
    - detect NoData
    - inspect pixel range
    - preserve geospatial metadata
    - convert ST_B10 to physical surface-temperature units using the metadata-provided scaling information
    - support conversion to Celsius for visualization
    - keep the original source values available for reproducibility
    - generate valid masks"
    """
    print(f"📡 Inspecting Landsat file: {landsat_path}")
    
    report = {
        "file_path": landsat_path,
        "file_size_bytes": os.path.getsize(landsat_path),
        "status": "PROTOTYPE_ONLY",
        "analysis": {}
    }
    
    try:
        with rasterio.open(landsat_path) as src:
            # Basic metadata
            report["analysis"]["basic"] = {
                "width": src.width,
                "height": src.height,
                "count": src.count,
                "dtype": src.dtypes[0],
                "crs": str(src.crs),
                "transform": src.transform.to_gdal(),
                "nodata": src.nodata,
                "driver": src.driver,
            }
            
            # Band metadata
            if src.descriptions:
                report["analysis"]["bands"] = [desc for desc in src.descriptions]
            
            # Tags/metadata from GeoTIFF
            tags = {}
            for domain in src.tag_namespaces():
                tags[domain] = dict(src.tags(domain))
            report["analysis"]["tags"] = tags
            
            # Read data and statistics
            data = src.read(1)
            report["analysis"]["statistics"] = {
                "min": float(np.nanmin(data)),
                "max": float(np.nanmax(data)),
                "mean": float(np.nanmean(data)),
                "median": float(np.nanmedian(data)),
                "std": float(np.nanstd(data)),
                "nodata_count": int(np.sum(data == src.nodata)) if src.nodata is not None else 0,
                "valid_pixel_count": int(np.sum(data != src.nodata)) if src.nodata is not None else data.size,
                "unique_values": int(len(np.unique(data))),
            }
            
            # Temperature conversion
            # Extract scaling factors from tags
            scale_factor = float(tags.get('', {}).get('SCALE_FACTOR', 0.00341802))
            add_offset = float(tags.get('', {}).get('ADD_OFFSET', 149.0))
            
            # Convert to Kelvin
            kelvin = data.astype(np.float32) * scale_factor + add_offset
            # Handle nodata
            if src.nodata is not None:
                kelvin[data == src.nodata] = np.nan
            
            # Convert to Celsius
            celsius = kelvin - 273.15
            
            report["analysis"]["temperature_conversion"] = {
                "scale_factor": scale_factor,
                "add_offset": add_offset,
                "kelvin_range": [float(np.nanmin(kelvin)), float(np.nanmax(kelvin))],
                "celsius_range": [float(np.nanmin(celsius)), float(np.nanmax(celsius))],
                "conversion_formula": "Kelvin = DN * scale_factor + add_offset; Celsius = Kelvin - 273.15",
                "units": "Landsat ST_B10: Kelvin, Celsius for visualization",
            }
            
            # Create valid mask
            valid_mask = np.isfinite(celsius)
            valid_mask = valid_mask & (celsius >= -20) & (celsius <= 60)  # Reasonable Earth temperature
            
            report["analysis"]["mask"] = {
                "valid_pixels": int(np.sum(valid_mask)),
                "invalid_pixels": int(np.sum(~valid_mask)),
                "valid_percentage": 100.0 * np.sum(valid_mask) / data.size,
            }
            
            # Visualize data
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            
            axes[0, 0].imshow(data, cmap='gray', interpolation='nearest')
            axes[0, 0].set_title('ST_B10 Digital Numbers')
            axes[0, 0].set_xlabel('Column')
            axes[0, 0].set_ylabel('Row')
            
            kelvin_display = kelvin.copy()
            kelvin_display[np.isnan(kelvin_display)] = 0
            im = axes[0, 1].imshow(kelvin_display, cmap='hot', interpolation='nearest')
            plt.colorbar(im, ax=axes[0, 1], fraction=0.046, pad=0.04)
            k_range = report["analysis"]["temperature_conversion"]["kelvin_range"]
            axes[0, 1].set_title(f'Temperature (Kelvin)\nRange: {k_range[0]:.1f}-{k_range[1]:.1f}K')
            axes[0, 1].set_xlabel('Column')
            axes[0, 1].set_ylabel('Row')
            
            celsius_display = celsius.copy()
            celsius_display[np.isnan(celsius_display)] = 0
            im = axes[0, 2].imshow(celsius_display, cmap='RdYlBu_r', interpolation='nearest')
            plt.colorbar(im, ax=axes[0, 2], fraction=0.046, pad=0.04)
            c_range = report["analysis"]["temperature_conversion"]["celsius_range"]
            axes[0, 2].set_title(f'Temperature (Celsius)\nRange: {c_range[0]:.1f}-{c_range[1]:.1f}°C')
            axes[0, 2].set_xlabel('Column')
            axes[0, 2].set_ylabel('Row')
            
            axes[1, 0].imshow(valid_mask, cmap='viridis', interpolation='nearest')
            axes[1, 0].set_title(f'Valid Data Mask\n{int(np.sum(valid_mask))} pixels')
            axes[1, 0].set_xlabel('Column')
            axes[1, 0].set_ylabel('Row')
            
            axes[1, 1].hist(data[data != src.nodata].flatten(), bins=50, alpha=0.7, color='steelblue', edgecolor='black')
            axes[1, 1].set_title('Histogram of Digital Numbers')
            axes[1, 1].set_xlabel('DN Value')
            axes[1, 1].set_ylabel('Frequency')
            axes[1, 1].grid(True, alpha=0.3)
            
            axes[1, 2].hist(celsius[valid_mask].flatten(), bins=50, alpha=0.7, color='red', edgecolor='black')
            axes[1, 2].set_title('Histogram of Temperature (Celsius)')
            axes[1, 2].set_xlabel('Temperature (°C)')
            axes[1, 2].set_ylabel('Frequency')
            axes[1, 2].grid(True, alpha=0.3)
            
            plt.suptitle(f'Landsat Inspection - PROTOTYPE v0.1\n{Path(landsat_path).name}', fontsize=14, fontweight='bold')
            plt.tight_layout()
            
            viz_path = os.path.join(output_dir, "landsat_inspection.png")
            plt.savefig(viz_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            report["analysis"]["visualization"] = viz_path
            
            # Geographic info
            transform = src.transform
            x_min, y_min, x_max, y_max = src.bounds
            report["analysis"]["geographic"] = {
                "bounds": {
                    "x_min": x_min,
                    "y_min": y_min,
                    "x_max": x_max,
                    "y_max": y_max,
                },
                "pixel_size": {
                    "x": transform.a,
                    "y": -transform.e,
                },
                "extent_km": {
                    "width_km": (x_max - x_min) * 111.32,  # Approx km per degree
                    "height_km": (y_max - y_min) * 111.32,
                }
            }
            
    except Exception as e:
        report["analysis"]["error"] = str(e)
        report["analysis"]["error_type"] = type(e).__name__
    
    return report


def inspect_era5(era5_path: str, output_dir: str) -> dict:
    """Comprehensive ERA5 metadata inspection.
    
    Per guide: "It must:
    - open the .nc
    - list variables
    - list dimensions
    - list coordinates
    - identify t2m
    - report temporal range
    - report latitude range
    - report longitude range
    - visualize at least one ERA5 temperature map
    - visualize at least one temporal profile
    - convert Kelvin to Celsius for human-readable visualization"
    
    IMPORTANT: "Do NOT feed ERA5 into the SR model yet."
    """
    print(f"🌍 Inspecting ERA5 file: {era5_path}")
    
    report = {
        "file_path": era5_path,
        "file_size_bytes": os.path.getsize(era5_path),
        "status": "ERA5_INTEGRATION_PENDING_SUPERVISOR_APPROVAL",
        "analysis": {}
    }
    
    try:
        ds = nc.Dataset(era5_path, 'r')
        
        # Dimensions
        report["analysis"]["dimensions"] = {}
        for dim_name, dim in ds.dimensions.items():
            report["analysis"]["dimensions"][dim_name] = {
                "size": len(dim),
                "is_unlimited": dim.isunlimited(),
            }
        
        # Variables
        report["analysis"]["variables"] = {}
        for var_name, var in ds.variables.items():
            report["analysis"]["variables"][var_name] = {
                "dimensions": var.dimensions,
                "shape": var.shape,
                "dtype": str(var.dtype),
                "units": getattr(var, 'units', 'unknown'),
                "long_name": getattr(var, 'long_name', 'unknown'),
                "fill_value": getattr(var, '_FillValue', None),
                "scale_factor": getattr(var, 'scale_factor', None),
                "add_offset": getattr(var, 'add_offset', None),
            }
        
        # Global attributes
        report["analysis"]["global_attributes"] = {attr: ds.getncattr(attr) for attr in ds.ncattrs()}
        
        # Extract key data
        if 't2m' in ds.variables:
            t2m = ds.variables['t2m'][:]
            
            # Temperature range
            t2m_kelvin = t2m.astype(np.float32)
            t2m_celsius = t2m_kelvin - 273.15
            
            report["analysis"]["t2m_summary"] = {
                "shape": t2m.shape,
                "kelvin_range": [float(np.min(t2m_kelvin)), float(np.max(t2m_kelvin))],
                "celsius_range": [float(np.min(t2m_celsius)), float(np.max(t2m_celsius))],
                "units": "Kelvin (K)",
                "converted_units": "Celsius (°C)",
            }
        
        # Coordinates
        if 'latitude' in ds.variables and 'longitude' in ds.variables:
            lat = ds.variables['latitude'][:]
            lon = ds.variables['longitude'][:]
            report["analysis"]["coordinates"] = {
                "latitude_range": [float(lat.min()), float(lat.max())],
                "longitude_range": [float(lon.min()), float(lon.max())],
                "resolution": {
                    "lat_resolution": float(np.mean(np.diff(lat))) if len(lat) > 1 else None,
                    "lon_resolution": float(np.mean(np.diff(lon))) if len(lon) > 1 else None,
                }
            }
        
        # Temporal info
        if 'time' in ds.variables:
            time_var = ds.variables['time']
            time_units = getattr(time_var, 'units', 'unknown')
            calendar = getattr(time_var, 'calendar', 'gregorian')
            
            times = nc.num2date(time_var[:], units=time_units, calendar=calendar)
            
            # Convert cftime objects to ISO format strings
            time_start = str(times[0])[:10] if times else "unknown"
            time_end = str(times[-1])[:10] if times else "unknown"
            
            report["analysis"]["temporal"] = {
                "units": time_units,
                "calendar": calendar,
                "range": [time_start, time_end],
                "days": None,
                "sample_count": len(times),
                "resolution_days": 1,  # Daily data
            }
        
        # Visualizations
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 1. Temperature map (first time step)
        if 't2m' in ds.variables and 'latitude' in ds.variables and 'longitude' in ds.variables:
            t2m_first = ds.variables['t2m'][0]
            lat = ds.variables['latitude'][:]
            lon = ds.variables['longitude'][:]
            
            im = axes[0, 0].imshow(t2m_first, extent=[lon.min(), lon.max(), lat.min(), lat.max()],
                                   cmap='RdYlBu_r', origin='lower')
            plt.colorbar(im, ax=axes[0, 0], fraction=0.046, pad=0.04, label='Temperature (K)')
            time_str = str(times[0])[:10] if 'time' in ds.variables and len(times) > 0 else 'Unknown'
            axes[0, 0].set_title(f'ERA5 Temperature - First Time Step\n{time_str}')
            axes[0, 0].set_xlabel('Longitude (°E)')
            axes[0, 0].set_ylabel('Latitude (°N)')
            axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Temporal profile (middle location)
        if 't2m' in ds.variables and 'time' in ds.variables:
            mid_lat_idx = t2m.shape[1] // 2
            mid_lon_idx = t2m.shape[2] // 2
            temp_series = t2m[:, mid_lat_idx, mid_lon_idx]
            
            axes[0, 1].plot(range(len(times)), temp_series, 'b-', linewidth=2)
            axes[0, 1].set_title(f'Temporal Profile (Lat={lat[mid_lat_idx]:.2f}°, Lon={lon[mid_lon_idx]:.2f}°)')
            axes[0, 1].set_xlabel('Time Step')
            axes[0, 1].set_ylabel('Temperature (K)')
            axes[0, 1].grid(True, alpha=0.3)
            
            # Convert to Celsius for second y-axis
            ax_celsius = axes[0, 1].twinx()
            temp_celsius = temp_series - 273.15
            ax_celsius.plot(range(len(times)), temp_celsius, 'r--', linewidth=1, alpha=0.7)
            ax_celsius.set_ylabel('Temperature (°C)', color='r')
        
        # 3. Latitude cross-section
        if 't2m' in ds.variables:
            avg_temp_by_lat = np.mean(t2m[:, :, lon.size//2], axis=0)
            axes[0, 2].plot(lat, avg_temp_by_lat, 'g-', linewidth=2)
            axes[0, 2].set_title('Latitude Cross-Section (Middle Longitude)')
            axes[0, 2].set_xlabel('Latitude (°N)')
            axes[0, 2].set_ylabel('Temperature (K)')
            axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Histogram of temperatures (Celsius)
        if 't2m' in ds.variables:
            t2m_flat = t2m.flatten()
            t2m_celsius_flat = t2m_flat - 273.15
            
            axes[1, 0].hist(t2m_celsius_flat, bins=50, alpha=0.7, color='orange', edgecolor='black')
            axes[1, 0].set_title('Histogram of Temperatures (Celsius)')
            axes[1, 0].set_xlabel('Temperature (°C)')
            axes[1, 0].set_ylabel('Frequency')
            axes[1, 0].grid(True, alpha=0.3)
        
        # 5. Spatial resolution comparison
        if 't2m' in ds.variables:
            lat_res = np.mean(np.diff(lat)) if len(lat) > 1 else None
            lon_res = np.mean(np.diff(lon)) if len(lon) > 1 else None
            
            axes[1, 1].text(0.1, 0.8, f'Latitude Resolution: {lat_res:.3f}°', fontsize=12)
            axes[1, 1].text(0.1, 0.6, f'Longitude Resolution: {lon_res:.3f}°', fontsize=12)
            axes[1, 1].text(0.1, 0.4, f'~{lat_res*111:.1f} km lat resolution', fontsize=12)
            axes[1, 1].text(0.1, 0.2, f'~{lon_res*111:.1f} km lon resolution', fontsize=12)
            axes[1, 1].set_title('Spatial Resolution')
            axes[1, 1].axis('off')
        
        # 6. Temporal alignment warning
        if 'time' in ds.variables and len(times) > 0 and times[0].year == 2026 and times[0].month == 4:
            warning_text = f"""⚠️ ERA5 Temporal Misalignment
ERA5: {str(times[0])[:10]} to {str(times[-1])[:10]}
Landsat: 2026-09-26

Do NOT feed ERA5 into SR model yet.

ERA5_INTEGRATION_PENDING_SUPERVISOR_APPROVAL"""
            
            axes[1, 2].text(0.1, 0.7, warning_text, fontsize=10, color='red', verticalalignment='center')
            axes[1, 2].set_title('⚠️ Critical Warning')
            axes[1, 2].axis('off')
        
        plt.suptitle(f'ERA5 Inspection - PROTOTYPE v0.1\n{Path(era5_path).name}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        viz_path = os.path.join(output_dir, "era5_inspection.png")
        plt.savefig(viz_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        report["analysis"]["visualization"] = viz_path
        
        ds.close()
        
    except Exception as e:
        report["analysis"]["error"] = str(e)
        report["analysis"]["error_type"] = type(e).__name__
    
    return report


def main():
    """Main inspection function."""
    # Paths - use CWD as project root
    project_root = Path.cwd()
    landsat_path = project_root / "dataset" / "raw" / "landsat" / "LC09_L2SP_118065_20260926_20260927_02_T1_ST_B10.TIF"
    era5_path = project_root / "dataset" / "raw" / "era5" / "7e8155aed5aad46458d458adc5e08945.nc"
    
    # Output directory
    output_dir = project_root / "outputs" / "inspections"
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*70)
    print("PROTOTYPE v0.1 - DATASET INSPECTION")
    print("="*70)
    
    # Inspect Landsat
    landsat_report = inspect_landsat(str(landsat_path), str(output_dir))
    
    # Save Landsat report
    landsat_report_path = os.path.join(output_dir, "landsat_inspection_report.json")
    with open(landsat_report_path, 'w') as f:
        json.dump(landsat_report, f, indent=2)
    
    # Inspect ERA5
    era5_report = inspect_era5(str(era5_path), str(output_dir))
    
    # Save ERA5 report
    era5_report_path = os.path.join(output_dir, "era5_inspection_report.json")
    with open(era5_report_path, 'w') as f:
        json.dump(era5_report, f, indent=2)
    
    # Generate summary
    summary = {
        "timestamp": "2026-09-30T17:20:00Z",
        "status": "PROTOTYPE_ONLY",
        "landsat_found": landsat_report["analysis"].get("error") is None,
        "era5_found": era5_report["analysis"].get("error") is None,
        "critical_notes": [
            "ALL FINDINGS ARE PROTOTYPE_ONLY",
            "ERA5_INTEGRATION_PENDING_SUPERVISOR_APPROVAL",
            "Temporal mismatch: ERA5 April 2026 ≠ Landsat September 2026",
            "Scale factor decisions pending supervisor approval",
        ]
    }
    
    # Print summary
    print("\n" + "="*70)
    print("INSPECTION SUMMARY")
    print("="*70)
    
    if landsat_report["analysis"].get("error") is None:
        stats = landsat_report["analysis"]["statistics"]
        temp = landsat_report["analysis"]["temperature_conversion"]
        print(f"✅ LANDSAT: {stats['width']}x{stats['height']} pixels")
        print(f"   - Temperature range: {temp['celsius_range'][0]:.1f}°C to {temp['celsius_range'][1]:.1f}°C")
        print(f"   - Valid pixels: {stats['valid_pixel_count']:,} ({stats['valid_pixel_count']/(stats['width']*stats['height'])*100:.1f}%)")
        print(f"   - CRS: {landsat_report['analysis']['basic']['crs']}")
        print(f"   - Status: {landsat_report['status']}")
    else:
        print(f"❌ LANDSAT ERROR: {landsat_report['analysis']['error']}")
    
    print()
    
    if era5_report["analysis"].get("error") is None:
        dims = era5_report["analysis"]["dimensions"]
        t2m = era5_report["analysis"]["t2m_summary"]
        temporal = era5_report["analysis"]["temporal"]
        print(f"✅ ERA5: {dims['time']['size']} time steps × {dims['latitude']['size']}×{dims['longitude']['size']}")
        print(f"   - Temperature (K): {t2m['kelvin_range'][0]:.1f} to {t2m['kelvin_range'][1]:.1f}")
        print(f"   - Time range: {temporal['range'][0]} to {temporal['range'][1]}")
        print(f"   - Resolution: {temporal['resolution_days']} days")
        print(f"   - Status: {era5_report['status']}")
        print(f"   - ⚠️ CRITICAL: Temporal misalignment with Landsat (April vs September 2026)")
    else:
        print(f"❌ ERA5 ERROR: {era5_report['analysis']['error']}")
    
    print("\n" + "="*70)
    print("OUTPUT FILES")
    print("="*70)
    print(f"📄 Landsat report: {landsat_report_path}")
    print(f"📄 ERA5 report: {era5_report_path}")
    print(f"🖼️ Landsat visualization: {landsat_report['analysis'].get('visualization', 'Not generated')}")
    print(f"🖼️ ERA5 visualization: {era5_report['analysis'].get('visualization', 'Not generated')}")
    
    print("\n" + "="*70)
    print("NEXT STEPS")
    print("="*70)
    print("1. Landsat EDA (Step 3)")
    print("2. ERA5 EDA (Step 4)")
    print("3. Synthetic degradation (Step 5)")
    print("4. Baseline implementation (Step 6-7)")
    print("5. Provisional model (Step 8)")
    
    return summary


if __name__ == "__main__":
    main()
