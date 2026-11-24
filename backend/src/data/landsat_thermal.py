"""Landsat Thermal image loader - PROTOTYPE v0.1

Implements robust Landsat ST_B10 GeoTIFF reader per HERMES_PROMPT Section 6:
- open the .TIF
- read raster dimensions, CRS, transform, NoData
- convert ST_B10 to physical surface-temperature units
- support conversion to Celsius for visualization
- keep original source values available for reproducibility
- generate valid masks

IMPORTANT: This is PROTOTYPE_ONLY implementation.
"""
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import numpy as np
import rasterio


def load_landsat_thermal(landsat_path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load a Landsat thermal image and extract metadata.

    Args:
        landsat_path: Path to Landsat ST_B10 .TIF file

    Returns:
        Tuple of (data_array, metadata_dict)
        - data_array: 2D numpy array of raw digital numbers
        - metadata: Dict with geospatial and thermal conversion info
    """
    landsat_path = str(landsat_path)
    if not Path(landsat_path).exists():
        raise FileNotFoundError(f"Landsat file not found: {landsat_path}")

    with rasterio.open(landsat_path) as src:
        data = src.read(1)
        metadata: Dict[str, Any] = {
            'filename': Path(landsat_path).name,
            'width': src.width,
            'height': src.height,
            'crs': str(src.crs) if src.crs else None,
            'transform': src.transform.to_gdal() if src.transform else None,
            'nodata': src.nodata,
            'dtype': str(src.dtypes[0]),
            'driver': src.driver,
            'bounds': {
                'left': src.bounds.left,
                'bottom': src.bounds.bottom,
                'right': src.bounds.right,
                'top': src.bounds.top,
            },
            'pixel_size': {
                'x': src.transform.a if src.transform else None,
                'y': -src.transform.e if src.transform else None,
            },
        }

        tags: Dict[str, Any] = {}
        try:
            tags['default'] = dict(src.tags())
        except Exception:
            tags['default'] = {}

        # Landsat Collection 2 Level-2 defaults for ST_B10
        scale_factor = float(tags.get('default', {}).get('SCALE_FACTOR', 0.00341802))
        add_offset = float(tags.get('default', {}).get('ADD_OFFSET', 149.0))

        metadata['scaling_parameters'] = {
            'scale_factor': scale_factor,
            'add_offset': add_offset,
            'conversion_formula': 'Kelvin = DN * scale_factor + add_offset; Celsius = Kelvin - 273.15',
            'source': 'GeoTIFF metadata tags (PROTOTYPE_DEFAULTS if tags missing)',
        }

        filename = Path(landsat_path).stem
        parts = filename.split('_')
        if len(parts) >= 4:
            try:
                acquisition_date = parts[3]
                metadata['acquisition_date'] = (
                    f"{acquisition_date[:4]}-{acquisition_date[4:6]}-{acquisition_date[6:8]}"
                )
                metadata['wrs_path_row'] = parts[2][:3] + '/' + parts[2][3:]
            except (IndexError, ValueError):
                metadata['acquisition_date'] = 'UNKNOWN'
                metadata['wrs_path_row'] = 'UNKNOWN'

        metadata['thermal_band'] = 'ST_B10'
        metadata['collection'] = 'Collection 2 Level-2'
        metadata['status'] = 'PROTOTYPE_ONLY'

        return data, metadata


def convert_to_temperature(data: np.ndarray, metadata: Dict[str, Any],
                          unit: str = 'celsius') -> np.ndarray:
    """Convert raw DN to physical temperature units.

    Args:
        data: Raw digital number array
        metadata: Metadata dict from load_landsat_thermal()
        unit: 'kelvin' or 'celsius'

    Returns:
        Temperature array in requested unit
    """
    scale_factor = metadata['scaling_parameters']['scale_factor']
    add_offset = metadata['scaling_parameters']['add_offset']
    nodata = metadata.get('nodata')

    kelvin = data.astype(np.float32) * scale_factor + add_offset

    if nodata is not None:
        kelvin[data == nodata] = np.nan

    if unit.lower() == 'kelvin':
        return kelvin
    if unit.lower() == 'celsius':
        return kelvin - 273.15
    raise ValueError(f"Unknown unit: {unit}. Use 'kelvin' or 'celsius'")


def create_valid_mask(temperature_celsius: np.ndarray,
                      min_temp: float = -20.0,
                      max_temp: float = 60.0) -> np.ndarray:
    """Create mask of valid temperature pixels.

    Args:
        temperature_celsius: Temperature array in Celsius
        min_temp: Minimum reasonable Earth surface temperature
        max_temp: Maximum reasonable Earth surface temperature

    Returns:
        Boolean mask where True = valid pixel
    """
    valid = np.isfinite(temperature_celsius)
    valid = valid & (temperature_celsius >= min_temp)
    valid = valid & (temperature_celsius <= max_temp)
    return valid


def get_statistics(data: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Calculate descriptive statistics for thermal data.

    Args:
        data: Temperature array
        valid_mask: Optional boolean mask for valid pixels

    Returns:
        Dict with min, max, mean, median, std, count
    """
    if valid_mask is not None:
        data_valid = data[valid_mask]
    else:
        data_valid = data.flatten()

    data_valid = data_valid[np.isfinite(data_valid)]

    if len(data_valid) == 0:
        return {
            'min': float('nan'),
            'max': float('nan'),
            'mean': float('nan'),
            'median': float('nan'),
            'std': float('nan'),
            'count': 0,
        }

    return {
        'min': float(np.min(data_valid)),
        'max': float(np.max(data_valid)),
        'mean': float(np.mean(data_valid)),
        'median': float(np.median(data_valid)),
        'std': float(np.std(data_valid)),
        'count': int(len(data_valid)),
    }


def load_era5(tile_id: str) -> np.ndarray:
    """ERA5 loader placeholder - NOT yet implemented.

    Status: ERA5_INTEGRATION_PENDING_SUPERVISOR_APPROVAL.
    """
    raise NotImplementedError(
        "ERA5 loading not yet implemented. "
        "Status: ERA5_INTEGRATION_PENDING_SUPERVISOR_APPROVAL"
    )


def get_sample_tile(tile_id: str) -> dict:
    """Get metadata for a sample tile (prototype placeholder)."""
    return {
        "tile_id": tile_id,
        "area": "Java Island",
        "source": "Landsat Thermal",
        "resolution": "30m",
        "channels": 1,
        "status": "PROTOTYPE_ONLY",
    }
