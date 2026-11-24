"""ERA5 reanalysis thermal data loader."""
from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np
import xarray as xr
from skimage.transform import resize


def load_era5_nc(era5_path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load ERA5 NetCDF file (t2m temperature).

    Args:
        era5_path: Path to ERA5 .nc file

    Returns:
        Tuple of (data_array, metadata_dict)
        - data_array: 3D array (time, lat, lon)
        - metadata: Dict with dimensions, coords, and time info
    """
    era5_path = str(era5_path)
    if not Path(era5_path).exists():
        raise FileNotFoundError(f"ERA5 file not found: {era5_path}")

    ds = xr.open_dataset(era5_path)
    
    if "t2m" not in ds.data_vars:
        raise ValueError(f"Variable 't2m' not found in {era5_path}")
    
    data = ds["t2m"].values  # (time, lat, lon)
    
    metadata = {
        "filename": Path(era5_path).name,
        "shape": data.shape,
        "dtype": str(data.dtype),
        "variable": "t2m (2m Temperature)",
        "units": "Kelvin (estimated from ERA5 standard)",
        "time_steps": data.shape[0],
        "lat_size": data.shape[1],
        "lon_size": data.shape[2],
    }
    
    try:
        metadata["time"] = ds["time"].values.tolist()
        metadata["latitude"] = float(ds["latitude"].values.mean())
        metadata["longitude"] = float(ds["longitude"].values.mean())
    except Exception:
        pass
    
    ds.close()
    return data, metadata


def select_era5_timestep(era5_data: np.ndarray, timestep: int = 0) -> np.ndarray:
    """Select single timestep from ERA5 (time, lat, lon) -> (lat, lon)."""
    return era5_data[timestep]


def resample_era5_to_landsat(era5_2d: np.ndarray, target_size: Tuple[int, int] = (512, 512)) -> np.ndarray:
    """Resample ERA5 (13x13) to Landsat grid size (512x512).

    Args:
        era5_2d: 2D ERA5 array (lat, lon)
        target_size: Target spatial size (usually 512x512)

    Returns:
        Resampled array (target_size[0], target_size[1])
    """
    resampled = resize(
        era5_2d, target_size,
        order=1,  # Bilinear
        preserve_range=True,
        anti_aliasing=True
    )
    return resampled.astype(np.float32)


def convert_era5_to_celsius(kelvin_data: np.ndarray) -> np.ndarray:
    """Convert ERA5 temperature from Kelvin to Celsius."""
    return kelvin_data - 273.15


def get_era5_statistics(data: np.ndarray) -> Dict[str, float]:
    """Calculate ERA5 temperature statistics."""
    data_valid = data[np.isfinite(data)]
    if len(data_valid) == 0:
        return {"min": float("nan"), "max": float("nan"), "mean": float("nan")}
    
    return {
        "min": float(np.min(data_valid)),
        "max": float(np.max(data_valid)),
        "mean": float(np.mean(data_valid)),
        "std": float(np.std(data_valid)),
        "count": int(len(data_valid)),
    }
