#!/usr/bin/env python3
"""
vnir_swir_unified_modular_host_v10B.py

MINIMAL-CHANGE UPDATE of your v10A host to use CUDA+NPP remap.

Key idea:
- CPU builds two separate warp maps:
    UTM pixel center -> VNIR source pixel coords  (mapx_vnir/mapy_vnir)
    UTM pixel center -> SWIR source pixel coords  (mapx_swir/mapy_swir)
- CUDA uses NPP nppiRemap_32f_C1R to remap each band into the same UTM output grid.
- Intersection mask enforces VNIR ∩ SWIR overlap -> NaN outside overlap.

What is NOT changed:
- Multi-threaded GDAL band loader structure
- Output grid computation style (intersection + targetAlignedPixels-like snap)
- Batch processing parameter is kept (CUDA may ignore it; kept for API stability)
- HDR generation is left exactly as your working block (paste unchanged)
"""

import os
import sys
import glob
import time
import ctypes
import math
import traceback  # ADD THIS IMPORT

import multiprocessing
from concurrent.futures import ThreadPoolExecutor, as_completed
import concurrent.futures as cf
import array

import numpy as np
from osgeo import gdal, osr

from tqdm import tqdm
from datetime import datetime

# ===== Replaced the OSR loop with PYPROJ (VECTORIZED) =====
from pyproj import Transformer

from pathlib import Path
from typing import Tuple, List, Optional, Dict, Any

# Optional: Set this to limit the number of VNIR bands read
VNIR_BAND_LIMIT = 282  # <-- Change to your desired number of bands

# =============================================================================
# CUDA loader (UPDATED: points to NPP-remap .so + new function name)
# =============================================================================
def load_and_configure_unified_cuda_library():
    """
    Loads the CUDA shared library and declares ctypes signatures.

    Minimal change from your v10A:
    - lib_path updated to v11_npp .so
    - process function changed to process_complete_pipeline_maps_npp
    """
    lib_path = "./vnir_swir_unified_device_v10B.so"  # <-- UPDATED
    if not os.path.exists(lib_path):
        raise FileNotFoundError(f"CUDA library not found: {lib_path}")

    lib = ctypes.CDLL(lib_path)

    # init_device_context(vw, vh, sw, sh, outw, outh)
    lib.init_device_context.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int
    ]
    lib.init_device_context.restype = ctypes.c_int

    # init_warp_maps_vnir_swir(mapx_vnir, mapy_vnir, mapx_swir, mapy_swir, outw, outh, vw, vh, sw, sh)
    lib.init_warp_maps_vnir_swir.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int
    ]
    lib.init_warp_maps_vnir_swir.restype = ctypes.c_int

    # UPDATED pipeline entrypoint (NPP remap)
    lib.process_complete_pipeline_maps_npp.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # vnir_host (bands*vh*vw)
        ctypes.POINTER(ctypes.c_float),  # swir_host (bands*sh*sw)
        ctypes.POINTER(ctypes.c_float),  # stacked_utm_host (bands*outh*outw)
        ctypes.c_int, ctypes.c_int, ctypes.c_int,  # vnir_bands, vw, vh
        ctypes.c_int, ctypes.c_int, ctypes.c_int,  # swir_bands, sw, sh
        ctypes.c_int, ctypes.c_int,              # outw, outh
        ctypes.c_int, ctypes.c_int               # interp_mode, batch_size (kept)
    ]
    lib.process_complete_pipeline_maps_npp.restype = ctypes.c_int

    lib.free_device_context.argtypes = []
    lib.free_device_context.restype = ctypes.c_int

    print("✅ CUDA v11 (NPP remap) library loaded")
    return lib

# =============================================================================
# Pair finder (unchanged structure; commented)
# =============================================================================
def find_hyperspectral_pairs(input_folder: str):
    """
    Finds VNIR/SWIR pairs by matching their filename keys.
    This is your existing logic with no structural change.
    """
    hdr_files = sorted(glob.glob(os.path.join(input_folder, "*.hdr")))
    if not hdr_files:
        return []

    entries = []
    for hdr in hdr_files:
        base = os.path.splitext(os.path.basename(hdr))[0]
        base_path = os.path.join(input_folder, base)

        possible_data = [
            base_path,
            base_path + ".bin",
            base_path + ".img",
            base_path + ".raw",
            base_path + ".dat",
        ]
        data_file = next((p for p in possible_data if os.path.exists(p)), None)
        if not data_file:
            continue

        lname = base.lower()
        if "vnir" in lname:
            tag = "vnir"
        elif "swir" in lname:
            tag = "swir"
        else:
            continue

        entries.append({"tag": tag, "hdr": hdr, "data": data_file})

    vnir_list = [e for e in entries if e["tag"] == "vnir"]
    swir_list = [e for e in entries if e["tag"] == "swir"]

    final_pairs = []
    for vnir in vnir_list:
        vkey = os.path.basename(vnir["hdr"]).lower().replace("vnir", "")
        for swir in swir_list:
            skey = os.path.basename(swir["hdr"]).lower().replace("swir", "")
            if vkey == skey:
                final_pairs.append((vnir["data"], swir["data"]))

    return final_pairs

def validate_input_files(vnir_path: str, swir_path: str) -> bool:
    """
    Basic existence checks for VNIR/SWIR and their HDR files.
    """
    checks = [
        (vnir_path, "VNIR"),
        (swir_path, "SWIR"),
        (vnir_path + ".hdr", "VNIR HDR"),
        (swir_path + ".hdr", "SWIR HDR"),
    ]
    ok = True
    for fp, name in checks:
        if not os.path.exists(fp):
            print(f"❌ Missing {name}: {fp}")
            ok = False
    return ok

def calculate_utm_zone_from_extent(extent):
    """
    extent = (west, east, south, north) in lon/lat degrees
    """
    west, east, south, north = extent
    centroid_lon = (west + east) / 2.0
    utm_zone = int((centroid_lon + 180.0) / 6.0) + 1
    return max(1, min(60, utm_zone))


def auto_utm_zone_from_dataset(path_no_ext_or_bin):
    """
    Reads geotransform of an ENVI dataset (VNIR or SWIR) and computes UTM zone
    from its lon/lat extent.
    Uses only GT + raster size (fast; no band reads).
    """
    ds = gdal.Open(path_no_ext_or_bin, gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"GDAL open failed: {path_no_ext_or_bin}")

    gt = ds.GetGeoTransform()
    w = ds.RasterXSize
    h = ds.RasterYSize

    # north-up assumed (gt[2]=gt[4]=0); if not, we can extend later
    lon0 = gt[0]
    lat0 = gt[3]
    lon1 = gt[0] + w * gt[1]
    lat1 = gt[3] + h * gt[5]

    west  = min(lon0, lon1)
    east  = max(lon0, lon1)
    south = min(lat0, lat1)
    north = max(lat0, lat1)

    ds = None
    return calculate_utm_zone_from_extent((west, east, south, north))

# =============================================================================
# Multi-threaded loader (unchanged; commented)
# =============================================================================
def _read_single_band_threadsafe(path: str, band_idx: int):
    """
    Thread-safe GDAL band read:
    - opens dataset inside the thread
    - reads band into float32
    """
    gdal.PushErrorHandler("CPLQuietErrorHandler")
    try:
        ds = gdal.Open(path, gdal.GA_ReadOnly)
        if ds is None:
            raise RuntimeError(f"GDAL open failed in thread for {path}")
        band = ds.GetRasterBand(band_idx + 1)
        arr = band.ReadAsArray()
        return band_idx, np.asarray(arr, dtype=np.float32)
    finally:
        gdal.PopErrorHandler()

def load_envi_data_mt(file_path: str, max_bands=None, n_workers=None):
    """
    Multi-threaded ENVI loader (per-band jobs).
    Keeps your structure intact.
    Returns: (data[bands, lines, samples], geotransform, projection)
    """
    if n_workers is None:
        n_workers = min(8, multiprocessing.cpu_count())

    meta_ds = gdal.Open(file_path, gdal.GA_ReadOnly)
    if meta_ds is None:
        raise RuntimeError(f"Failed to open {file_path}")

    width = meta_ds.RasterXSize
    height = meta_ds.RasterYSize
    total_bands = meta_ds.RasterCount
    bands_to_load = min(total_bands, max_bands) if max_bands else total_bands

    data = np.empty((bands_to_load, height, width), dtype=np.float32)

    futures = []
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        for b in range(bands_to_load):
            futures.append(ex.submit(_read_single_band_threadsafe, file_path, b))

        for fut in tqdm(as_completed(futures), total=len(futures),
                        desc=f"Loading {os.path.basename(file_path)}", ncols=90):
            bidx, arr = fut.result()
            data[bidx] = arr

    gt = meta_ds.GetGeoTransform()
    proj = meta_ds.GetProjection()
    meta_ds = None
    return data, gt, proj

def create_utm_projection(utm_zone: int) -> str:
    """
    Build UTM projection WKT for ENVI header.
    """
    epsg_code = 32600 + utm_zone  # WGS84 UTM Northern Hemisphere
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg_code)
    return srs.ExportToWkt()

# ============================================================================
# ENVI Header Generation (Single version)
# ============================================================================
# -----------------------------------------------------------
# Wavelength extraction (Corrected)
# -----------------------------------------------------------
def extract_wavelengths_from_headers(hdr_path, expected_bands):
    """
    Extract wavelength list from ENVI HDR file.
    Handles multi-line lists like:

    wavelength = {
    398.305
    ,400.064
    ,401.823
    }

    Returns list[float]
    """
    
    wavelengths = []

    try:
        with open(hdr_path, "r") as f:
            lines = f.readlines()

        inside_block = False
        buffer = []

        for line in lines:

            l = line.strip()

            # Detect start of wavelength block
            if l.lower().startswith("wavelength"):
                if "{" in l:
                    inside_block = True
                    part = l.split("{", 1)[1]
                    buffer.append(part)
                continue

            # Capture block contents
            if inside_block:
                if "}" in l:
                    buffer.append(l.split("}")[0])
                    break
                buffer.append(l)

        # Join all collected lines
        raw = " ".join(buffer)

        # Remove commas and split
        tokens = raw.replace(",", " ").split()

        for t in tokens:
            try:
                wavelengths.append(float(t))
            except:
                pass

        # Trim if necessary
        if len(wavelengths) > expected_bands:
            wavelengths = wavelengths[:expected_bands]

        print(f"📊 {os.path.basename(hdr_path)} → {len(wavelengths)} wavelengths extracted")

        return wavelengths

    except Exception as e:
        print(f"⚠️ Failed reading wavelengths from {hdr_path}: {e}")
        return []

# -----------------------------------------------------------
# ENVI dtype conversion
# -----------------------------------------------------------
def numpy_dtype_to_envi_code(dtype):
    """
    Map NumPy dtype → ENVI data type code
    """
    dt = np.dtype(dtype)
    if dt == np.uint8:    return 1
    if dt == np.int16:    return 2
    if dt == np.int32:    return 3
    if dt == np.float32:  return 4
    if dt == np.float64:  return 5
    if dt == np.complex64:return 6
    if dt == np.complex128:return 9
    if dt == np.int8:     return 12
    if dt == np.uint16:   return 13
    if dt == np.uint32:   return 14
    if dt == np.int64:    return 15
    if dt == np.uint64:   return 16
    raise ValueError(f"Unsupported dtype for ENVI: {dt}")




# -----------------------------------------------------------
# ENVI header writer Fast UPDATED
# -----------------------------------------------------------
def write_envi_header_fast(
    hdr_path,
    vnir_bands,
    swir_bands,
    samples,
    lines,
    array_dtype,
    interleave="bsq",
    sensor_type="Hyperspectral",
    byte_order=0,
    map_info=None,
    projection_wkt=None,
    wavelengths=None,
    vnir_prefix="VNIR",
    swir_prefix="SWIR",
):
    """
    Ultra-fast ENVI header writer.
    - Uses list-append + join (fast)
    - Shows a tiny tqdm for user feedback (HDR write is quick)
    - Parameters:
        hdr_path : full path to .hdr to write
        vnir_bands, swir_bands : ints
        samples, lines : output width/height
        array_dtype : numpy dtype (e.g. np.float32) or string
        map_info : preformatted ENVI map_info string (e.g. "UTM,1.000,1.000,...")
        projection_wkt : WKT string (ENVI coordinate system)
        wavelengths : list of floats (vnir + swir)
    """
    # ---------------------------------------------------------
    # 1) Map NumPy dtype -> ENVI datatype code
    # ---------------------------------------------------------
    def numpy_dtype_to_envi_code(dtype):
        mapping = {
            "uint8": 1,
            "int16": 2,
            "int32": 3,
            "float32": 4,
            "float64": 5,
            "complex64": 6,
            "complex128": 9,
            "uint16": 12,
            "uint32": 13,
            "int64": 14,
            "uint64": 15,
        }
        return mapping.get(str(dtype), 4)  # default float32

    envi_dtype = numpy_dtype_to_envi_code(array_dtype)

    # ---------------------------------------------------------
    # 2) Timestamp + band counts
    # ---------------------------------------------------------
    timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    total_bands = vnir_bands + swir_bands

    # ---------------------------------------------------------
    # 3) Start HDR lines
    #    Use a list, append strings, and join at the end (FAST)
    # ---------------------------------------------------------
    hdr_lines = []
    hdr_lines.append("ENVI\n")
    hdr_lines.append(f"description = {{ VNIR-SWIR stacked cube, generated: {timestamp} }}\n")
    hdr_lines.append(f"samples = {int(samples)}\n")
    hdr_lines.append(f"lines   = {int(lines)}\n")
    hdr_lines.append(f"bands   = {int(total_bands)}\n")
    hdr_lines.append("header offset = 0\n")
    hdr_lines.append("file type = ENVI Standard\n")
    hdr_lines.append(f"data type = {envi_dtype}\n")
    hdr_lines.append(f"interleave = {interleave}\n")
    hdr_lines.append(f"sensor type = {sensor_type}\n")
    hdr_lines.append(f"byte order = {byte_order}\n")
    hdr_lines.append("data ignore value = -9999\n")

    # ---------------------------------------------------------
    # 4) MAP INFO
    # ---------------------------------------------------------
    if map_info:
        cleaned = map_info.replace(", ", ",")
        hdr_lines.append(f"map info = {{{cleaned}}}\n")

    # ---------------------------------------------------------
    # 5) PROJECTION STRING
    # ---------------------------------------------------------
    if projection_wkt:
        hdr_lines.append(f"coordinate system string = {{{projection_wkt}}}\n")
    else:
        hdr_lines.append('coordinate system string = {GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]]}\n')

    hdr_lines.append("wavelength units = Nanometers\n")
   
    # ---------------------------------------------------------
    # 6) BAND NAMES — fast assembly using list-join
    # ---------------------------------------------------------
    # Band names (fast append)
    hdr_lines.append("band names = {\n")

    # VNIR bands
    for i in range(vnir_bands):
        sep = "," if i < total_bands - 1 else ""
        hdr_lines.append(f" Layer (Resize (Band {i+1}:{vnir_prefix}):resized_VNIR){sep}\n")

    # SWIR bands
    for j in range(swir_bands):
        idx = vnir_bands + j
        sep = "," if idx < total_bands - 1 else ""
        hdr_lines.append(f" Layer (Band {j+1}:{swir_prefix}){sep}\n")
    hdr_lines.append("}\n")

    # ---------------------------------------------------------
    # 7) WAVELENGTHS —
    #    write in chunks of 6 per line (ENVI-style)
    # ---------------------------------------------------------  
    if wavelengths:
        hdr_lines.append("wavelength = {\n")
        for i, wl in enumerate(wavelengths):
            sep = "," if i < len(wavelengths) - 1 else ""
            hdr_lines.append(f" {float(wl):.6f}{sep}")
            if (i + 1) % 6 == 0 or i == len(wavelengths) - 1:
                hdr_lines.append("\n")
            else:
                hdr_lines.append(" ")
        hdr_lines.append("}\n")

    # ---------------------------------------------------------
    # 8) WRITE OUT FILE WITH PROGRESS BAR
    # ---------------------------------------------------------
    # write file (fast single write) with tiny progress indicator
    print("📝 Writing ENVI header...")
    with tqdm(total=1, desc="HDR Write", ncols=60) as bar:
        text = "".join(hdr_lines)
        with open(hdr_path, "w", encoding="utf-8") as fh:
            fh.write(text)
        bar.update(1)

    print(f"[HDR] ENVI header written → {hdr_path}")

# =============================================================================
# Output grid + pixel size (unchanged structure; commented)
# =============================================================================
def pixel_size_m_from_swir_gt(swir_gt, utm_zone):
    """
    Accurate SWIR pixel size in meters:
    - transform adjacent SWIR pixel centers to UTM using pyproj
    - measure spacing in meters
    """
    lon0 = swir_gt[0] + 0.5 * swir_gt[1]
    lat0 = swir_gt[3] + 0.5 * swir_gt[5]
    lon1 = swir_gt[0] + 1.5 * swir_gt[1]
    lat1 = lat0
    lon2 = lon0
    lat2 = swir_gt[3] + 1.5 * swir_gt[5]

    t_fwd = Transformer.from_crs("EPSG:4326", f"EPSG:326{utm_zone}", always_xy=True)
    e0, n0 = t_fwd.transform(lon0, lat0)
    e1, n1 = t_fwd.transform(lon1, lat1)
    e2, n2 = t_fwd.transform(lon2, lat2)

    px = abs(e1 - e0)
    py = abs(n2 - n0)
    return float((px + py) / 2.0)

def calculate_output_utm_grid_aligned(vnir_extent, swir_extent, utm_zone, pixel_size):
    """
    Defines the output UTM grid from intersection extent, snapped to pixel grid.
    Keeps your structure intact.
    """
    inter_minx = max(vnir_extent[0], swir_extent[0])
    inter_maxx = min(vnir_extent[1], swir_extent[1])
    inter_miny = max(vnir_extent[2], swir_extent[2])
    inter_maxy = min(vnir_extent[3], swir_extent[3])

    if inter_minx >= inter_maxx or inter_miny >= inter_maxy:
        raise ValueError("❌ No overlapping area between VNIR and SWIR")

    src_srs = osr.SpatialReference()
    src_srs.ImportFromEPSG(4326)
    src_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

    tgt_srs = osr.SpatialReference()
    tgt_srs.ImportFromEPSG(32600 + utm_zone)
    tgt_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

    transformer = osr.CoordinateTransformation(src_srs, tgt_srs)

    corners_gcs = [
        (inter_minx, inter_maxy),
        (inter_maxx, inter_maxy),
        (inter_maxx, inter_miny),
        (inter_minx, inter_miny),
    ]
    corners_utm = [transformer.TransformPoint(lon, lat) for lon, lat in corners_gcs]
    eastings = [c[0] for c in corners_utm]
    northings = [c[1] for c in corners_utm]

    min_e, max_e = min(eastings), max(eastings)
    min_n, max_n = min(northings), max(northings)

    # snap to pixel grid (GDAL-style)
    ul_e = math.floor(min_e / pixel_size) * pixel_size
    ul_n = math.ceil(max_n / pixel_size) * pixel_size

    width  = max(1, int(math.ceil((max_e - ul_e) / pixel_size)))
    height = max(1, int(math.ceil((ul_n - min_n) / pixel_size)))

    geotransform = (ul_e, pixel_size, 0.0, ul_n, 0.0, -pixel_size)

    return {
        "width": width,
        "height": height,
        "geotransform": geotransform,
        "pixel_size": pixel_size,
    }

# =============================================================================
# Map building (unchanged structure; commented)
# =============================================================================
def build_output_utm_centers(grid_info):
    """
    Build output pixel CENTER coordinates in UTM.
    Using centers avoids half-pixel shifts.
    """
    gt = grid_info["geotransform"]
    outw = grid_info["width"]
    outh = grid_info["height"]

    xs = gt[0] + (np.arange(outw, dtype=np.float64) + 0.5) * gt[1]
    ys = gt[3] + (np.arange(outh, dtype=np.float64) + 0.5) * gt[5]

    E = np.tile(xs, (outh, 1))
    N = np.tile(ys.reshape(-1, 1), (1, outw))
    return E, N

def lonlat_to_pixel_north_up(lon, lat, gt):
    """
    Convert lon/lat -> pixel coords using north-up affine geotransform.
    Works when gt[2]=gt[4]=0 (your ENVI Geographic rasters are typically north-up).
    """
    x = (lon - gt[0]) / gt[1]
    y = (lat - gt[3]) / gt[5]
    return x, y

def build_utm_to_source_pixel_maps(grid_info, utm_zone, vnir_gt, swir_gt):
    """
    Builds the two required maps:
    output UTM -> VNIR pixel coords
    output UTM -> SWIR pixel coords
    """
    E, N = build_output_utm_centers(grid_info)

    # inverse projection: UTM -> lon/lat
    t_inv = Transformer.from_crs(f"EPSG:326{utm_zone}", "EPSG:4326", always_xy=True)
    lon, lat = t_inv.transform(E, N)

    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)

    # lon/lat -> pixel coords in each source image grid
    vnir_x, vnir_y = lonlat_to_pixel_north_up(lon, lat, vnir_gt)
    swir_x, swir_y = lonlat_to_pixel_north_up(lon, lat, swir_gt)

    return (
        np.asarray(vnir_x, dtype=np.float32),
        np.asarray(vnir_y, dtype=np.float32),
        np.asarray(swir_x, dtype=np.float32),
        np.asarray(swir_y, dtype=np.float32),
    )

# =============================================================================
# Processing (MINIMAL CHANGE: call NPP-remap entrypoint)
# =============================================================================
def process_hyperspectral_pair_unified(lib: ctypes.CDLL, vnir_path: str, swir_path: str, 
                                    output_folder: str, utm_zone: int, interp_mode: int = 3,
                                    batch_size: int = 20, enable_validation: bool = True) -> Tuple[str, str]:
    """
    Pipeline for one VNIR/SWIR pair:
    1) Load VNIR/SWIR with MT loader
    2) Compute intersection output grid (UTM)
    3) Build VNIR and SWIR maps (UTM->pixel)
    4) init GPU buffers + maps
    5) run CUDA pipeline (NPP remap) to write output cube
    6) flush output + generate ENVI header (paste your working block)
    """
    T = {}  # store timings for each step
    pipeline_start = time.time()   # total timing

    print(f"\n{'='*60}")
    print(f"🚀 PROCESSING: {os.path.basename(vnir_path)}")
    print(f"{'='*60}")

    base_name = os.path.splitext(os.path.basename(vnir_path))[0]
    output_base = os.path.join(output_folder, f"{base_name}_utm_processed")
    output_bin = output_base + ".bin"
    output_hdr = output_base + ".hdr"

    # Remove existing outputs (safe)
    for existing_file in (output_bin, output_hdr):
        try:
            if os.path.exists(existing_file):
                os.remove(existing_file)
        except Exception:
            pass

    # -----------------------
    # 1) Load inputs (CPU)
    # -----------------------
    step_start = time.time()
    print("\n1. 📥 LOADING INPUT DATA")

    # Decide worker count dynamically 
    vnir_workers = min(4, multiprocessing.cpu_count())   # hyperspectral optimized
    swir_workers = min(3, multiprocessing.cpu_count())   # best throughput
    print(f"🔧 VNIR loader using {vnir_workers} threads (CPU cores = {multiprocessing.cpu_count()})")
    print(f"🔧 SWIR loader using {swir_workers} threads")

    # VNIR READ TIMING
    t0 = time.time()
    vnir_data, vnir_gt, vnir_proj = load_envi_data_mt(
        vnir_path, max_bands=VNIR_BAND_LIMIT, n_workers=vnir_workers
    )
    t_vnir_read = time.time() - t0
    print(f"⏱️ VNIR READ TIME: {t_vnir_read:.3f} sec")

    # SWIR READ TIMING
    t0 = time.time()
    swir_data, swir_gt, swir_proj = load_envi_data_mt(
        swir_path, max_bands=None, n_workers=swir_workers
    )
    t_swir_read = time.time() - t0
    print(f"⏱️ SWIR READ TIME: {t_swir_read:.3f} sec")

    vnir_bands, vh, vw = vnir_data.shape
    swir_bands, sh, sw = swir_data.shape

    # -----------------------
    # 2) Compute extents from GT (fast)
    # -----------------------
    vnir_minx = min(vnir_gt[0], vnir_gt[0] + vw * vnir_gt[1])
    vnir_maxx = max(vnir_gt[0], vnir_gt[0] + vw * vnir_gt[1])
    vnir_maxy = max(vnir_gt[3], vnir_gt[3] + vh * vnir_gt[5])
    vnir_miny = min(vnir_gt[3], vnir_gt[3] + vh * vnir_gt[5])

    swir_minx = min(swir_gt[0], swir_gt[0] + sw * swir_gt[1])
    swir_maxx = max(swir_gt[0], swir_gt[0] + sw * swir_gt[1])
    swir_maxy = max(swir_gt[3], swir_gt[3] + sh * swir_gt[5])
    swir_miny = min(swir_gt[3], swir_gt[3] + sh * swir_gt[5])

    vnir_extent = (vnir_minx, vnir_maxx, vnir_miny, vnir_maxy)
    swir_extent = (swir_minx, swir_maxx, swir_miny, swir_maxy)

    # -----------------------
    # 3) Define output grid (UTM) at SWIR meter resolution
    # -----------------------
    pixel_size = pixel_size_m_from_swir_gt(swir_gt, utm_zone)
    grid_info = calculate_output_utm_grid_aligned(vnir_extent, swir_extent, utm_zone, pixel_size)

    outw = grid_info["width"]
    outh = grid_info["height"]

    # -----------------------
    # 4) Build maps (CPU)
    # -----------------------
    mapx_vnir, mapy_vnir, mapx_swir, mapy_swir = build_utm_to_source_pixel_maps(
        grid_info, utm_zone, vnir_gt, swir_gt
    )

    # -----------------------
    # 5) Init GPU context + maps (one-time allocations)
    # -----------------------
    rc = lib.init_device_context(vw, vh, sw, sh, outw, outh)
    if rc != 0:
        raise RuntimeError(f"init_device_context failed: {rc}")

    rc = lib.init_warp_maps_vnir_swir(
        mapx_vnir.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mapy_vnir.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mapx_swir.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mapy_swir.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int(outw), ctypes.c_int(outh),
        ctypes.c_int(vw), ctypes.c_int(vh),
        ctypes.c_int(sw), ctypes.c_int(sh)
    )
    if rc != 0:
        raise RuntimeError(f"init_warp_maps_vnir_swir failed: {rc}")

    # -----------------------
    # 6) Prepare output memmap (BSQ)
    # -----------------------
    total_bands = vnir_bands + swir_bands
    output_size = total_bands * outh * outw * 4

    with open(output_bin, "wb") as f:
        f.truncate(output_size)

    out_cube = np.memmap(output_bin, dtype=np.float32, mode="r+", shape=(total_bands, outh, outw))

    # -----------------------
    # 7) Run CUDA NPP Remap pipeline
    # -----------------------
    t0 = time.time()
    rc = lib.process_complete_pipeline_maps_npp(  # <-- UPDATED CALL
        vnir_data.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        swir_data.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_cube.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int(vnir_bands), ctypes.c_int(vw), ctypes.c_int(vh),
        ctypes.c_int(swir_bands), ctypes.c_int(sw), ctypes.c_int(sh),
        ctypes.c_int(outw), ctypes.c_int(outh),
        ctypes.c_int(interp_mode),
        ctypes.c_int(batch_size),
    )
    if rc != 0:
        raise RuntimeError(f"process_complete_pipeline_maps_npp failed: {rc}")

    print(f"\n⏱️ GPU time (NPP remap): {time.time() - t0:.2f} sec")

    out_cube.flush()
    del out_cube

    # -----------------------------------------------------------
    # 8. HEADER CREATION
    # -----------------------------------------------------------
    print("\n8. 📄 CREATING OUTPUT HEADER")
    vnir_hdr = vnir_path + ".hdr"
    swir_hdr = swir_path + ".hdr"

    vnir_wl = extract_wavelengths_from_headers(vnir_hdr, vnir_bands)
    swir_wl = extract_wavelengths_from_headers(swir_hdr, swir_bands)

    print("First 10 VNIR wavelengths:", vnir_wl[:10])
    print("First 10 SWIR wavelengths:", swir_wl[:10])

    #CRITICAL: Trim VNIR wavelengths to actual loaded bands
    vnir_wl = vnir_wl[:vnir_bands]
    wavelengths = vnir_wl + swir_wl

    gt = grid_info['geotransform']
    print("DEBUG GT:", gt)
    
    pixel_size_x = abs(gt[1])
    pixel_size_y = abs(gt[5])
    #pixel_size_y = -abs(gt[5])

    header_metadata = {
        'samples': grid_info['width'],
        'lines': grid_info['height'],
        'bands': total_bands,
        'vnir_bands': vnir_bands,
        'data_type': 4,
        'interleave': 'bsq',
        'sensor_type': 'Hyperspectral',
        #'map_info': f"UTM,1.000,1.000,{gt[0]:.3f},{gt[3]:.3f},{pixel_size_x:.10f},{pixel_size_y:.10f},{utm_zone},North,WGS-84,units=Meters",
        'map_info': f"UTM,1.000,1.000,{gt[0]:.12f},{gt[3]:.12f},{pixel_size_x:.12f},{pixel_size_y:.12f},{utm_zone},North,WGS-84,units=Meters",
        'projection_wkt': create_utm_projection(utm_zone),
        'wavelengths': wavelengths,
        'wavelength_units': 'Nanometers'
    }

    hdr_map_info = header_metadata['map_info']
    projection_wkt = header_metadata['projection_wkt']

    base_name_only = base_name.replace("vnir_", "")  # strip leading vnir_
    vnir_prefix = f"vnir_{base_name_only}"
    swir_prefix = f"swir_{base_name_only}"

    write_envi_header_fast(
        hdr_path=output_hdr,
        vnir_bands=vnir_bands,
        swir_bands=swir_bands,
        samples=grid_info['width'],
        lines=grid_info['height'],
        array_dtype=np.float32,
        interleave="bsq",
        sensor_type="Hyperspectral",
        byte_order=0,
        map_info=hdr_map_info,
        projection_wkt=projection_wkt,
        wavelengths=wavelengths,
        vnir_prefix=vnir_prefix,
        swir_prefix=swir_prefix
    )

    total_pipeline_time = time.time() - pipeline_start
    print(f"\n🎉 PROCESSING COMPLETE")
    print(f"   Output: {output_bin}")
    print(f"   Total bands: {total_bands}")
    print(f"   TOTAL PIPELINE TIME: {total_pipeline_time:.2f} seconds")

    lib.free_device_context()
    return output_bin, output_hdr

# ============================================================
# GDAL VERIFICATION FUNCTION
# ============================================================
# Replace your existing verify_geotransform_with_gdal() with this function
def verify_geotransform_with_gdal(src_path, output_bin_path, utm_zone, tolerance_factor=0.5):
    """
    Verify geotransform by:
      1) making a tiny VRT with band 1 and last band from src_path
      2) asking GDAL to warp that VRT into the exact grid produced by the CUDA pipeline
         by passing explicit xRes, yRes, and outputBounds (and targetAlignedPixels=True).
      3) Comparing GDAL Warp geotransform vs the CUDA output geotransform (from the .hdr).
    Parameters:
      - src_path: VNIR source file (used only for VRT subset)
      - output_bin_path: path to the CUDA-generated .bin (or full base name). The function
                         tries to open the associated .hdr to read geotransform/size.
      - utm_zone: integer UTM zone (e.g. 44)
      - tolerance_factor: multiple of pixel-size allowed as "ok" (default 0.5 => half-pixel)
    """
    print("\n🔎 VERIFYING GEOTRANSFORM USING GDAL WARP (BAND 1 & LAST BAND)...")

    # --- open src dataset (to create small VRT subset) ---
    src_ds = gdal.Open(src_path, gdal.GA_ReadOnly)
    if src_ds is None:
        print("❌ Could not open source dataset for verification.")
        return

    band_count = src_ds.RasterCount
    if band_count < 2:
        print("❌ Not enough bands to verify (need >=2).")
        return

    # create a tiny VRT with band 1 and band N (fast, in-memory)
    subset_vrt = '/vsimem/subset_tmp.vrt'
    try:
        #For GDAL 3.11.0
        # gdal.Translate(
        #     destNameOrDestDS=subset_vrt,    # <-- positional arg 1
        #     srcDSOrSrcDSTab=src_ds,         # <-- positional arg 2
        #     bandList=[1, band_count],
        #     format='VRT'
        # )
        #Python bindings still require positional arguments
        gdal.Translate(subset_vrt, src_ds, bandList=[1, band_count], format='VRT') 

    except Exception as e:
        print(f"❌ gdal.Translate failed: {e}")
        return

    # --- Read CUDA output header (must exist alongside .bin) ---
    # allow user to pass either .bin or base path; try to open HDR adjacent to it
    # ---------------------------------------------------------
    # OPEN CUDA OUTPUT (ALWAYS THE BIN FILE, NEVER THE HDR)
    # ---------------------------------------------------------
    cuda_path = output_bin_path

    # If HDR accidentally passed → convert to BIN
    if cuda_path.endswith(".hdr"):
        cuda_path = cuda_path[:-4]

    if not os.path.exists(cuda_path):
        print(f"❌ CUDA data file missing: {cuda_path}")
        return

    cuda_ds = gdal.Open(cuda_path, gdal.GA_ReadOnly)
    if cuda_ds is None:
        print(f"❌ GDAL cannot open CUDA dataset: {cuda_path}")
        return

    gt_cuda = cuda_ds.GetGeoTransform()
    cuda_w = cuda_ds.RasterXSize
    cuda_h = cuda_ds.RasterYSize

    print("🔹 CUDA Output GeoTransform (from HDR):")
    print(f"   gt = {gt_cuda}")
    print(f"   size = {cuda_w} x {cuda_h}")

    # compute output bounds in target (UTM) coordinates:
    # NOTE: geotransform = (originX, pixelWidth, rotX, originY, rotY, pixelHeight(which is negative))
    origin_x = gt_cuda[0]
    pixel_w = gt_cuda[1]
    rot_x = gt_cuda[2]
    origin_y = gt_cuda[3]
    rot_y = gt_cuda[4]
    pixel_h = gt_cuda[5]

    # compute min/max (outputBounds expects minX, minY, maxX, maxY in target CRS)
    min_x = origin_x
    max_x = origin_x + cuda_w * pixel_w
    max_y = origin_y
    min_y = origin_y + cuda_h * pixel_h  # pixel_h is negative

    # Ensure ordering minX < maxX, minY < maxY
    xmin, xmax = min(min_x, max_x), max(min_x, max_x)
    ymin, ymax = min(min_y, max_y), max(min_y, max_y)

    # DST SRS
    dst_srs = f"EPSG:326{int(utm_zone)}"

    warp_out = '/vsimem/warp_tmp'

    print("⚡   Running GDAL Warp on VRT subset with EXACT grid params:")
    print(f"   dstSRS: {dst_srs}")
    print(f"   xRes: {abs(pixel_w):.12f}, yRes: {abs(pixel_h):.12f}")
    print(f"   outputBounds: ({xmin:.6f}, {ymin:.6f}, {xmax:.6f}, {ymax:.6f})")
    print("    targetAlignedPixels: True")

    try:
        # Use explicit xRes/yRes, outputBounds, and targetAlignedPixels=True
        # Use warpOptions to request multi-threading when supported
        gdal.Warp(
            destNameOrDestDS=warp_out,
            srcDSOrSrcDSTab=subset_vrt,
            dstSRS=dst_srs,
            format='ENVI',
            resampleAlg=gdal.GRA_Bilinear,
            xRes=abs(pixel_w),
            yRes=abs(pixel_h),
            outputBounds=(xmin, ymin, xmax, ymax),
            targetAlignedPixels=True,
            warpOptions=["NUM_THREADS=ALL_CPUS"]
        )
    except Exception as e:
        print(f"❌ GDAL Warp failed: {e}")
        return

    warp_ds = gdal.Open(warp_out, gdal.GA_ReadOnly)
    if warp_ds is None:
        warp_ds = gdal.Open(warp_out + ".hdr", gdal.GA_ReadOnly)
    if warp_ds is None:
        print("❌ GDAL warp failed: ENVI dataset incomplete in /vsimem.")
        return

    gt_gdal = warp_ds.GetGeoTransform()
    print("🔹 GDAL Warp GeoTransform (aligned to CUDA grid):")
    print(f"   gt = {gt_gdal}")

    # Differences (CUDA - GDAL)
    diff = [gt_cuda[i] - gt_gdal[i] for i in range(6)]

    print("\n📊 GEOTRANSFORM DIFFERENCES (CUDA - GDAL):")
    print(f"   UL_Easting difference     : {diff[0]:.6f} m")
    print(f"   Pixel size X difference   : {diff[1]:.8f} m")
    print(f"   Rotation X term difference: {diff[2]:.12f}")
    print(f"   UL_Northing difference    : {diff[3]:.6f} m")
    print(f"   Rotation Y term difference: {diff[4]:.12f}")
    print(f"   Pixel size Y difference   : {diff[5]:.8f} m")

    # Evaluate tolerance (half-pixel default)
    pixel_diag = max(abs(pixel_w), abs(pixel_h))
    tol = tolerance_factor * pixel_diag
    if abs(diff[0]) <= tol and abs(diff[3]) <= tol and abs(diff[1]) <= tol and abs(diff[5]) <= tol:
        print(f"\n✅ GEOTRANSFORM MATCH WITHIN TOLERANCE ({tolerance_factor}×pixel = {tol:.6f} m)")
    else:
        print(f"\n❗ GEOTRANSFORM DIFFERENCE EXCEEDS TOLERANCE ({tolerance_factor}×pixel = {tol:.6f} m)")
        print("  Suggestion:")
        print("   - Ensure the CUDA grid origin & pixel size are computed identically to the header values.")
        print("   - Use exact xRes/yRes and outputBounds in your pipeline (as we do here).")
        print("   - If mismatch remains, check whether the CUDA pipeline used a different UTM zone/hemisphere or rounding step.")
        print("   - You can also try a more exact transform via pyproj to cross-validate transformed corners.")
    print("\n✅ GDAL verification completed.\n")


# ============================================================
# MULTI-THREADED MAIN EXECUTION FUNCTION
# ============================================================
def main():
    """
    Thread-safe main() with unified CUDA pipeline
    """
    print("\n🌅 HYPERSPECTRAL PROCESSING PIPELINE — UNIFIED MODE")
    print("===================================================")

    if len(sys.argv) < 4:
        print("Usage: python unified_pipeline.py <input_folder> <output_folder> <interp_mode>")
        print("  interp_mode: 1=nearest, 2=linear, 3=cubic")
        sys.exit(1)

    input_folder = sys.argv[1]
    output_folder = sys.argv[2]
    interp_mode = int(sys.argv[3])
    os.makedirs(output_folder, exist_ok=True)

    # -------------------------------------------------------------
    # Load CUDA shared library once (outside worker threads)
    # -------------------------------------------------------------
    print("\n🔧 Loading CUDA library...")
    lib = load_and_configure_unified_cuda_library()

    # -------------------------------------------------------------
    # Detect VNIR/SWIR pairs
    # -------------------------------------------------------------
    print("\n🔍 Scanning for VNIR–SWIR pairs...")
    pairs = find_hyperspectral_pairs(input_folder)

    if not pairs:
        print("❌ No VNIR–SWIR pairs found.")
        sys.exit(1)

    print(f"📁 Found {len(pairs)} VNIR–SWIR pair(s)\n")

    # -------------------------------------------------------------
    # Multi-threading setup
    # -------------------------------------------------------------
    max_workers = min(1, len(pairs))
    print(f"🚀 Launching multi-threaded processing with {max_workers} workers...\n")

    start_time = time.time()

    # -------------------------------------------------------------
    # Worker function (THREAD-SAFE VERSION)
    # -------------------------------------------------------------
    def worker(vnir_path, swir_path, pair_idx):
        try:
            # Compute UTM zone from VNIR dataset
            utm_zone = auto_utm_zone_from_dataset(vnir_path)
            print(f"🔢 Auto-detected UTM zone: {utm_zone}")

            if not validate_input_files(vnir_path, swir_path):
                return (pair_idx, vnir_path, swir_path, "Invalid file(s)", False)

            out_bin, out_hdr = process_hyperspectral_pair_unified(
                lib,
                vnir_path,
                swir_path,
                output_folder,
                utm_zone=utm_zone,          # <-- now an integer
                interp_mode=interp_mode,
                batch_size=20,
                enable_validation=True
            )
            return (pair_idx, vnir_path, swir_path, out_bin, True)

        except Exception as e:
            return (pair_idx, vnir_path, swir_path, f"Exception: {e}", False)

    # Submit jobs to thread pool
    futures = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for idx, (vnir_path, swir_path) in enumerate(pairs, start=1):
            futures.append(executor.submit(worker, vnir_path, swir_path, idx))

        for f in as_completed(futures):
            pair_idx, vnir_path, swir_path, result, ok = f.result()

            if ok:
                print(f"\n✅ Pair {pair_idx} processed successfully")
                print(f"   VNIR: {os.path.basename(vnir_path)}")
                print(f"   SWIR: {os.path.basename(swir_path)}")

                verify_geotransform_with_gdal(
                    src_path=vnir_path,
                    output_bin_path=result,
                    utm_zone=44,
                    tolerance_factor=0.5
                )
            else:
                print(f"\n❌ Pair {pair_idx} FAILED")
                print(f"   VNIR: {os.path.basename(vnir_path)}")
                print(f"   SWIR: {os.path.basename(swir_path)}")
                print(f"   Reason: {result}")

    total = time.time() - start_time
    print("\n🎊 PIPELINE COMPLETED")
    print(f"   Total pairs processed : {len(pairs)}")
    print(f"   Total time            : {total:.2f} sec")
    print("   Output folder         :", output_folder)
    print("===================================================\n")

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print("An error occurred:", e)
        traceback.print_exc()
        sys.exit(1)

