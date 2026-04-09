###########In this veriosn the Byte input (8-bit) tiff is read as Band Interleaved & the written the outputas Byte Tiff
############## Version: CUDA-based VNIR-to-SWIR Resampling + Band Stacking using GDAL
############## Input: VNIR and SWIR float32 TIFFs (Band Interleaved)
############## Output: Band stacked ENVI (SWIR + Downsampled VNIR)
############ This version V3, work planned to reduce the TIFF IO times by oprimization python code ...
############ This version V3,status bar tqdm also implemented for stacking 
############ This version V4 WriteArray is replaced by WriteRaster for I/O TAT improvement
############ This version V5, multi threading with Batch Folder Processing python code & adding NoData = 0 tag
############ This version V8, the outputs are written in ENVI Format (.hdr + .bin) instead of .tiff files
############----> Resulting in thread contention and becoming too slow for more than one strip (going to V9 for solution)
############ This version V9, Bypass GDAL for .bin write and instead directly dump the contiguous NumPy array:
############----> with tofile() / single write() (no per-band small writes). This solved thread contention.
############ This version V9C_Batch Added batch processing for large strips to prevent memory issues
############ Also  (modified: geographic (lat/lon) georeferencing in .hdr/.bin)

#| Feature              | VNIR File                        | SWIR File                        |
#| -------------------- | -------------------------------- | -------------------------------- |
#| **File**             | `vnir_imgeos_rf_multi_or_strip1` | `swir_imgeos_rf_multi_or_strip1` |
#| **Spatial Size**     | 1198 × 4448                      | 716 × 3226                       |
#| **Bands**            | 343                              | 270 (approx.)                    |
#| **Wavelength Range** | 398.3 nm – 1001.6 nm             | 893.8 nm – 2508.9 nm             |
#| **Pixel Size**       | 0.394 µdeg × 0.380 µdeg          | 0.554 µdeg × 0.533 µdeg          |
#| **Spectral Domain**  | Visible-NIR                      | Shortwave Infrared               |
