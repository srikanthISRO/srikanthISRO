#include <cuda_runtime.h>
#include <npp.h>
#include <nppi_geometry_transforms.h>
#include <math.h>
#include <stdio.h>

#ifndef NAN
#define NAN __int_as_float(0x7fffffff)
#endif


#define CUDA_CHECK(call)                                      \
	do {                                                          \
		cudaError_t err = call;                                   \
		if (err != cudaSuccess) {                                 \
			printf("CUDA ERROR: %s (%s:%d)\n",                    \
					cudaGetErrorString(err), __FILE__, __LINE__);  \
			return -1;                                            \
		}                                                         \
	} while(0)



//======================================================
// GLOBAL GPU BUFFERS
//======================================================
static float *g_mapx_vnir = nullptr;
static float *g_mapy_vnir = nullptr;

static float *g_mapx_swir = nullptr;
static float *g_mapy_swir = nullptr;

static unsigned char *g_valid_mask = nullptr;

static float *g_src_vnir = nullptr;
static float *g_src_swir = nullptr;

static float *g_dst = nullptr;

static float *g_ref_vnir = nullptr;
static float *g_ref_swir = nullptr;



//======================================================
// CUDA KERNELS
//======================================================
__global__ void build_overlap_mask(
		const float* ref_vnir,
		const float* ref_swir,
		unsigned char* valid_mask,
		int total_pixels)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;

	if(idx >= total_pixels) return;

	float v = ref_vnir[idx];
	float s = ref_swir[idx];

	bool v_valid =
		(!isnan(v)) &&
		(v > 0.0f);

	bool s_valid =
		(!isnan(s)) &&
		(s > 0.0f);

	valid_mask[idx] =
		(v_valid && s_valid) ? 1 : 0;
}


__global__ void apply_mask_nan(
		float* image,
		const unsigned char* valid_mask,
		int total_pixels)
{
	int idx =
		blockIdx.x * blockDim.x + threadIdx.x;

	if(idx >= total_pixels) return;

	if(valid_mask[idx] == 0)
		image[idx] = nanf("");
}



//======================================================
// NPP INTERP HELPER
//======================================================
	static inline NppiInterpolationMode
to_npp_interp(int interp_mode)
{
	if(interp_mode == 1) return NPPI_INTER_NN;
	if(interp_mode == 2) return NPPI_INTER_LINEAR;

	return NPPI_INTER_CUBIC;
}



//======================================================
// REMAP HELPER
//======================================================
static int remap_band_32f_C1R(
		const float *d_src,
		int src_w,
		int src_h,

		const float *d_mapx,
		const float *d_mapy,

		float *d_dst,

		int outw,
		int outh,

		int interp_mode)
{
	NppiSize srcSize = {src_w, src_h};
	NppiRect srcROI  = {0,0,src_w,src_h};
	NppiSize dstSize = {outw,outh};

	int srcStep = src_w*sizeof(float);
	int dstStep = outw*sizeof(float);
	int mapStep = outw*sizeof(float);

	NppStatus st =
		nppiRemap_32f_C1R(
				d_src,
				srcSize,
				srcStep,
				srcROI,

				d_mapx,
				mapStep,

				d_mapy,
				mapStep,

				d_dst,
				dstStep,
				dstSize,

				to_npp_interp(interp_mode)
				);

	if(st != NPP_SUCCESS)
	{
		printf("NPP ERROR: %d\n",(int)st);
		return -1;
	}

	return 0;
}




//======================================================
// EXPORTED FUNCTIONS
//======================================================
extern "C" {



	//------------------------------------------------------
	// INIT DEVICE
	//------------------------------------------------------
	int init_device_context(
			int vw,int vh,
			int sw,int sh,
			int outw,int outh)
	{
		size_t vnir_bytes =
			vw*vh*sizeof(float);

		size_t swir_bytes =
			sw*sh*sizeof(float);

		size_t out_bytes =
			outw*outh*sizeof(float);

		size_t mask_bytes =
			outw*outh*sizeof(unsigned char);


		CUDA_CHECK(cudaMalloc(&g_src_vnir,vnir_bytes));
		CUDA_CHECK(cudaMalloc(&g_src_swir,swir_bytes));

		CUDA_CHECK(cudaMalloc(&g_dst,out_bytes));

		CUDA_CHECK(cudaMalloc(&g_ref_vnir,out_bytes));
		CUDA_CHECK(cudaMalloc(&g_ref_swir,out_bytes));

		CUDA_CHECK(cudaMalloc(&g_valid_mask,mask_bytes));

		printf("✅ Device Context Initialized\n");

		return 0;
	}



	//------------------------------------------------------
	// INIT MAPS
	//------------------------------------------------------
	int init_warp_maps_vnir_swir(
			const float *mapx_vnir_host,
			const float *mapy_vnir_host,

			const float *mapx_swir_host,
			const float *mapy_swir_host,

			int outw,
			int outh,

			int vw,
			int vh,

			int sw,
			int sh)
	{
		size_t map_bytes =
			outw*outh*sizeof(float);

		CUDA_CHECK(cudaMalloc(&g_mapx_vnir,map_bytes));
		CUDA_CHECK(cudaMalloc(&g_mapy_vnir,map_bytes));

		CUDA_CHECK(cudaMalloc(&g_mapx_swir,map_bytes));
		CUDA_CHECK(cudaMalloc(&g_mapy_swir,map_bytes));


		CUDA_CHECK(cudaMemcpy(
					g_mapx_vnir,
					mapx_vnir_host,
					map_bytes,
					cudaMemcpyHostToDevice));

		CUDA_CHECK(cudaMemcpy(
					g_mapy_vnir,
					mapy_vnir_host,
					map_bytes,
					cudaMemcpyHostToDevice));

		CUDA_CHECK(cudaMemcpy(
					g_mapx_swir,
					mapx_swir_host,
					map_bytes,
					cudaMemcpyHostToDevice));

		CUDA_CHECK(cudaMemcpy(
					g_mapy_swir,
					mapy_swir_host,
					map_bytes,
					cudaMemcpyHostToDevice));


		printf("✅ Warp Maps Initialized\n");

		return 0;
	}




	//------------------------------------------------------
	// MAIN PIPELINE
	//------------------------------------------------------
	int process_complete_pipeline_maps_npp(
			const float *vnir_host,
			const float *swir_host,

			float *stacked_utm_host,

			int vnir_bands,
			int vw,
			int vh,

			int swir_bands,
			int sw,
			int sh,

			int outw,
			int outh,

			int interp_mode,
			int batch_size)
	{
		int total_pixels =
			outw*outh;

		dim3 block(256);

		dim3 grid(
				(total_pixels+255)/256);


		size_t vnir_band_bytes =
			vw*vh*sizeof(float);

		size_t swir_band_bytes =
			sw*sh*sizeof(float);

		size_t out_band_bytes =
			outw*outh*sizeof(float);



		//----------------------------------
		// BUILD MASK ONCE
		//----------------------------------
		printf("🔄 Building Overlap Mask...\n");


		CUDA_CHECK(cudaMemcpy(
					g_src_vnir,
					vnir_host,
					vnir_band_bytes,
					cudaMemcpyHostToDevice));

		CUDA_CHECK(cudaMemcpy(
					g_src_swir,
					swir_host,
					swir_band_bytes,
					cudaMemcpyHostToDevice));


		if(remap_band_32f_C1R(
					g_src_vnir,
					vw,vh,
					g_mapx_vnir,
					g_mapy_vnir,
					g_ref_vnir,
					outw,outh,
					interp_mode)!=0)
			return -1;


		if(remap_band_32f_C1R(
					g_src_swir,
					sw,sh,
					g_mapx_swir,
					g_mapy_swir,
					g_ref_swir,
					outw,outh,
					interp_mode)!=0)
			return -1;



		build_overlap_mask<<<grid,block>>>(
				g_ref_vnir,
				g_ref_swir,
				g_valid_mask,
				total_pixels);

		cudaDeviceSynchronize();


		//----------------------------------
		// PROCESS VNIR
		//----------------------------------
		for(int b=0;b<vnir_bands;b++)
		{
			const float *band_in =
				vnir_host +
				b*vw*vh;

			float *band_out =
				stacked_utm_host +
				b*outw*outh;


			CUDA_CHECK(cudaMemcpy(
						g_src_vnir,
						band_in,
						vnir_band_bytes,
						cudaMemcpyHostToDevice));


			if(remap_band_32f_C1R(
						g_src_vnir,
						vw,vh,
						g_mapx_vnir,
						g_mapy_vnir,
						g_dst,
						outw,outh,
						interp_mode)!=0)
				return -1;


			apply_mask_nan<<<grid,block>>>(
					g_dst,
					g_valid_mask,
					total_pixels);

			cudaDeviceSynchronize();


			CUDA_CHECK(cudaMemcpy(
						band_out,
						g_dst,
						out_band_bytes,
						cudaMemcpyDeviceToHost));
		}



		//----------------------------------
		// PROCESS SWIR
		//----------------------------------
		for(int b=0;b<swir_bands;b++)
		{
			int out_band =
				vnir_bands+b;

			const float *band_in =
				swir_host +
				b*sw*sh;

			float *band_out =
				stacked_utm_host +
				out_band*outw*outh;


			CUDA_CHECK(cudaMemcpy(
						g_src_swir,
						band_in,
						swir_band_bytes,
						cudaMemcpyHostToDevice));


			if(remap_band_32f_C1R(
						g_src_swir,
						sw,sh,
						g_mapx_swir,
						g_mapy_swir,
						g_dst,
						outw,outh,
						interp_mode)!=0)
				return -1;


			apply_mask_nan<<<grid,block>>>(
					g_dst,
					g_valid_mask,
					total_pixels);

			cudaDeviceSynchronize();


			CUDA_CHECK(cudaMemcpy(
						band_out,
						g_dst,
						out_band_bytes,
						cudaMemcpyDeviceToHost));
		}


		printf("✅ Pipeline Complete\n");

		return 0;
	}




	//------------------------------------------------------
	// FREE MEMORY
	//------------------------------------------------------
	int free_device_context()
	{
		if(g_src_vnir) cudaFree(g_src_vnir);
		if(g_src_swir) cudaFree(g_src_swir);

		if(g_dst) cudaFree(g_dst);

		if(g_ref_vnir) cudaFree(g_ref_vnir);
		if(g_ref_swir) cudaFree(g_ref_swir);

		if(g_valid_mask) cudaFree(g_valid_mask);

		if(g_mapx_vnir) cudaFree(g_mapx_vnir);
		if(g_mapy_vnir) cudaFree(g_mapy_vnir);

		if(g_mapx_swir) cudaFree(g_mapx_swir);
		if(g_mapy_swir) cudaFree(g_mapy_swir);


		g_src_vnir=nullptr;
		g_src_swir=nullptr;

		g_dst=nullptr;

		g_ref_vnir=nullptr;
		g_ref_swir=nullptr;

		g_valid_mask=nullptr;

		g_mapx_vnir=nullptr;
		g_mapy_vnir=nullptr;

		g_mapx_swir=nullptr;
		g_mapy_swir=nullptr;


		printf("✅ Freed Device Context\n");

		return 0;
	}


} // extern C




/* // vnir_swir_unified_device_v10B.cu
//
// Uses NPP Remap (nppiRemap_32f_C1R) for NN / Linear / Cubic interpolation.
// Fixes pixel shift by using separate VNIR and SWIR maps (UTM->source pixel coords).
//
// Build (example; you MUST add the correct NPP libs for your system):
// nvcc -O3 -std=c++14 -Xcompiler -fPIC --shared \
//      -I/usr/local/cuda-12.8/include \
//      -L/usr/local/cuda-12.8/lib64 \
//      -lcudart -lnppig -lnppif -lnppisu -lnppist \
//      -o vnir_swir_unified_device_v11_npp.so vnir_swir_unified_device_v11_npp.cu
//
// NOTE:
// 1) The exact -lnpp* set depends on which library exports nppiRemap_32f_C1R.
//    Use: nm -D /usr/local/cuda-12.8/lib64/libnppi*.so | grep nppiRemap_32f_C1R
// 2) This code uses non-Ctx NPP API. You can later switch to _Ctx for stream control.

#include <cuda_runtime.h>
#include <npp.h>
#include <nppi_geometry_transforms.h>
#include <math.h>
#include <stdio.h>

#ifndef NAN
#define NAN __int_as_float(0x7fffffff)
#endif

#define CUDA_CHECK(call) \
do { \
cudaError_t err = call; \
if (err != cudaSuccess) { \
printf("CUDA ERROR: %s (%s:%d)\n", cudaGetErrorString(err), __FILE__, __LINE__); \
return -1; \
} \
} while(0)

// ------------------------------
// Globals (persistent)
// ------------------------------
static float *g_mapx_vnir = nullptr;
static float *g_mapy_vnir = nullptr;
static float *g_mapx_swir = nullptr;
static float *g_mapy_swir = nullptr;
static unsigned char *g_valid_mask = nullptr;

static float *g_src_vnir = nullptr;
static float *g_src_swir = nullptr;
static float *g_dst      = nullptr;

static int g_vw = 0, g_vh = 0;
static int g_sw = 0, g_sh = 0;
static int g_outw = 0, g_outh = 0;

extern "C" {

// ------------------------------
// Progress helpers
// ------------------------------
void print_progress(int current, int total) {
int barWidth = 50;
float progress = (total > 0) ? ((float)current / (float)total) : 1.0f;

printf("\r[");
int pos = (int)(barWidth * progress);
for (int i = 0; i < barWidth; ++i) {
if (i < pos) printf("=");
else if (i == pos) printf(">");
else printf(" ");
}
printf("] %3d%% (%d/%d)", (int)(progress * 100.0f), current, total);
fflush(stdout);
}

void print_progress_band(int current_band, int total_bands, const char* process_name) {
	printf("\r%s: ", process_name);
	print_progress(current_band, total_bands);
}

// ------------------------------
// Mask builder: validity from bounds for bilinear/cubic windows
// For NN you could allow up to w-1/h-1, but keeping strict mask avoids edge artifacts.
// ------------------------------
/* 	__global__ void compute_valid_mask_bounds(
	const float *mapx_vnir, const float *mapy_vnir,
	const float *mapx_swir, const float *mapy_swir,
	unsigned char *valid_mask,
	int total_pixels,
	int vw, int vh,
	int sw, int sh)
	{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= total_pixels) return;

	float xv = mapx_vnir[idx];
	float yv = mapy_vnir[idx];
	float xs = mapx_swir[idx];
	float ys = mapy_swir[idx];

	if (isnan(xv) || isnan(yv) || isnan(xs) || isnan(ys)) {
	valid_mask[idx] = 0;
	return;
	}

// Require room for interpolation window. For cubic, NPP needs more border,
// but it internally handles edges depending on border mode. We keep conservative bounds.

bool v_ok = (xv >= 1.0f && yv >= 1.0f && xv <= (float)(vw - 3) && yv <= (float)(vh - 3));
bool s_ok = (xs >= 1.0f && ys >= 1.0f && xs <= (float)(sw - 3) && ys <= (float)(sh - 3));

valid_mask[idx] = (v_ok && s_ok) ? 1 : 0;
} 
__global__ void build_overlap_mask(
const float* ref_vnir,
const float* ref_swir,
unsigned char* valid_mask,
int total_pixels)
{
int idx = blockIdx.x * blockDim.x + threadIdx.x;

if (idx >= total_pixels)
return;

float v = ref_vnir[idx];
float s = ref_swir[idx];

//-----------------------------------
// Define valid-data condition
//-----------------------------------
bool v_valid =
(!isnan(v)) &&
(v > 0.0f);

bool s_valid =
(!isnan(s)) &&
(s > 0.0f);

//-----------------------------------
// VALID only if BOTH exist
//-----------------------------------
valid_mask[idx] = (v_valid && s_valid) ? 1 : 0;
}
__global__ void apply_mask_nan(
float* image,
const unsigned char* valid_mask,
int total_pixels)
{
int idx = blockIdx.x * blockDim.x + threadIdx.x;

if (idx >= total_pixels)
return;

if (valid_mask[idx] == 0)
image[idx] = nanf("");
}
static inline NppiInterpolationMode to_npp_interp(int interp_mode) {
	if (interp_mode == 1) return NPPI_INTER_NN;
	if (interp_mode == 2) return NPPI_INTER_LINEAR;
	return NPPI_INTER_CUBIC;
}

// ------------------------------
// API: init device buffers
// ------------------------------
int init_device_context(int vw, int vh, int sw, int sh, int outw, int outh)
{
	g_vw = vw; g_vh = vh;
	g_sw = sw; g_sh = sh;
	g_outw = outw; g_outh = outh;

	if (g_src_vnir) cudaFree(g_src_vnir);
	if (g_src_swir) cudaFree(g_src_swir);
	if (g_dst)      cudaFree(g_dst);

	size_t vnir_bytes = (size_t)vw * vh * sizeof(float);
	size_t swir_bytes = (size_t)sw * sh * sizeof(float);
	size_t out_bytes  = (size_t)outw * outh * sizeof(float);

	CUDA_CHECK(cudaMalloc(&g_src_vnir, vnir_bytes));
	CUDA_CHECK(cudaMalloc(&g_src_swir, swir_bytes));
	CUDA_CHECK(cudaMalloc(&g_dst, out_bytes));

	printf("✅ Device context initialized\n");
	return 0;
}

// ------------------------------
// API: init maps + mask
// ------------------------------
int init_warp_maps_vnir_swir(
		const float *mapx_vnir_host,
		const float *mapy_vnir_host,
		const float *mapx_swir_host,
		const float *mapy_swir_host,
		int outw, int outh,
		int vw, int vh,
		int sw, int sh)
{
	if (!mapx_vnir_host || !mapy_vnir_host || !mapx_swir_host || !mapy_swir_host) {
		printf("❌ ERROR: NULL map pointers\n");
		return -1;
	}

	g_outw = outw; g_outh = outh;
	g_vw = vw; g_vh = vh;
	g_sw = sw; g_sh = sh;

	size_t map_bytes  = (size_t)outw * outh * sizeof(float);
	size_t mask_bytes = (size_t)outw * outh * sizeof(unsigned char);

	if (g_mapx_vnir) cudaFree(g_mapx_vnir);
	if (g_mapy_vnir) cudaFree(g_mapy_vnir);
	if (g_mapx_swir) cudaFree(g_mapx_swir);
	if (g_mapy_swir) cudaFree(g_mapy_swir);
	if (g_valid_mask) cudaFree(g_valid_mask);

	CUDA_CHECK(cudaMalloc(&g_mapx_vnir, map_bytes));
	CUDA_CHECK(cudaMalloc(&g_mapy_vnir, map_bytes));
	CUDA_CHECK(cudaMalloc(&g_mapx_swir, map_bytes));
	CUDA_CHECK(cudaMalloc(&g_mapy_swir, map_bytes));
	CUDA_CHECK(cudaMalloc(&g_valid_mask, mask_bytes));

	CUDA_CHECK(cudaMemcpy(g_mapx_vnir, mapx_vnir_host, map_bytes, cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(g_mapy_vnir, mapy_vnir_host, map_bytes, cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(g_mapx_swir, mapx_swir_host, map_bytes, cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(g_mapy_swir, mapy_swir_host, map_bytes, cudaMemcpyHostToDevice));

	// Build intersection mask
	int total_pixels = outw * outh;
	dim3 block(256);
	dim3 grid((total_pixels + 255) / 256);

	compute_valid_mask_bounds<<<grid, block>>>(
			g_mapx_vnir, g_mapy_vnir,
			g_mapx_swir, g_mapy_swir,
			g_valid_mask,
			total_pixels,
			vw, vh, sw, sh
			);
	CUDA_CHECK(cudaDeviceSynchronize());

	printf("✅ Warp maps + mask initialized on GPU (%d x %d)\n", outw, outh);
	return 0;
}

// ------------------------------
// API: free everything
// ------------------------------
int free_device_context()
{
	if (g_src_vnir) { cudaFree(g_src_vnir); g_src_vnir = nullptr; }
	if (g_src_swir) { cudaFree(g_src_swir); g_src_swir = nullptr; }
	if (g_dst)      { cudaFree(g_dst);      g_dst = nullptr; }

	if (g_mapx_vnir) { cudaFree(g_mapx_vnir); g_mapx_vnir = nullptr; }
	if (g_mapy_vnir) { cudaFree(g_mapy_vnir); g_mapy_vnir = nullptr; }
	if (g_mapx_swir) { cudaFree(g_mapx_swir); g_mapx_swir = nullptr; }
	if (g_mapy_swir) { cudaFree(g_mapy_swir); g_mapy_swir = nullptr; }
	if (g_valid_mask){ cudaFree(g_valid_mask); g_valid_mask = nullptr; }

	g_vw = g_vh = g_sw = g_sh = g_outw = g_outh = 0;

	printf("✅ Freed device context\n");
	return 0;
}

// ------------------------------
// Internal: NPP remap wrapper for one band
// map_step_bytes must be outw*sizeof(float) because maps are 32f per pixel.
// ------------------------------
static int remap_band_32f_C1R(
		const float *d_src, int src_w, int src_h,
		const float *d_mapx, const float *d_mapy,
		float *d_dst, int outw, int outh,
		int interp_mode)
{
	NppiSize srcSize = { src_w, src_h };
	NppiRect srcROI  = { 0, 0, src_w, src_h };
	NppiSize dstSize = { outw, outh };

	int srcStep = src_w * (int)sizeof(float);
	int dstStep = outw  * (int)sizeof(float);

	// Map arrays are outw*outh float32, row-major
	int mapStep = outw * (int)sizeof(float);

	NppiInterpolationMode mode = to_npp_interp(interp_mode);

	// NOTE: NPP remap expects maps in destination ROI coordinates.
	// Here we use full destination.
	NppStatus st = nppiRemap_32f_C1R(
			d_src, srcSize, srcStep, srcROI,
			d_mapx, mapStep,
			d_mapy, mapStep,
			d_dst, dstStep, dstSize,
			mode
			);

	if (st != NPP_SUCCESS) {
		printf("\n[NPP ERROR] nppiRemap_32f_C1R failed: %d\n", (int)st);
		return -1;
	}
	return 0;
}

// ------------------------------
// API: pipeline using NPP remap
// stacked_utm_host is BSQ float32 (total_bands x outh x outw)
// ------------------------------
int process_complete_pipeline_maps_npp(
		const float *vnir_host,
		const float *swir_host,
		float *stacked_utm_host,
		int vnir_bands, int vw, int vh,
		int swir_bands, int sw, int sh,
		int outw, int outh,
		int interp_mode,
		int batch_size)
{
	(void)batch_size; // batching can be handled host-side; here we process sequentially.

	if (!g_src_vnir || !g_src_swir || !g_dst) {
		printf("❌ ERROR: device buffers not initialized (init_device_context)\n");
		return -1;
	}
	if (!g_mapx_vnir || !g_mapy_vnir || !g_mapx_swir || !g_mapy_swir || !g_valid_mask) {
		printf("❌ ERROR: maps not initialized (init_warp_maps_vnir_swir)\n");
		return -1;
	}

	const int total_bands = vnir_bands + swir_bands;
	const int total_pixels = outw * outh;

	// Mask kernel config
	dim3 block1d(256);
	dim3 grid1d((total_pixels + 255) / 256);

	size_t vnir_band_bytes = (size_t)vw * vh * sizeof(float);
	size_t swir_band_bytes = (size_t)sw * sh * sizeof(float);
	size_t out_band_bytes  = (size_t)outw * outh * sizeof(float);

	printf("\n🚀 PIPELINE START (NPP REMAP)\n");

	// --------------------
	// VNIR
	// --------------------
	for (int b = 0; b < vnir_bands; b++) {
		const float *band_in  = vnir_host + (size_t)b * (size_t)vw * (size_t)vh;
		float *band_out = stacked_utm_host + (size_t)b * (size_t)outw * (size_t)outh;

		CUDA_CHECK(cudaMemcpy(g_src_vnir, band_in, vnir_band_bytes, cudaMemcpyHostToDevice));

		if (remap_band_32f_C1R(g_src_vnir, vw, vh, g_mapx_vnir, g_mapy_vnir, g_dst, outw, outh, interp_mode) != 0) {
			return -1;
		}

		// enforce intersection mask -> NaN
		apply_mask_nan<<<grid1d, block1d>>>(g_dst, g_valid_mask, total_pixels);
		CUDA_CHECK(cudaDeviceSynchronize());

		CUDA_CHECK(cudaMemcpy(band_out, g_dst, out_band_bytes, cudaMemcpyDeviceToHost));

		if (((b + 1) % 10) == 0 || b == vnir_bands - 1) {
			print_progress_band(b + 1, total_bands, "REMAP");
		}
	}

	// --------------------
	// SWIR
	// --------------------
	for (int b = 0; b < swir_bands; b++) {
		int out_band = vnir_bands + b;

		const float *band_in  = swir_host + (size_t)b * (size_t)sw * (size_t)sh;
		float *band_out = stacked_utm_host + (size_t)out_band * (size_t)outw * (size_t)outh;

		CUDA_CHECK(cudaMemcpy(g_src_swir, band_in, swir_band_bytes, cudaMemcpyHostToDevice));

		if (remap_band_32f_C1R(g_src_swir, sw, sh, g_mapx_swir, g_mapy_swir, g_dst, outw, outh, interp_mode) != 0) {
			return -1;
		}

		apply_mask_nan<<<grid1d, block1d>>>(g_dst, g_valid_mask, total_pixels);
		CUDA_CHECK(cudaDeviceSynchronize());

		CUDA_CHECK(cudaMemcpy(band_out, g_dst, out_band_bytes, cudaMemcpyDeviceToHost));

		if (((out_band + 1) % 10) == 0 || out_band == total_bands - 1) {
			print_progress_band(out_band + 1, total_bands, "REMAP");
		}
	}

	printf("\n✅ PIPELINE COMPLETE\n");
	return 0;
}

} // extern "C"
*/
