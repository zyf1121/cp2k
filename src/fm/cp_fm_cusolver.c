/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/

#if defined(__CUSOLVERMP)

#include "../base/cp_assert.h"
#include "../offload/offload_library.h"
#include <cublas_v2.h>
#include <cuComplex.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cusolverMp.h>
#include <math.h>
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__CUSOLVERMP_NCCL)
#include <nccl.h>
#else
#include <cal.h>
#endif

/*******************************************************************************
 * \brief Run given CUDA command and upon failure abort with a nice message.
 * \author Ole Schuett
 ******************************************************************************/
#define CUDA_CHECK(cmd)                                                        \
  do {                                                                         \
    cudaError_t status = cmd;                                                  \
    if (status != cudaSuccess) {                                               \
      fprintf(stderr, "ERROR: %s %s %d\n", cudaGetErrorString(status),         \
              __FILE__, __LINE__);                                             \
      abort();                                                                 \
    }                                                                          \
  } while (0)

#if defined(__CUSOLVERMP_NCCL)
/*******************************************************************************
 * \brief Run given NCCL command and upon failure abort with a nice message.
 * \author Jiri Vyskocil
 ******************************************************************************/
#define NCCL_CHECK(cmd)                                                        \
  do {                                                                         \
    ncclResult_t status = cmd;                                                 \
    if (status != ncclSuccess) {                                               \
      fprintf(stderr, "ERROR: %s %s %d\n", ncclGetErrorString(status),         \
              __FILE__, __LINE__);                                             \
      abort();                                                                 \
    }                                                                          \
  } while (0)

/*******************************************************************************
 * \brief Check that the selected CUDA device is visible to this MPI rank.
 ******************************************************************************/
static void check_nccl_device_visibility(MPI_Comm comm,
                                         const int local_device) {
  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));

  int rank;
  MPI_Comm_rank(comm, &rank);

  if (device_count <= 0) {
    fprintf(stderr,
            "ERROR: cuSOLVERMp with NCCL requires at least one visible GPU. "
            "No CUDA device is visible to MPI rank %d.\n",
            rank);
    MPI_Abort(comm, EXIT_FAILURE);
  }

  if (local_device < 0 || local_device >= device_count) {
    fprintf(stderr,
            "ERROR: cuSOLVERMp with NCCL selected invalid CUDA device %d on "
            "MPI rank %d; %d CUDA device(s) are visible to this rank.\n",
            local_device, rank, device_count);
    MPI_Abort(comm, EXIT_FAILURE);
  }
}

#else
/*******************************************************************************
 * \brief Decode given cal error.
 * \author Ole Schuett
 ******************************************************************************/
static char *calGetErrorString(calError_t status) {
  switch (status) {
  case CAL_OK:
    return "CAL_OK";
  case CAL_ERROR:
    return "CAL_ERROR";
  case CAL_ERROR_INVALID_PARAMETER:
    return "CAL_ERROR_INVALID_PARAMETER";
  case CAL_ERROR_INTERNAL:
    return "CAL_ERROR_INTERNAL";
  case CAL_ERROR_CUDA:
    return "CAL_ERROR_CUDA";
  case CAL_ERROR_UCC:
    return "CAL_ERROR_UCC";
  case CAL_ERROR_NOT_SUPPORTED:
    return "CAL_ERROR_NOT_SUPPORTED";
  case CAL_ERROR_INPROGRESS:
    return "CAL_ERROR_INPROGRESS";
  default:
    return "CAL UNKNOWN ERROR";
  }
}

/*******************************************************************************
 * \brief Run given cal command and upon failure abort with a nice message.
 * \author Ole Schuett
 ******************************************************************************/
#define CAL_CHECK(cmd)                                                         \
  do {                                                                         \
    calError_t status = cmd;                                                   \
    if (status != CAL_OK) {                                                    \
      fprintf(stderr, "ERROR: %s %s %d\n", calGetErrorString(status),          \
              __FILE__, __LINE__);                                             \
      abort();                                                                 \
    }                                                                          \
  } while (0)

/*******************************************************************************
 * \brief Callback for cal library to initiate an allgather operation.
 * \author Ole Schuett
 ******************************************************************************/
static calError_t allgather(void *src_buf, void *recv_buf, size_t size,
                            void *data, void **req) {
  const MPI_Comm comm = *(MPI_Comm *)data;
  MPI_Request *request = malloc(sizeof(MPI_Request));
  *req = request;
  const int status = MPI_Iallgather(src_buf, size, MPI_BYTE, recv_buf, size,
                                    MPI_BYTE, comm, request);
  return (status == MPI_SUCCESS) ? CAL_OK : CAL_ERROR;
}

/*******************************************************************************
 * \brief Callback for cal library to test if a request has completed.
 * \author Ole Schuett
 ******************************************************************************/
static calError_t req_test(void *req) {
  MPI_Request *request = (MPI_Request *)(req);
  int completed;
  const int status = MPI_Test(request, &completed, MPI_STATUS_IGNORE);
  if (status != MPI_SUCCESS) {
    return CAL_ERROR;
  }
  return completed ? CAL_OK : CAL_ERROR_INPROGRESS;
}

/*******************************************************************************
 * \brief Callback for cal library to free a request.
 * \author Ole Schuett
 ******************************************************************************/
static calError_t req_free(void *req) {
  free(req);
  return CAL_OK;
}
#endif /* __CUSOLVERMP_NCCL */

/*******************************************************************************
 * \brief Decode given cusolver error.
 * \author Ole Schuett
 ******************************************************************************/
static char *cusolverGetErrorString(cusolverStatus_t status) {
  switch (status) {
  case CUSOLVER_STATUS_SUCCESS:
    return "CUSOLVER_STATUS_SUCCESS";
  case CUSOLVER_STATUS_NOT_INITIALIZED:
    return "CUSOLVER_STATUS_NOT_INITIALIZED";
  case CUSOLVER_STATUS_ALLOC_FAILED:
    return "CUSOLVER_STATUS_ALLOC_FAILED";
  case CUSOLVER_STATUS_INVALID_VALUE:
    return "CUSOLVER_STATUS_INVALID_VALUE";
  case CUSOLVER_STATUS_ARCH_MISMATCH:
    return "CUSOLVER_STATUS_ARCH_MISMATCH";
  case CUSOLVER_STATUS_MAPPING_ERROR:
    return "CUSOLVER_STATUS_MAPPING_ERROR";
  case CUSOLVER_STATUS_EXECUTION_FAILED:
    return "CUSOLVER_STATUS_EXECUTION_FAILED";
  case CUSOLVER_STATUS_INTERNAL_ERROR:
    return "CUSOLVER_STATUS_INTERNAL_ERROR";
  case CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED:
    return "CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED";
  case CUSOLVER_STATUS_NOT_SUPPORTED:
    return "CUSOLVER_STATUS_NOT_SUPPORTED";
  case CUSOLVER_STATUS_ZERO_PIVOT:
    return "CUSOLVER_STATUS_ZERO_PIVOT";
  case CUSOLVER_STATUS_INVALID_LICENSE:
    return "CUSOLVER_STATUS_INVALID_LICENSE";
  case CUSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED:
    return "CUSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED";
  case CUSOLVER_STATUS_IRS_PARAMS_INVALID:
    return "CUSOLVER_STATUS_IRS_PARAMS_INVALID";
  case CUSOLVER_STATUS_IRS_PARAMS_INVALID_PREC:
    return "CUSOLVER_STATUS_IRS_PARAMS_INVALID_PREC";
  case CUSOLVER_STATUS_IRS_PARAMS_INVALID_REFINE:
    return "CUSOLVER_STATUS_IRS_PARAMS_INVALID_REFINE";
  case CUSOLVER_STATUS_IRS_PARAMS_INVALID_MAXITER:
    return "CUSOLVER_STATUS_IRS_PARAMS_INVALID_MAXITER";
  case CUSOLVER_STATUS_IRS_INTERNAL_ERROR:
    return "CUSOLVER_STATUS_IRS_INTERNAL_ERROR";
  case CUSOLVER_STATUS_IRS_NOT_SUPPORTED:
    return "CUSOLVER_STATUS_IRS_NOT_SUPPORTED";
  case CUSOLVER_STATUS_IRS_OUT_OF_RANGE:
    return "CUSOLVER_STATUS_IRS_OUT_OF_RANGE";
  case CUSOLVER_STATUS_IRS_NRHS_NOT_SUPPORTED_FOR_REFINE_GMRES:
    return "CUSOLVER_STATUS_IRS_NRHS_NOT_SUPPORTED_FOR_REFINE_GMRES";
  case CUSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED:
    return "CUSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED";
  case CUSOLVER_STATUS_IRS_INFOS_NOT_DESTROYED:
    return "CUSOLVER_STATUS_IRS_INFOS_NOT_DESTROYED";
  case CUSOLVER_STATUS_IRS_MATRIX_SINGULAR:
    return "CUSOLVER_STATUS_IRS_MATRIX_SINGULAR";
  case CUSOLVER_STATUS_INVALID_WORKSPACE:
    return "CUSOLVER_STATUS_INVALID_WORKSPACE";
  default:
    return "CUSOLVER UNKNOWN ERROR";
  }
}

/*******************************************************************************
 * \brief Run given cusolver command and upon failure abort with a nice message.
 * \author Ole Schuett
 ******************************************************************************/
#define CUSOLVER_CHECK(cmd)                                                    \
  do {                                                                         \
    cusolverStatus_t status = cmd;                                             \
    if (status != CUSOLVER_STATUS_SUCCESS) {                                   \
      fprintf(stderr, "ERROR: %s %s %d\n", cusolverGetErrorString(status),     \
              __FILE__, __LINE__);                                             \
      abort();                                                                 \
    }                                                                          \
  } while (0)

/*******************************************************************************
 * \brief cuSOLVERMp execution resources owned by a BLACS environment.
 ******************************************************************************/
typedef struct {
  MPI_Comm comm;
  int device, nprow, npcol;
  cudaStream_t stream;
  cusolverMpHandle_t handle;
  cusolverDnHandle_t dense;
  cusolverMpGrid_t grid;
#if defined(__CUSOLVERMP_NCCL)
  ncclComm_t nccl_comm;
#else
  cal_comm_t cal_comm;
#endif
} cp_fm_cusolver_context;

/*******************************************************************************
 * \brief Check once per solve communicator that each rank has its own device.
 * CUDA ordinals can differ between processes even for the same physical GPU.
 ******************************************************************************/
int cp_fm_cusolver_devices_ok(int fortran_comm) {
  MPI_Comm comm = MPI_Comm_f2c(fortran_comm);
  const int device = offload_get_chosen_device();
  int ok = (device >= 0), ranks;
  MPI_Comm_size(comm, &ranks);
  if (ranks == 1)
    return ok;
  MPI_Comm node;
  MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
  int nlocal, rank;
  MPI_Comm_size(node, &nlocal);
  MPI_Comm_rank(node, &rank);
  if (nlocal > 1) {
    struct cudaDeviceProp prop = {0};
    if (ok)
      CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    cudaUUID_t *ids = malloc(nlocal * sizeof(*ids));
    cp_assert(ids);
    MPI_Allgather(&prop.uuid, sizeof(*ids), MPI_BYTE, ids, sizeof(*ids),
                  MPI_BYTE, node);
    for (int i = 0; i < rank; ++i) {
      if (memcmp(&ids[i], &prop.uuid, sizeof(*ids)) == 0)
        ok = 0;
    }
    free(ids);
  }
  MPI_Comm_free(&node);
  MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm);
  return ok;
}

void cp_fm_cusolver_context_destroy(void **context);

/*******************************************************************************
 * \brief Lazily initialize the execution resources for a BLACS environment.
 ******************************************************************************/
static cp_fm_cusolver_context *get_context(void **context,
                                           const int fortran_comm,
                                           const int nprow, const int npcol,
                                           const int local) {
  const int device = offload_get_chosen_device();
  MPI_Comm comm = MPI_Comm_f2c(fortran_comm);
  cp_fm_cusolver_context *ctx = *context;
  if (ctx && (ctx->dense != NULL) != local) {
    cp_fm_cusolver_context_destroy(context);
    ctx = NULL;
  }
#if defined(__CUSOLVERMP_NCCL)
  if (!ctx && !local) {
    check_nccl_device_visibility(comm, device);
  }
#endif
  offload_activate_chosen_device();
  if (ctx) {
    int comparison;
    MPI_Comm_compare(comm, ctx->comm, &comparison);
    cp_assert(comparison == MPI_IDENT || comparison == MPI_CONGRUENT);
    cp_assert(ctx->device == device && ctx->nprow == nprow &&
              ctx->npcol == npcol);
    return ctx;
  }

  ctx = calloc(1, sizeof(*ctx));
  cp_assert(ctx);
  MPI_Comm_dup(comm, &ctx->comm);
  ctx->device = device;
  ctx->nprow = nprow;
  ctx->npcol = npcol;
  CUDA_CHECK(cudaStreamCreate(&ctx->stream));
  if (local) {
    CUSOLVER_CHECK(cusolverDnCreate(&ctx->dense));
    CUSOLVER_CHECK(cusolverDnSetStream(ctx->dense, ctx->stream));
    *context = ctx;
    return ctx;
  }
  int rank, nranks;
  MPI_Comm_rank(ctx->comm, &rank);
  MPI_Comm_size(ctx->comm, &nranks);

#if defined(__CUSOLVERMP_NCCL)
  ncclUniqueId nccl_id;
  if (rank == 0) {
    NCCL_CHECK(ncclGetUniqueId(&nccl_id));
  }
  MPI_Bcast(&nccl_id, sizeof(nccl_id), MPI_BYTE, 0, ctx->comm);
  NCCL_CHECK(ncclCommInitRank(&ctx->nccl_comm, nranks, nccl_id, rank));
#else
  cal_comm_create_params_t params;
  params.allgather = &allgather;
  params.req_test = &req_test;
  params.req_free = &req_free;
  params.data = &ctx->comm;
  params.rank = rank;
  params.nranks = nranks;
  params.local_device = device;
  CAL_CHECK(cal_comm_create(params, &ctx->cal_comm));
#endif

  CUSOLVER_CHECK(cusolverMpCreate(&ctx->handle, device, ctx->stream));
#if defined(__CUSOLVERMP_NCCL)
  CUSOLVER_CHECK(cusolverMpCreateDeviceGrid(ctx->handle, &ctx->grid,
                                            ctx->nccl_comm, nprow, npcol,
                                            CUSOLVERMP_GRID_MAPPING_ROW_MAJOR));
#else
  CUSOLVER_CHECK(cusolverMpCreateDeviceGrid(ctx->handle, &ctx->grid,
                                            ctx->cal_comm, nprow, npcol,
                                            CUSOLVERMP_GRID_MAPPING_ROW_MAJOR));
#endif
  *context = ctx;
  return ctx;
}

/*******************************************************************************
 * \brief Release execution resources before their BLACS environment is freed.
 ******************************************************************************/
void cp_fm_cusolver_context_destroy(void **context) {
  cp_fm_cusolver_context *ctx = *context;
  if (!ctx) {
    return;
  }

  int device;
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaSetDevice(ctx->device));
  if (ctx->dense) {
    CUSOLVER_CHECK(cusolverDnDestroy(ctx->dense));
  } else {
    CUSOLVER_CHECK(cusolverMpDestroyGrid(ctx->grid));
    CUSOLVER_CHECK(cusolverMpDestroy(ctx->handle));
#if defined(__CUSOLVERMP_NCCL)
    NCCL_CHECK(ncclCommDestroy(ctx->nccl_comm));
#else
    CAL_CHECK(cal_comm_destroy(ctx->cal_comm));
#endif
  }
  CUDA_CHECK(cudaStreamDestroy(ctx->stream));
  MPI_Comm_free(&ctx->comm);
  free(ctx);
  *context = NULL;
  CUDA_CHECK(cudaSetDevice(device));
}

/*******************************************************************************
 * \brief Solve on a single device, overwriting A with its eigenvectors.
 ******************************************************************************/
static void solve_local(cusolverDnHandle_t h, int n, int lda, int nev, void *a,
                        void *b, double *w, int *info, cudaDataType_t dtype,
                        size_t elem, cublasFillMode_t uplo, void **work,
                        int *found) {
  const cusolverEigMode_t job = CUSOLVER_EIG_MODE_VECTOR;
  const int subset = b && nev > 0 && nev < n / 5;
  int lwork = 0;
#define DN(r, z, ...)                                                          \
  (dtype == CUDA_R_64F ? cusolverDn##r(__VA_ARGS__)                            \
                       : cusolverDn##z(__VA_ARGS__))
  if (subset) {
    CUSOLVER_CHECK(DN(Dsygvdx_bufferSize, Zhegvdx_bufferSize, h,
                      CUSOLVER_EIG_TYPE_1, job, CUSOLVER_EIG_RANGE_I,
                      uplo, n, a, lda, b, lda, 0., 0., 1, nev,
                      found, w, &lwork));
  } else if (b) {
    CUSOLVER_CHECK(DN(Dsygvd_bufferSize, Zhegvd_bufferSize, h,
                      CUSOLVER_EIG_TYPE_1, job, uplo, n, a,
                      lda, b, lda, w, &lwork));
  } else {
    CUSOLVER_CHECK(DN(Dsyevd_bufferSize, Zheevd_bufferSize, h, job,
                      uplo, n, a, lda, w, &lwork));
  }
  cp_assert(lwork > 0);
  CUDA_CHECK(cudaMalloc(work, (size_t)lwork * elem));
  if (subset) {
    CUSOLVER_CHECK(DN(Dsygvdx, Zhegvdx, h, CUSOLVER_EIG_TYPE_1, job,
                      CUSOLVER_EIG_RANGE_I, uplo, n, a, lda,
                      b, lda, 0., 0., 1, nev, found, w, *work, lwork, info));
  } else if (b) {
    CUSOLVER_CHECK(DN(Dsygvd, Zhegvd, h, CUSOLVER_EIG_TYPE_1, job,
                      uplo, n, a, lda, b, lda, w, *work,
                      lwork, info));
  } else {
    CUSOLVER_CHECK(DN(Dsyevd, Zheevd, h, job, uplo, n, a, lda,
                      w, *work, lwork, info));
  }
#undef DN
}

/*******************************************************************************
 * \brief Fast-path for moderate multi-GPU matrices (N <= 12288): gather 2D
 * block-cyclic matrix to rank 0, solve with single-GPU cusolverDn (2-12x faster
 * than 2x2 cusolverMp), and scatter eigenvectors back. Returns 1 if handled,
 * 0 to fall back to distributed cusolverMp.
 ******************************************************************************/
static cusolverDnHandle_t root_dn_handle = NULL;
static cublasHandle_t root_cublas_handle = NULL;
static cudaStream_t root_dn_stream = NULL;
static int root_dn_device = -1;

// Content-fingerprinted GPU Cholesky factor L of overlap matrix S (cached across SCF steps)
static void *cached_L_dev = NULL;
static int cached_L_n = 0;
static int cached_L_cplx = 0;
static int cached_L_dev_id = -1;
static uint64_t cached_L_hash = 0;
static unsigned char *cached_glob_a_pinned = NULL;
static size_t cached_glob_a_bytes = 0;
static unsigned char *cached_gath_buf = NULL;
static size_t cached_gath_bytes = 0;
static unsigned char *get_cached_glob_a_pinned(size_t bytes) {
  if (bytes > cached_glob_a_bytes) {
    if (cached_glob_a_pinned != NULL) {
      cudaFreeHost(cached_glob_a_pinned);
      cached_glob_a_pinned = NULL;
      cached_glob_a_bytes = 0;
    }
    if (cudaMallocHost((void **)&cached_glob_a_pinned, bytes) == cudaSuccess) {
      cached_glob_a_bytes = bytes;
    } else {
      (void)cudaGetLastError();
      return NULL;
    }
  }
  return cached_glob_a_pinned;
}
static unsigned char *get_cached_gath_buf(size_t bytes) {
  if (bytes > cached_gath_bytes) {
    free(cached_gath_buf);
    cached_gath_buf = (unsigned char *)malloc(bytes);
    cached_gath_bytes = (cached_gath_buf != NULL) ? bytes : 0;
  }
  return cached_gath_buf;
}

static uint64_t hash_local_mat(const void *ptr, int rows, int cols, int ld,
                               size_t elem, int myprow, int mypcol) {
  uint64_t h = 14695981039346656037ULL ^ ((uint64_t)myprow << 32) ^ (uint64_t)mypcol;
  h ^= ((uint64_t)rows << 16) ^ (uint64_t)cols;
  if (rows <= 0 || cols <= 0) return h;
  const unsigned char *base = (const unsigned char *)ptr;
  const int jstep = (cols > 64) ? (cols / 64) : 1;
  const int istep = (rows > 64) ? (rows / 64) : 1;
  for (int j = 0; j < cols; j += jstep) {
    const unsigned char *colp = base + (size_t)j * (size_t)ld * elem;
    for (int i = 0; i < rows; i += istep) {
      uint64_t v = 0;
      memcpy(&v, colp + (size_t)i * elem, sizeof(uint64_t));
      h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
  }
  return h;
}

static void symmetrize_lower_to_upper(void *mat, int n, int is_complex) {
  if (!is_complex) {
    double *A = (double *)mat;
#pragma omp parallel for schedule(static)
    for (int j = 0; j < n; j++) {
      for (int i = j + 1; i < n; i++) {
        A[(size_t)i * (size_t)n + (size_t)j] = A[(size_t)j * (size_t)n + (size_t)i];
      }
    }
  } else {
    cuDoubleComplex *A = (cuDoubleComplex *)mat;
#pragma omp parallel for schedule(static)
    for (int j = 0; j < n; j++) {
      for (int i = j + 1; i < n; i++) {
        cuDoubleComplex v = A[(size_t)j * (size_t)n + (size_t)i];
        A[(size_t)i * (size_t)n + (size_t)j] = make_cuDoubleComplex(v.x, -v.y);
      }
    }
  }
}

/*******************************************************************************
 * \brief 4-GPU parallel cuBLAS density-matrix product P = alpha * V * G^T
 *        on a square BLACS grid (nprow == npcol, mb == nb, rsrc == csrc).
 *        Returns 1 on success, 0 to fall back to DBCSR.
 ******************************************************************************/
int cp_fm_gpu_dm_nt(int fortran_comm, int nprow, int npcol, int myprow,
                    int mypcol, int nao, int ncol, int mb, int nb, int rsrc,
                    int csrc, const double *v, int ldv, const double *g,
                    int ldg, int has_g, double alpha, double *p, int ldp) {
  if (nprow != npcol || mb != nb || rsrc != csrc || nao < 512 || ncol <= 0)
    return 0;
  MPI_Comm comm = MPI_Comm_f2c(fortran_comm);
  int rank = 0, nranks = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &nranks);
  if (nranks != nprow * npcol) return 0;

  const int rows_p = cusolverMpNUMROC(nao, mb, myprow, rsrc, nprow);
  const int cols_p = cusolverMpNUMROC(nao, nb, mypcol, csrc, npcol);
  const int k_loc  = cusolverMpNUMROC(ncol, nb, mypcol, csrc, npcol);

  // Check local GPU free memory (all ranks must agree)
  const int dev = offload_get_chosen_device();
  int can_run = (dev >= 0) ? 1 : 0;
  if (can_run) {
    offload_activate_chosen_device();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
      const size_t need = ((size_t)rows_p * (size_t)ncol +
                           (size_t)cols_p * (size_t)ncol +
                           (size_t)rows_p * (size_t)cols_p) * sizeof(double) +
                          (256ULL << 20);
      if (free_b <= need) can_run = 0;
    } else {
      can_run = 0;
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &can_run, 1, MPI_INT, MPI_MIN, comm);
  if (!can_run) return 0;

  // Map (prow, pcol) -> MPI rank in comm
  int my_rc[2] = {myprow, mypcol};
  int *all_rc = (int *)malloc(2 * (size_t)nranks * sizeof(int));
  MPI_Allgather(my_rc, 2, MPI_INT, all_rc, 2, MPI_INT, comm);
  int peer_rank = rank;
  for (int r = 0; r < nranks; r++) {
    if (all_rc[2 * r] == mypcol && all_rc[2 * r + 1] == myprow) {
      peer_rank = r;
      break;
    }
  }
  free(all_rc);

  // Row communicator: gather full ncol columns of V (and G if has_g) for our local rows
  MPI_Comm row_comm;
  MPI_Comm_split(comm, myprow, mypcol, &row_comm);
  int *k_all = (int *)malloc((size_t)npcol * sizeof(int));
  MPI_Allgather(&k_loc, 1, MPI_INT, k_all, 1, MPI_INT, row_comm);
  int *rcnts = (int *)malloc((size_t)npcol * sizeof(int));
  int *rdispls = (int *)malloc((size_t)npcol * sizeof(int));
  int tot_k = 0;
  for (int c = 0; c < npcol; c++) {
    rcnts[c] = rows_p * k_all[c];
    rdispls[c] = rows_p * tot_k;
    tot_k += k_all[c];
  }
  cp_assert(tot_k == ncol);

  double *loc_pack = (rows_p > 0 && k_loc > 0)
                         ? (double *)malloc((size_t)rows_p * (size_t)k_loc * sizeof(double))
                         : NULL;
  double *v_row = (rows_p > 0)
                      ? (double *)malloc((size_t)rows_p * (size_t)ncol * sizeof(double))
                      : NULL;
  for (int j = 0; j < k_loc; j++) {
    memcpy(loc_pack + (size_t)j * (size_t)rows_p,
           v + (size_t)j * (size_t)ldv, (size_t)rows_p * sizeof(double));
  }
  MPI_Allgatherv(loc_pack, rows_p * k_loc, MPI_DOUBLE, v_row, rcnts, rdispls,
                 MPI_DOUBLE, row_comm);

  double *g_row = NULL;
  if (has_g) {
    g_row = (rows_p > 0)
                ? (double *)malloc((size_t)rows_p * (size_t)ncol * sizeof(double))
                : NULL;
    for (int j = 0; j < k_loc; j++) {
      memcpy(loc_pack + (size_t)j * (size_t)rows_p,
             g + (size_t)j * (size_t)ldg, (size_t)rows_p * sizeof(double));
    }
    MPI_Allgatherv(loc_pack, rows_p * k_loc, MPI_DOUBLE, g_row, rcnts, rdispls,
                   MPI_DOUBLE, row_comm);
  }
  free(loc_pack);
  free(k_all);
  free(rcnts);
  free(rdispls);
  MPI_Comm_free(&row_comm);

  const double *g_src = has_g ? g_row : v_row;
  double *g_col = NULL;
  const double *g_use = NULL;
  if (myprow == mypcol) {
    g_use = g_src;
  } else {
    g_col = (cols_p > 0)
                ? (double *)malloc((size_t)cols_p * (size_t)ncol * sizeof(double))
                : NULL;
    MPI_Sendrecv(g_src, rows_p * ncol, MPI_DOUBLE, peer_rank, 701,
                 g_col, cols_p * ncol, MPI_DOUBLE, peer_rank, 701,
                 comm, MPI_STATUS_IGNORE);
    g_use = g_col;
  }

  // Launch cuBLAS DGEMM on each rank's own V100 in parallel!
  if (rows_p > 0 && cols_p > 0) {
    static cublasHandle_t dm_cublas = NULL;
    static cudaStream_t dm_stream = NULL;
    static int dm_dev = -1;
    offload_activate_chosen_device();
    if (dm_cublas == NULL || dm_dev != dev) {
      if (dm_cublas) cublasDestroy(dm_cublas);
      if (dm_stream) CUDA_CHECK(cudaStreamDestroy(dm_stream));
      CUDA_CHECK(cudaStreamCreate(&dm_stream));
      cublasCreate(&dm_cublas);
      cublasSetStream(dm_cublas, dm_stream);
      dm_dev = dev;
    }
    double *dV = NULL, *dG = NULL, *dP = NULL;
    const size_t szV = (size_t)rows_p * (size_t)ncol * sizeof(double);
    const size_t szG = (size_t)cols_p * (size_t)ncol * sizeof(double);
    const size_t szP = (size_t)rows_p * (size_t)cols_p * sizeof(double);
    CUDA_CHECK(cudaMalloc((void **)&dV, szV));
    CUDA_CHECK(cudaMalloc((void **)&dP, szP));
    CUDA_CHECK(cudaMemcpyAsync(dV, v_row, szV, cudaMemcpyHostToDevice, dm_stream));
    if (g_use == v_row) {
      dG = dV;
    } else {
      CUDA_CHECK(cudaMalloc((void **)&dG, szG));
      CUDA_CHECK(cudaMemcpyAsync(dG, g_use, szG, cudaMemcpyHostToDevice, dm_stream));
    }
    const double beta = 0.0;
    cublasStatus_t st = cublasDgemm(dm_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                                    rows_p, cols_p, ncol,
                                    &alpha, dV, rows_p, dG, cols_p,
                                    &beta, dP, rows_p);
    cp_assert(st == CUBLAS_STATUS_SUCCESS);
    if ((size_t)rows_p * (size_t)cols_p * sizeof(double) >= 512 * 1024) {
      CUDA_CHECK(cudaStreamSynchronize(dm_stream));
      offload_d2h_lock();
      CUDA_CHECK(cudaMemcpy2DAsync(p, (size_t)ldp * sizeof(double),
                                   dP, (size_t)rows_p * sizeof(double),
                                   (size_t)rows_p * sizeof(double), cols_p,
                                   cudaMemcpyDeviceToHost, dm_stream));
      CUDA_CHECK(cudaStreamSynchronize(dm_stream));
      offload_d2h_unlock();
    } else {
      CUDA_CHECK(cudaMemcpy2DAsync(p, (size_t)ldp * sizeof(double),
                                   dP, (size_t)rows_p * sizeof(double),
                                   (size_t)rows_p * sizeof(double), cols_p,
                                   cudaMemcpyDeviceToHost, dm_stream));
      CUDA_CHECK(cudaStreamSynchronize(dm_stream));
    }
    if (dG != dV) CUDA_CHECK(cudaFree(dG));
    CUDA_CHECK(cudaFree(dV));
    CUDA_CHECK(cudaFree(dP));
  }

  free(v_row);
  free(g_row);
  free(g_col);
  return 1;
}

static void bc_unpack_to_global(unsigned char *glob, const unsigned char *loc,
                                int n, int mb, int nb, int rsrc, int csrc,
                                int nprow, int npcol, int myprow, int mypcol,
                                int rows, int cols, size_t elem) {
  if (rows <= 0 || cols <= 0) return;
  const int pr = (myprow - rsrc + nprow) % nprow;
  const int pc = (mypcol - csrc + npcol) % npcol;
  #pragma omp parallel for schedule(static)
  for (int lj = 0; lj < cols; lj++) {
    const int gj = ((lj / nb) * npcol + pc) * nb + (lj % nb);
    unsigned char *dst_col = glob + (size_t)gj * (size_t)n * elem;
    const unsigned char *src_col = loc + (size_t)lj * (size_t)rows * elem;
    for (int li = 0; li < rows; ) {
      const int blk = li / mb;
      const int gi = (blk * nprow + pr) * mb;
      int chunk = mb;
      if (li + chunk > rows) chunk = rows - li;
      memcpy(dst_col + (size_t)gi * elem, src_col + (size_t)li * elem,
             (size_t)chunk * elem);
      li += chunk;
    }
  }
}

static void bc_pack_from_global(unsigned char *loc, const unsigned char *glob,
                                int n, int mb, int nb, int rsrc, int csrc,
                                int nprow, int npcol, int myprow, int mypcol,
                                int rows, int cols, size_t elem) {
  if (rows <= 0 || cols <= 0) return;
  const int pr = (myprow - rsrc + nprow) % nprow;
  const int pc = (mypcol - csrc + npcol) % npcol;
  #pragma omp parallel for schedule(static)
  for (int lj = 0; lj < cols; lj++) {
    const int gj = ((lj / nb) * npcol + pc) * nb + (lj % nb);
    const unsigned char *src_col = glob + (size_t)gj * (size_t)n * elem;
    unsigned char *dst_col = loc + (size_t)lj * (size_t)rows * elem;
    for (int li = 0; li < rows; ) {
      const int blk = li / mb;
      const int gi = (blk * nprow + pr) * mb;
      int chunk = mb;
      if (li + chunk > rows) chunk = rows - li;
      memcpy(dst_col + (size_t)li * elem, src_col + (size_t)gi * elem,
             (size_t)chunk * elem);
      li += chunk;
    }
  }
}

static int try_solve_root_dense(MPI_Comm comm, int n, int mb, int nb, int rsrc,
                                int csrc, int nprow, int npcol, int myprow,
                                int mypcol, int rows, int cols, const void *a,
                                int lda, const void *b, int ldb, void *z,
                                int ldz, double *w, int nev, int is_complex,
                                int generalized) {
  if (n > 8192) return 0;
  int rank = 0, nranks = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &nranks);
  if (nranks <= 1) return 0;

  const cudaDataType_t dtype = is_complex ? CUDA_C_64F : CUDA_R_64F;
  const size_t elem = is_complex ? sizeof(cuDoubleComplex) : sizeof(double);
  const MPI_Datatype mpi_t = is_complex ? MPI_C_DOUBLE_COMPLEX : MPI_DOUBLE;

  int can_run = 0;
  if (rank == 0) {
    offload_activate_chosen_device();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
      const size_t mat_b = (size_t)n * (size_t)n * elem;
      const size_t need_b = mat_b * (generalized ? 6 : 4) + (512ULL << 20);
      if (free_b > need_b) can_run = 1;
    }
  }
  MPI_Bcast(&can_run, 1, MPI_INT, 0, comm);
  if (!can_run) return 0;

  const int zcols =
      generalized ? cusolverMpNUMROC(nev, nb, mypcol, csrc, npcol) : cols;

  // Gather rank geometry (myprow, mypcol, rows, cols, zcols) to rank 0
  int my_meta[5] = {myprow, mypcol, rows, cols, zcols};
  int *all_meta = (rank == 0) ? (int *)malloc(5 * (size_t)nranks * sizeof(int)) : NULL;
  MPI_Gather(my_meta, 5, MPI_INT, all_meta, 5, MPI_INT, 0, comm);

  const int my_cnt = rows * cols;
  const int my_zcnt = rows * zcols;
  int *rcnts = NULL, *rdispls = NULL, *zcnts = NULL, *zdispls = NULL;
  size_t tot_cnt = 0, tot_zcnt = 0;
  if (rank == 0) {
    rcnts = (int *)malloc((size_t)nranks * sizeof(int));
    rdispls = (int *)malloc((size_t)nranks * sizeof(int));
    zcnts = (int *)malloc((size_t)nranks * sizeof(int));
    zdispls = (int *)malloc((size_t)nranks * sizeof(int));
    for (int r = 0; r < nranks; r++) {
      rcnts[r] = all_meta[5 * r + 2] * all_meta[5 * r + 3];
      rdispls[r] = (int)tot_cnt;
      tot_cnt += (size_t)rcnts[r];
      zcnts[r] = all_meta[5 * r + 2] * all_meta[5 * r + 4];
      zdispls[r] = (int)tot_zcnt;
      tot_zcnt += (size_t)zcnts[r];
    }
  }

  // Pack local A (contiguous rows x cols) and gather to rank 0
  unsigned char *loc_buf = my_cnt > 0 ? (unsigned char *)malloc((size_t)my_cnt * elem) : NULL;
  for (int j = 0; j < cols; j++) {
    memcpy(loc_buf + (size_t)j * (size_t)rows * elem,
           (const unsigned char *)a + (size_t)j * (size_t)lda * elem,
           (size_t)rows * elem);
  }
  unsigned char *gath_buf = (rank == 0 && tot_cnt > 0) ? get_cached_gath_buf(tot_cnt * elem) : NULL;
  MPI_Gatherv(loc_buf, my_cnt, mpi_t, gath_buf, rcnts, rdispls, mpi_t, 0, comm);

  unsigned char *glob_a = NULL, *glob_b = NULL;
  int glob_a_is_pinned = 0;
  if (rank == 0) {
    glob_a = get_cached_glob_a_pinned((size_t)n * (size_t)n * elem);
    if (glob_a != NULL) {
      glob_a_is_pinned = 1;
    } else {
      glob_a = (unsigned char *)malloc((size_t)n * (size_t)n * elem);
    }
    for (int r = 0; r < nranks; r++) {
      bc_unpack_to_global(glob_a, gath_buf + (size_t)rdispls[r] * elem, n, mb, nb,
                          rsrc, csrc, nprow, npcol, all_meta[5 * r + 0],
                          all_meta[5 * r + 1], all_meta[5 * r + 2],
                          all_meta[5 * r + 3], elem);
    }
  }

  // Check if overlap matrix B (S) matches our GPU-cached Cholesky factor L!
  uint64_t b_hash = 0;
  int use_cached_L = 0;
  if (generalized) {
    uint64_t loc_h = hash_local_mat(b, rows, cols, ldb, elem, myprow, mypcol);
    MPI_Allreduce(&loc_h, &b_hash, 1, MPI_UINT64_T, MPI_BXOR, comm);
    if (rank == 0) {
      const int dev = offload_get_chosen_device();
      if (cached_L_dev != NULL && cached_L_n == n &&
          cached_L_cplx == is_complex && cached_L_dev_id == dev &&
          cached_L_hash == b_hash) {
        use_cached_L = 1;
      }
    }
    MPI_Bcast(&use_cached_L, 1, MPI_INT, 0, comm);
  }

  if (generalized && !use_cached_L) {
    for (int j = 0; j < cols; j++) {
      memcpy(loc_buf + (size_t)j * (size_t)rows * elem,
             (const unsigned char *)b + (size_t)j * (size_t)ldb * elem,
             (size_t)rows * elem);
    }
    MPI_Gatherv(loc_buf, my_cnt, mpi_t, gath_buf, rcnts, rdispls, mpi_t, 0, comm);
    if (rank == 0) {
      glob_b = (unsigned char *)malloc((size_t)n * (size_t)n * elem);
      for (int r = 0; r < nranks; r++) {
        bc_unpack_to_global(glob_b, gath_buf + (size_t)rdispls[r] * elem, n, mb, nb,
                            rsrc, csrc, nprow, npcol, all_meta[5 * r + 0],
                            all_meta[5 * r + 1], all_meta[5 * r + 2],
                            all_meta[5 * r + 3], elem);
      }
    }
  }

  int info = 0, found = nev;
  if (rank == 0) {
    const int dev = offload_get_chosen_device();
    offload_activate_chosen_device();
    if (root_dn_handle == NULL || root_dn_device != dev) {
      if (root_dn_handle) CUSOLVER_CHECK(cusolverDnDestroy(root_dn_handle));
      if (root_cublas_handle) cublasDestroy(root_cublas_handle);
      if (root_dn_stream) CUDA_CHECK(cudaStreamDestroy(root_dn_stream));
      CUDA_CHECK(cudaStreamCreate(&root_dn_stream));
      CUSOLVER_CHECK(cusolverDnCreate(&root_dn_handle));
      CUSOLVER_CHECK(cusolverDnSetStream(root_dn_handle, root_dn_stream));
      cublasCreate(&root_cublas_handle);
      cublasSetStream(root_cublas_handle, root_dn_stream);
      root_dn_device = dev;
    }
    const size_t align = 256;
    const size_t mat_bytes = (size_t)n * (size_t)n * elem;
    const size_t pitch = (mat_bytes + align - 1) / align * align;
    const size_t wbytes = (size_t)n * sizeof(double);
    unsigned char *storage = NULL;
    CUDA_CHECK(cudaMalloc((void **)&storage, pitch + wbytes + sizeof(int)));
    void *a_dev = storage;
    double *w_dev = (double *)(storage + pitch);
    int *info_dev = (int *)(w_dev + n);

    if (generalized && !use_cached_L) {
      if (cached_L_dev != NULL) {
        CUDA_CHECK(cudaFree(cached_L_dev));
        cached_L_dev = NULL;
      }
      CUDA_CHECK(cudaMalloc(&cached_L_dev, mat_bytes));
      CUDA_CHECK(cudaMemcpyAsync(cached_L_dev, glob_b, mat_bytes, cudaMemcpyHostToDevice, root_dn_stream));
      int potrf_lw = 0;
      if (!is_complex) {
        CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(root_dn_handle, CUBLAS_FILL_MODE_LOWER, n, (double *)cached_L_dev, n, &potrf_lw));
      } else {
        CUSOLVER_CHECK(cusolverDnZpotrf_bufferSize(root_dn_handle, CUBLAS_FILL_MODE_LOWER, n, (cuDoubleComplex *)cached_L_dev, n, &potrf_lw));
      }
      void *pwork = NULL;
      CUDA_CHECK(cudaMalloc(&pwork, (size_t)(potrf_lw > 0 ? potrf_lw : 1) * elem));
      if (!is_complex) {
        CUSOLVER_CHECK(cusolverDnDpotrf(root_dn_handle, CUBLAS_FILL_MODE_LOWER, n, (double *)cached_L_dev, n, (double *)pwork, potrf_lw, info_dev));
      } else {
        CUSOLVER_CHECK(cusolverDnZpotrf(root_dn_handle, CUBLAS_FILL_MODE_LOWER, n, (cuDoubleComplex *)cached_L_dev, n, (cuDoubleComplex *)pwork, potrf_lw, info_dev));
      }
      CUDA_CHECK(cudaMemcpyAsync(&info, info_dev, sizeof(info), cudaMemcpyDeviceToHost, root_dn_stream));
      CUDA_CHECK(cudaStreamSynchronize(root_dn_stream));
      CUDA_CHECK(cudaFree(pwork));
      cp_assert(info == 0);
      cached_L_n = n;
      cached_L_cplx = is_complex;
      cached_L_dev_id = dev;
      cached_L_hash = b_hash;
    }

    if (generalized) {
      // Symmetrize lower -> upper in glob_a, then A' = L^{-1} A L^{-H} on GPU via cuBLAS TRSM
      symmetrize_lower_to_upper(glob_a, n, is_complex);
      CUDA_CHECK(cudaMemcpyAsync(a_dev, glob_a, mat_bytes, cudaMemcpyHostToDevice, root_dn_stream));
      if (!is_complex) {
        const double one = 1.0;
        cp_assert(cublasDtrsm(root_cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                              CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, n, &one,
                              (const double *)cached_L_dev, n, (double *)a_dev, n) == CUBLAS_STATUS_SUCCESS);
        cp_assert(cublasDtrsm(root_cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER,
                              CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, n, n, &one,
                              (const double *)cached_L_dev, n, (double *)a_dev, n) == CUBLAS_STATUS_SUCCESS);
      } else {
        const cuDoubleComplex one = make_cuDoubleComplex(1.0, 0.0);
        cp_assert(cublasZtrsm(root_cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                              CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, n, &one,
                              (const cuDoubleComplex *)cached_L_dev, n, (cuDoubleComplex *)a_dev, n) == CUBLAS_STATUS_SUCCESS);
        cp_assert(cublasZtrsm(root_cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER,
                              CUBLAS_OP_C, CUBLAS_DIAG_NON_UNIT, n, n, &one,
                              (const cuDoubleComplex *)cached_L_dev, n, (cuDoubleComplex *)a_dev, n) == CUBLAS_STATUS_SUCCESS);
      }
      // Standard symmetric/Hermitian eigensolve on reduced A'
      void *dwork = NULL;
      solve_local(root_dn_handle, n, n, n, a_dev, NULL, w_dev, info_dev, dtype,
                  elem, CUBLAS_FILL_MODE_LOWER, &dwork, &found);
      found = nev;
      // Back-transform ONLY the nev requested eigenvectors: Z = L^{-H} V
      const int z_out_cols = nev;
      if (z_out_cols > 0) {
        if (!is_complex) {
          const double one = 1.0;
          cp_assert(cublasDtrsm(root_cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                                CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, n, z_out_cols, &one,
                                (const double *)cached_L_dev, n, (double *)a_dev, n) == CUBLAS_STATUS_SUCCESS);
        } else {
          const cuDoubleComplex one = make_cuDoubleComplex(1.0, 0.0);
          cp_assert(cublasZtrsm(root_cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                                CUBLAS_OP_C, CUBLAS_DIAG_NON_UNIT, n, z_out_cols, &one,
                                (const cuDoubleComplex *)cached_L_dev, n, (cuDoubleComplex *)a_dev, n) == CUBLAS_STATUS_SUCCESS);
        }
        CUDA_CHECK(cudaMemcpyAsync(glob_a, a_dev, (size_t)n * (size_t)z_out_cols * elem,
                                   cudaMemcpyDeviceToHost, root_dn_stream));
      }
      CUDA_CHECK(cudaMemcpyAsync(&info, info_dev, sizeof(info), cudaMemcpyDeviceToHost, root_dn_stream));
      if (nev > 0) {
        CUDA_CHECK(cudaMemcpyAsync(w, w_dev, (size_t)nev * sizeof(double),
                                   cudaMemcpyDeviceToHost, root_dn_stream));
      }
      CUDA_CHECK(cudaStreamSynchronize(root_dn_stream));
      CUDA_CHECK(cudaFree(dwork));
    } else {
      CUDA_CHECK(cudaMemcpyAsync(a_dev, glob_a, mat_bytes, cudaMemcpyHostToDevice, root_dn_stream));
      void *dwork = NULL;
      solve_local(root_dn_handle, n, n, nev, a_dev, NULL, w_dev, info_dev, dtype,
                  elem, CUBLAS_FILL_MODE_UPPER, &dwork, &found);
      CUDA_CHECK(cudaMemcpyAsync(&info, info_dev, sizeof(info), cudaMemcpyDeviceToHost, root_dn_stream));
      CUDA_CHECK(cudaMemcpyAsync(glob_a, a_dev, mat_bytes, cudaMemcpyDeviceToHost, root_dn_stream));
      if (nev > 0) {
        CUDA_CHECK(cudaMemcpyAsync(w, w_dev, (size_t)nev * sizeof(double),
                                   cudaMemcpyDeviceToHost, root_dn_stream));
      }
      CUDA_CHECK(cudaStreamSynchronize(root_dn_stream));
      CUDA_CHECK(cudaFree(dwork));
    }
    CUDA_CHECK(cudaFree(storage));

    for (int r = 0; r < nranks; r++) {
      bc_pack_from_global(gath_buf + (size_t)zdispls[r] * elem, glob_a, n, mb, nb,
                          rsrc, csrc, nprow, npcol, all_meta[5 * r + 0],
                          all_meta[5 * r + 1], all_meta[5 * r + 2],
                          all_meta[5 * r + 4], elem);
    }
    if (!glob_a_is_pinned) free(glob_a);
    free(glob_b);
  }

  int status[2] = {info, found};
  MPI_Bcast(status, 2, MPI_INT, 0, comm);
  info = status[0];
  found = status[1];
  if (nev > 0) {
    MPI_Bcast(w, nev, MPI_DOUBLE, 0, comm);
  }
  MPI_Scatterv(gath_buf, zcnts, zdispls, mpi_t, loc_buf, my_zcnt, mpi_t, 0, comm);
  if (rows > 0 && zcols > 0) {
    for (int j = 0; j < zcols; j++) {
      memcpy((unsigned char *)z + (size_t)j * (size_t)ldz * elem,
             loc_buf + (size_t)j * (size_t)rows * elem,
             (size_t)rows * elem);
    }
  }

  free(loc_buf);
  if (rank == 0) {
    /* gath_buf is cached across SCF steps */
    free(all_meta);
    free(rcnts);
    free(rdispls);
    free(zcnts);
    free(zdispls);
  }

  if (info != 0 || found != nev) {
    fprintf(stderr,
            "ERROR: cuSOLVER root-dense %s failed: info = %d, requested %d, found %d\n",
            generalized ? "generalized solve" : "standard solve", info, nev, found);
    abort();
  }
  return 1;
}

/*******************************************************************************
 * \brief Keep the dense workspace limit and the Fortran triangle adapter in
 * agreement, including large singleton problems that use cuSOLVERMp.
 ******************************************************************************/
int cp_fm_cusolver_uses_dense(int n, int nprow, int npcol) {
  // The typed dense routines query 32-bit workspace sizes.
  return nprow == 1 && npcol == 1 && n <= 16384;
}

/* The distributed HEGVD solver reads the lower triangle. Skip the upper-right
 * rectangle, respecting the independent host and device leading dimensions. */
static void copy_hegvd_input(cuDoubleComplex *dst, size_t dst_ld,
                             const cuDoubleComplex *src, size_t src_ld,
                             size_t rows, size_t cols, size_t top_rows,
                             size_t left_cols, cudaStream_t stream) {
  if (left_cols > 0) {
    CUDA_CHECK(cudaMemcpy2DAsync(dst, dst_ld * sizeof(*dst), src,
                                 src_ld * sizeof(*src), rows * sizeof(*src),
                                 left_cols, cudaMemcpyHostToDevice, stream));
  }
  if (cols > left_cols && rows > top_rows) {
    CUDA_CHECK(cudaMemcpy2DAsync(
        dst + left_cols * dst_ld + top_rows, dst_ld * sizeof(*dst),
        src + left_cols * src_ld + top_rows, src_ld * sizeof(*src),
        (rows - top_rows) * sizeof(*src), cols - left_cols,
        cudaMemcpyHostToDevice, stream));
  }
}

/*******************************************************************************
 * \brief Solve a standard or type-1 generalized FP64 eigenproblem. Matrices
 * share a block distribution; output on the host may have a different stride.
 * The native Mp generalized solver expects lower triangles prepared by the
 * Fortran adapter. All dense and standard solves read upper triangles.
 ******************************************************************************/
void cp_fm_cusolver_solve(void **context, int fortran_comm, const int desc[9],
                          int nprow, int npcol, int myprow, int mypcol,
                          const void *a, const void *b, int ldb, void *z,
                          int ldz, double *w, int nev, int is_complex) {
  const int n = desc[2], mb = desc[4], nb = desc[5];
  const int generalized = ldb >= 0;
  const int local = cp_fm_cusolver_uses_dense(n, nprow, npcol);
  const int rsrc = desc[6], csrc = desc[7], lda = desc[8];
  cp_assert(n > 0 && desc[3] == n && nev >= 0 && nev <= n);
  cp_assert(mb > 0 && nb > 0 && rsrc == csrc);
  const int rows = cusolverMpNUMROC(n, mb, myprow, rsrc, nprow);
  const int cols = cusolverMpNUMROC(n, nb, mypcol, csrc, npcol);
  cp_assert(lda >= 1 && lda >= rows && ldz >= rows && cols >= 0);
  cp_assert(!generalized || ldb >= rows);
  if (!local && try_solve_root_dense(MPI_Comm_f2c(fortran_comm), n, mb, nb,
                                     rsrc, csrc, nprow, npcol, myprow, mypcol,
                                     rows, cols, a, lda, b, ldb, z, ldz, w, nev,
                                     is_complex, generalized)) {
    return;
  }
  const cudaDataType_t dtype = is_complex ? CUDA_C_64F : CUDA_R_64F;
  cp_fm_cusolver_context *ctx =
      get_context(context, fortran_comm, nprow, npcol, local);
  const size_t elem =
      dtype == CUDA_C_64F ? sizeof(cuDoubleComplex) : sizeof(double);
  cp_assert((size_t)cols <= SIZE_MAX / elem / lda);
  const size_t bytes = (size_t)lda * cols * elem;

  cusolverMpMatrixDescriptor_t layout = NULL;
  if (!local)
    CUSOLVER_CHECK(cusolverMpCreateMatrixDesc(&layout, ctx->grid, dtype, n, n,
                                              mb, nb, rsrc, csrc, lda));

  // One allocation for A, Z, optional B, W and info. Each matrix starts at
  // a cudaMalloc-aligned address, even on a rank with no local columns.
  const size_t align = 256;
  cp_assert(bytes <= SIZE_MAX - align);
  const size_t pitch = bytes ? (bytes + align - 1) / align * align : align;
  const size_t wbytes = (size_t)n * sizeof(double);
  const int nmats = 1 + !local + generalized;
  cp_assert(pitch <= (SIZE_MAX - wbytes - sizeof(int)) / nmats);
  unsigned char *storage = NULL;
  CUDA_CHECK(
      cudaMalloc((void **)&storage, nmats * pitch + wbytes + sizeof(int)));
  void *a_dev = storage, *z_dev = local ? storage : storage + pitch;
  void *b_dev = generalized ? storage + (nmats - 1) * pitch : NULL;
  double *w_dev = (double *)(storage + nmats * pitch);
  int *info_dev = (int *)(w_dev + n);

  if (bytes && rows > 0 && is_complex && generalized && !local) {
    const int top_rows = cusolverMpNUMROC(n / 2, mb, myprow, rsrc, nprow);
    const int left_cols = cusolverMpNUMROC(n / 2, nb, mypcol, csrc, npcol);
    copy_hegvd_input(a_dev, lda, a, lda, rows, cols, top_rows, left_cols,
                     ctx->stream);
    copy_hegvd_input(b_dev, lda, b, ldb, rows, cols, top_rows, left_cols,
                     ctx->stream);
  } else if (bytes && rows > 0) {
    CUDA_CHECK(
        cudaMemcpyAsync(a_dev, a, bytes, cudaMemcpyHostToDevice, ctx->stream));
    if (generalized) {
      CUDA_CHECK(cudaMemcpy2DAsync(b_dev, lda * elem, b, ldb * elem,
                                   rows * elem, cols, cudaMemcpyHostToDevice,
                                   ctx->stream));
    }
  }

  // Older cuSOLVERMp versions need valid matrix pointers for the standard
  // query.
  void *dwork = NULL, *hwork = NULL;
  int found = nev;
  if (local) {
    solve_local(ctx->dense, n, lda, nev, a_dev, b_dev, w_dev, info_dev, dtype,
                elem, CUBLAS_FILL_MODE_UPPER, &dwork, &found);
  } else {
    size_t dsize, hsize;
    if (generalized) {
      CUSOLVER_CHECK(cusolverMpSygvd_bufferSize(
          ctx->handle, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR,
          CUBLAS_FILL_MODE_LOWER, n, 1, 1, layout, 1, 1, layout, 1, 1, layout,
          dtype, &dsize, &hsize));
    } else {
      CUSOLVER_CHECK(cusolverMpSyevd_bufferSize(
          ctx->handle, "V", CUBLAS_FILL_MODE_UPPER, n, a_dev, 1, 1, layout,
          w_dev, z_dev, 1, 1, layout, dtype, &dsize, &hsize));
    }
    CUDA_CHECK(cudaMalloc(&dwork, dsize ? dsize : 1));
    CUDA_CHECK(cudaMallocHost(&hwork, hsize ? hsize : 1));

    if (generalized) {
      CUSOLVER_CHECK(cusolverMpSygvd(
          ctx->handle, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR,
          CUBLAS_FILL_MODE_LOWER, n, a_dev, 1, 1, layout, b_dev, 1, 1, layout,
          w_dev, z_dev, 1, 1, layout, dtype, dwork, dsize, hwork, hsize,
          info_dev));
    } else {
      CUSOLVER_CHECK(cusolverMpSyevd(ctx->handle, "V", CUBLAS_FILL_MODE_UPPER,
                                     n, a_dev, 1, 1, layout, w_dev, z_dev, 1, 1,
                                     layout, dtype, dwork, dsize, hwork, hsize,
                                     info_dev));
    }

#if !defined(__CUSOLVERMP_NCCL)
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    CAL_CHECK(cal_stream_sync(ctx->cal_comm, ctx->stream));
#endif
  }
  int info = -1;
  CUDA_CHECK(cudaMemcpyAsync(&info, info_dev, sizeof(info),
                             cudaMemcpyDeviceToHost, ctx->stream));
  // The generalized interface returns only the requested local columns.
  const int zcols =
      generalized ? cusolverMpNUMROC(nev, nb, mypcol, csrc, npcol) : cols;
  if (rows > 0 && zcols > 0) {
    CUDA_CHECK(cudaMemcpy2DAsync(z, ldz * elem, z_dev, lda * elem, rows * elem,
                                 zcols, cudaMemcpyDeviceToHost, ctx->stream));
  }
  if (nev > 0) {
    CUDA_CHECK(cudaMemcpyAsync(w, w_dev, nev * sizeof(double),
                               cudaMemcpyDeviceToHost, ctx->stream));
  }
  CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
  if (info != 0 || found != nev) {
    fprintf(stderr,
            "ERROR: cuSOLVER %s failed: info = %d, requested %d, found %d\n",
            generalized ? "generalized solve" : "standard solve", info, nev,
            found);
    abort();
  }

  if (hwork)
    CUDA_CHECK(cudaFreeHost(hwork));
  CUDA_CHECK(cudaFree(dwork));
  CUDA_CHECK(cudaFree(storage));
  if (layout)
    CUSOLVER_CHECK(cusolverMpDestroyMatrixDesc(layout));
}

#endif

// EOF
