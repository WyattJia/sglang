// Native CUPTI Hardware Event System (HES) activity collector for SGLang.
//
// Exposes a pure C ABI so Python can compile and load it via ctypes *before*
// PyTorch initializes a CUDA context (required by cuptiActivityEnableHWTrace).
// Kernel activity records are paired with SGLang forward passes via CUPTI
// external correlation IDs (CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0) so both
// Eager launches and CUDA Graph replays attribute cleanly without Kineto.

#include <cuda.h>
#include <cupti.h>
#include <dlfcn.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(CUPTI_API_VERSION) && CUPTI_API_VERSION >= 130100
using KernelRecordT = CUpti_ActivityKernel11;
#elif defined(CUPTI_API_VERSION) && CUPTI_API_VERSION >= 130000
using KernelRecordT = CUpti_ActivityKernel10;
#else
using KernelRecordT = CUpti_ActivityKernel9;
#endif

extern "C" {

struct SglangCuptiHesStatus {
  uint32_t armed;
  uint32_t active;
  uint32_t hes_enabled;
  uint32_t header_version;
  uint32_t library_version;
  int32_t last_cupti_status;
  int32_t last_cuda_status;
  char mode[32];
  char cupti_library_path[512];
  char detail[256];
};

struct SglangCuptiKernelRecord {
  uint64_t start_ns;
  uint64_t end_ns;
  uint64_t step_id;
  uint64_t graph_node_id;
  uint32_t device_id;
  uint32_t context_id;
  uint32_t stream_id;
  uint32_t correlation_id;
  uint32_t graph_id;
  uint32_t name_id;
  uint32_t flags;
  uint32_t reserved;
};

struct SglangCuptiSnapshotMeta {
  uint64_t window_start_ns;
  uint64_t window_end_ns;
  uint64_t dropped_records;
  uint64_t truncated_records;
  uint64_t state_errors;
  uint64_t parse_errors;
  uint64_t buffer_errors;
  uint64_t total_kernel_records;
  uint64_t num_records;
  uint64_t num_names;
  uint32_t hes_enabled;
  uint32_t header_version;
  uint32_t library_version;
  uint32_t reserved;
  char mode[32];
  char cupti_library_path[512];
  char detail[256];
};

}  // extern "C"

namespace {

constexpr uint64_t kAmbiguousStepId = std::numeric_limits<uint64_t>::max();
constexpr uint64_t kDefaultMaxRecords = 200000;
constexpr uint64_t kMinBufferBytes = 64 * 1024;
constexpr uint64_t kMaxBufferBytes = 16 * 1024 * 1024;
constexpr uint64_t kDefaultBufferBytes = 1024 * 1024;

struct RawKernelEvent {
  uint64_t start_ns;
  uint64_t end_ns;
  uint64_t graph_node_id;
  uint32_t device_id;
  uint32_t context_id;
  uint32_t stream_id;
  uint32_t correlation_id;
  uint32_t graph_id;
  uint32_t flags;
  std::string name;
};

struct RawExtCorr {
  uint32_t correlation_id;
  uint64_t external_id;
};

// Serializes lifecycle calls (arm / start / stop / shutdown).
// Never acquired from CUPTI callbacks so cuptiActivityFlushAll cannot deadlock.
std::mutex g_lifecycle_mutex;

// Protects in-flight record buffers shared between buffer_completed and stop.
std::mutex g_data_mutex;

bool g_armed = false;
bool g_subscribed = false;
bool g_hes_enabled = false;
uint32_t g_library_version = 0;
int32_t g_last_cupti_status = CUPTI_SUCCESS;
int32_t g_last_cuda_status = CUDA_SUCCESS;
CUpti_SubscriberHandle g_subscriber = nullptr;
std::string g_mode = "unarmed";
std::string g_cupti_library_path;
std::string g_detail;

std::atomic<bool> g_armed_atomic{false};
std::atomic<bool> g_active{false};
std::atomic<uint64_t> g_buffer_size_bytes{kDefaultBufferBytes};
std::atomic<uint64_t> g_max_records{kDefaultMaxRecords};

std::atomic<uint64_t> g_dropped_records{0};
std::atomic<uint64_t> g_truncated_records{0};
std::atomic<uint64_t> g_state_errors{0};
std::atomic<uint64_t> g_parse_errors{0};
std::atomic<uint64_t> g_buffer_errors{0};
std::atomic<uint64_t> g_total_kernel_records{0};

uint64_t g_window_start_ns = 0;
uint64_t g_window_end_ns = 0;

std::vector<RawKernelEvent> g_inflight_kernels;
std::unordered_map<uint32_t, uint64_t> g_ext_corr_map;

// Snapshot storage populated on stop() and readable until next start()/shutdown().
std::vector<SglangCuptiKernelRecord> g_snapshot_records;
std::vector<std::string> g_snapshot_names;
std::vector<const char*> g_snapshot_name_ptrs;

void copy_cstr(char* dst, size_t dst_size, const std::string& src) {
  if (!dst || dst_size == 0) return;
  const size_t n = src.size() < (dst_size - 1) ? src.size() : (dst_size - 1);
  if (n > 0) std::memcpy(dst, src.data(), n);
  dst[n] = '\0';
}

std::string cupti_error_str(CUptiResult status) {
  const char* msg = nullptr;
  cuptiGetResultString(status, &msg);
  return msg ? std::string(msg) : ("CUPTI error " + std::to_string(int(status)));
}

std::string cuda_error_str(CUresult status) {
  const char* msg = nullptr;
  cuGetErrorString(status, &msg);
  return msg ? std::string(msg) : ("CUDA driver error " + std::to_string(int(status)));
}

void CUPTIAPI state_callback(
    void*, CUpti_CallbackDomain domain, CUpti_CallbackId, const void*) {
  if (domain != CUPTI_CB_DOMAIN_STATE) return;
  g_state_errors.fetch_add(1, std::memory_order_relaxed);
}

void CUPTIAPI buffer_requested(
    uint8_t** buffer, size_t* size, size_t* max_records) {
  const size_t req_size =
      static_cast<size_t>(g_buffer_size_bytes.load(std::memory_order_relaxed));
  *max_records = 0;
  void* ptr = nullptr;
  if (posix_memalign(&ptr, 8, req_size) != 0 || ptr == nullptr) {
    g_buffer_errors.fetch_add(1, std::memory_order_relaxed);
    *buffer = nullptr;
    *size = 0;
    return;
  }
  *buffer = static_cast<uint8_t*>(ptr);
  *size = req_size;
}

void CUPTIAPI buffer_completed(
    CUcontext context,
    uint32_t stream_id,
    uint8_t* buffer,
    size_t,
    size_t valid_size) {
  std::vector<RawKernelEvent> local_kernels;
  std::vector<RawExtCorr> local_ext;

  if (buffer != nullptr && valid_size > 0) {
    CUpti_Activity* record = nullptr;
    CUptiResult status = CUPTI_SUCCESS;
    while ((status = cuptiActivityGetNextRecord(buffer, valid_size, &record)) ==
           CUPTI_SUCCESS) {
      if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL ||
          record->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
        const auto* kernel = reinterpret_cast<const KernelRecordT*>(record);
        RawKernelEvent ev{};
        ev.start_ns = kernel->start;
        ev.end_ns = kernel->end;
        ev.graph_node_id = kernel->graphNodeId;
        ev.device_id = kernel->deviceId;
        ev.context_id = kernel->contextId;
        ev.stream_id = kernel->streamId;
        ev.correlation_id = kernel->correlationId;
        ev.graph_id = kernel->graphId;
        ev.flags = (kernel->start != 0 && kernel->end > kernel->start) ? 1u : 0u;
        ev.name = kernel->name ? kernel->name : "";
        local_kernels.push_back(std::move(ev));
      } else if (record->kind == CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION) {
        const auto* ext =
            reinterpret_cast<const CUpti_ActivityExternalCorrelation*>(record);
        if (ext->externalKind == CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0) {
          local_ext.push_back(RawExtCorr{ext->correlationId, ext->externalId});
        }
      }
    }
    if (status != CUPTI_ERROR_MAX_LIMIT_REACHED) {
      g_parse_errors.fetch_add(1, std::memory_order_relaxed);
    }
  }

  size_t dropped = 0;
  const CUptiResult drop_status =
      cuptiActivityGetNumDroppedRecords(context, stream_id, &dropped);
  if (drop_status != CUPTI_SUCCESS) {
    g_parse_errors.fetch_add(1, std::memory_order_relaxed);
  } else if (dropped > 0) {
    g_dropped_records.fetch_add(dropped, std::memory_order_relaxed);
  }

  if (buffer != nullptr) {
    std::free(buffer);
  }

  if (local_kernels.empty() && local_ext.empty()) {
    return;
  }

  const uint64_t cap = g_max_records.load(std::memory_order_relaxed);
  std::lock_guard<std::mutex> lock(g_data_mutex);

  for (const auto& ext : local_ext) {
    auto it = g_ext_corr_map.find(ext.correlation_id);
    if (it == g_ext_corr_map.end()) {
      g_ext_corr_map.emplace(ext.correlation_id, ext.external_id);
    } else if (it->second != ext.external_id) {
      it->second = kAmbiguousStepId;
    }
  }

  if (!local_kernels.empty()) {
    g_total_kernel_records.fetch_add(
        local_kernels.size(), std::memory_order_relaxed);
    for (auto& ev : local_kernels) {
      if (g_inflight_kernels.size() < cap) {
        g_inflight_kernels.push_back(std::move(ev));
      } else {
        g_truncated_records.fetch_add(1, std::memory_order_relaxed);
      }
    }
  }
}

void fill_status(SglangCuptiHesStatus* out) {
  if (!out) return;
  std::memset(out, 0, sizeof(*out));
  out->armed = g_armed ? 1u : 0u;
  out->active = g_active.load(std::memory_order_acquire) ? 1u : 0u;
  out->hes_enabled = g_hes_enabled ? 1u : 0u;
  out->header_version = static_cast<uint32_t>(CUPTI_API_VERSION);
  out->library_version = g_library_version;
  out->last_cupti_status = g_last_cupti_status;
  out->last_cuda_status = g_last_cuda_status;
  copy_cstr(out->mode, sizeof(out->mode), g_mode);
  copy_cstr(
      out->cupti_library_path,
      sizeof(out->cupti_library_path),
      g_cupti_library_path);
  copy_cstr(out->detail, sizeof(out->detail), g_detail);
}

bool abi_compatible(uint32_t header_ver, uint32_t lib_ver) {
  if (header_ver == lib_ver) return true;
  // CUDA 13+ uses MMmmpp encoding (e.g. 130001); match major.minor (1300xx).
  if (header_ver >= 130000 && lib_ver >= 130000) {
    return (header_ver / 100) == (lib_ver / 100);
  }
  return false;
}

}  // namespace

extern "C" {

int sglang_cupti_hes_status(SglangCuptiHesStatus* out_status) {
  std::lock_guard<std::mutex> lock(g_lifecycle_mutex);
  fill_status(out_status);
  return 0;
}

int sglang_cupti_hes_arm(
    int request_hes, int allow_fallback, SglangCuptiHesStatus* out_status) {
  std::lock_guard<std::mutex> lock(g_lifecycle_mutex);

  Dl_info dl_info{};
  if (dladdr(reinterpret_cast<void*>(&cuptiGetVersion), &dl_info) &&
      dl_info.dli_fname) {
    g_cupti_library_path = dl_info.dli_fname;
  }

  uint32_t lib_ver = 0;
  CUptiResult cupti_rc = cuptiGetVersion(&lib_ver);
  g_last_cupti_status = static_cast<int32_t>(cupti_rc);
  if (cupti_rc != CUPTI_SUCCESS) {
    g_detail = "cuptiGetVersion failed: " + cupti_error_str(cupti_rc);
    fill_status(out_status);
    return -1;
  }
  g_library_version = lib_ver;

  if (!abi_compatible(static_cast<uint32_t>(CUPTI_API_VERSION), lib_ver)) {
    g_detail = "CUPTI header/library ABI mismatch: header=" +
               std::to_string(CUPTI_API_VERSION) +
               " library=" + std::to_string(lib_ver);
    fill_status(out_status);
    return -2;
  }

  if (g_armed) {
    if (request_hes && !allow_fallback && !g_hes_enabled) {
      g_detail = "Already armed in ordinary mode; HES requires arming before CUDA context creation";
      fill_status(out_status);
      return -3;
    }
    fill_status(out_status);
    return 0;
  }

  CUresult cuda_rc = cuInit(0);
  g_last_cuda_status = static_cast<int32_t>(cuda_rc);
  if (cuda_rc != CUDA_SUCCESS) {
    g_detail = "cuInit failed: " + cuda_error_str(cuda_rc);
    fill_status(out_status);
    return -4;
  }

  CUcontext current_ctx = nullptr;
  cuda_rc = cuCtxGetCurrent(&current_ctx);
  g_last_cuda_status = static_cast<int32_t>(cuda_rc);
  if (cuda_rc != CUDA_SUCCESS) {
    g_detail = "cuCtxGetCurrent failed: " + cuda_error_str(cuda_rc);
    fill_status(out_status);
    return -5;
  }

  bool hes_ok = false;
  std::string mode = "ordinary";
  std::string detail = "hes_not_requested";

  if (request_hes) {
    if (current_ctx != nullptr) {
      if (!allow_fallback) {
        g_detail =
            "CUDA context already exists before HES arming; arm before torch.cuda initialization";
        fill_status(out_status);
        return -6;
      }
      detail = "fallback_ordinary: cuda context already exists";
    } else {
      using EnableHWTraceFn = CUptiResult (*)(uint8_t);
      auto* enable_hw_trace = reinterpret_cast<EnableHWTraceFn>(
          dlsym(RTLD_DEFAULT, "cuptiActivityEnableHWTrace"));
      if (enable_hw_trace != nullptr) {
        cupti_rc = enable_hw_trace(1);
        g_last_cupti_status = static_cast<int32_t>(cupti_rc);
        if (cupti_rc == CUPTI_SUCCESS) {
          hes_ok = true;
          mode = "hes";
          detail = "ok";
        } else if (allow_fallback) {
          detail = "fallback_ordinary: cuptiActivityEnableHWTrace failed: " +
                   cupti_error_str(cupti_rc);
        } else {
          g_detail = "cuptiActivityEnableHWTrace failed: " +
                     cupti_error_str(cupti_rc);
          fill_status(out_status);
          return -7;
        }
      } else {
        if (!allow_fallback) {
          g_detail =
              "Loaded libcupti does not export cuptiActivityEnableHWTrace "
              "(requires CUDA 12.8+ CUPTI)";
          fill_status(out_status);
          return -8;
        }
        detail = "fallback_ordinary: libcupti lacks cuptiActivityEnableHWTrace";
      }
    }
  }

  cupti_rc = cuptiSubscribe(&g_subscriber, state_callback, nullptr);
  g_last_cupti_status = static_cast<int32_t>(cupti_rc);
  if (cupti_rc != CUPTI_SUCCESS) {
    g_subscriber = nullptr;
    g_detail = "cuptiSubscribe failed: " + cupti_error_str(cupti_rc);
    fill_status(out_status);
    return -9;
  }
  g_subscribed = true;

  cupti_rc = cuptiEnableDomain(1, g_subscriber, CUPTI_CB_DOMAIN_STATE);
  g_last_cupti_status = static_cast<int32_t>(cupti_rc);
  if (cupti_rc != CUPTI_SUCCESS) {
    cuptiUnsubscribe(g_subscriber);
    g_subscriber = nullptr;
    g_subscribed = false;
    g_detail = "cuptiEnableDomain(STATE) failed: " + cupti_error_str(cupti_rc);
    fill_status(out_status);
    return -10;
  }

  cupti_rc = cuptiActivityRegisterCallbacks(buffer_requested, buffer_completed);
  g_last_cupti_status = static_cast<int32_t>(cupti_rc);
  if (cupti_rc != CUPTI_SUCCESS) {
    cuptiUnsubscribe(g_subscriber);
    g_subscriber = nullptr;
    g_subscribed = false;
    g_detail =
        "cuptiActivityRegisterCallbacks failed: " + cupti_error_str(cupti_rc);
    fill_status(out_status);
    return -11;
  }

  g_hes_enabled = hes_ok;
  g_mode = mode;
  g_detail = detail;
  g_armed = true;
  g_armed_atomic.store(true, std::memory_order_release);
  fill_status(out_status);
  return 0;
}

int sglang_cupti_hes_start(uint64_t max_records, uint64_t buffer_size_bytes) {
  std::lock_guard<std::mutex> lock(g_lifecycle_mutex);
  if (!g_armed) {
    g_detail = "CUPTI HES collector is not armed";
    return -1;
  }
  if (g_active.load(std::memory_order_acquire)) {
    g_detail = "CUPTI HES capture is already active";
    return -2;
  }

  uint64_t buf_bytes =
      buffer_size_bytes == 0 ? kDefaultBufferBytes : buffer_size_bytes;
  if (buf_bytes < kMinBufferBytes) buf_bytes = kMinBufferBytes;
  if (buf_bytes > kMaxBufferBytes) buf_bytes = kMaxBufferBytes;
  g_buffer_size_bytes.store(buf_bytes, std::memory_order_relaxed);
  g_max_records.store(
      max_records == 0 ? kDefaultMaxRecords : max_records,
      std::memory_order_relaxed);

  g_dropped_records.store(0, std::memory_order_relaxed);
  g_truncated_records.store(0, std::memory_order_relaxed);
  g_state_errors.store(0, std::memory_order_relaxed);
  g_parse_errors.store(0, std::memory_order_relaxed);
  g_buffer_errors.store(0, std::memory_order_relaxed);
  g_total_kernel_records.store(0, std::memory_order_relaxed);

  {
    std::lock_guard<std::mutex> dlock(g_data_mutex);
    g_inflight_kernels.clear();
    g_ext_corr_map.clear();
    g_snapshot_records.clear();
    g_snapshot_names.clear();
    g_snapshot_name_ptrs.clear();
  }

  uint64_t ts = 0;
  CUptiResult rc = cuptiGetTimestamp(&ts);
  g_last_cupti_status = static_cast<int32_t>(rc);
  if (rc != CUPTI_SUCCESS) {
    g_detail = "cuptiGetTimestamp(start) failed: " + cupti_error_str(rc);
    return -3;
  }
  g_window_start_ns = ts;
  g_window_end_ns = ts;

  constexpr CUpti_ActivityKind kCaptureKinds[] = {
      CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
      CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION,
      CUPTI_ACTIVITY_KIND_RUNTIME,
      CUPTI_ACTIVITY_KIND_DRIVER,
  };
  constexpr const char* kCaptureKindNames[] = {
      "CONCURRENT_KERNEL",
      "EXTERNAL_CORRELATION",
      "RUNTIME",
      "DRIVER",
  };
  constexpr size_t kNumCaptureKinds =
      sizeof(kCaptureKinds) / sizeof(kCaptureKinds[0]);

  for (size_t i = 0; i < kNumCaptureKinds; ++i) {
    rc = cuptiActivityEnable(kCaptureKinds[i]);
    g_last_cupti_status = static_cast<int32_t>(rc);
    if (rc != CUPTI_SUCCESS) {
      for (size_t j = i; j > 0; --j) {
        cuptiActivityDisable(kCaptureKinds[j - 1]);
      }
      g_detail = std::string("cuptiActivityEnable(") + kCaptureKindNames[i] +
                 ") failed: " + cupti_error_str(rc);
      return -4 - static_cast<int>(i);
    }
  }

  g_active.store(true, std::memory_order_release);
  return 0;
}

int sglang_cupti_hes_push_step(uint64_t step_id) {
  if (!g_active.load(std::memory_order_acquire)) return 1;
  const CUptiResult rc = cuptiActivityPushExternalCorrelationId(
      CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, step_id);
  return rc == CUPTI_SUCCESS ? 0 : static_cast<int>(rc);
}

int sglang_cupti_hes_pop_step(uint64_t* popped_id) {
  // Always pop if armed so a concurrent stop() never leaks an unmatched ID
  // on the calling thread's external correlation stack.
  if (!g_armed_atomic.load(std::memory_order_acquire)) return 1;
  uint64_t popped = 0;
  const CUptiResult rc = cuptiActivityPopExternalCorrelationId(
      CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, &popped);
  if (popped_id) *popped_id = popped;
  return rc == CUPTI_SUCCESS ? 0 : static_cast<int>(rc);
}

int sglang_cupti_hes_stop(SglangCuptiSnapshotMeta* out_meta) {
  std::lock_guard<std::mutex> lock(g_lifecycle_mutex);
  if (!g_active.load(std::memory_order_acquire)) {
    g_detail = "CUPTI HES capture is not active";
    return -1;
  }

  // Record window_end_ns BEFORE disabling/flushing (after caller's GPU sync)
  // so uncovered_ns excludes profiler flush/parse overhead.
  uint64_t end_ts = g_window_start_ns;
  CUptiResult rc_ts = cuptiGetTimestamp(&end_ts);
  if (rc_ts == CUPTI_SUCCESS && end_ts >= g_window_start_ns) {
    g_window_end_ns = end_ts;
  } else {
    g_window_end_ns = g_window_start_ns;
  }

  g_active.store(false, std::memory_order_release);

  // Disable and flush outside g_data_mutex so buffer_completed never deadlocks.
  CUptiResult rc_dis_drv = cuptiActivityDisable(CUPTI_ACTIVITY_KIND_DRIVER);
  CUptiResult rc_dis_rt = cuptiActivityDisable(CUPTI_ACTIVITY_KIND_RUNTIME);
  CUptiResult rc_dis_e =
      cuptiActivityDisable(CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION);
  CUptiResult rc_dis_k =
      cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
  CUptiResult rc_flush1 = cuptiActivityFlushAll(0);
  CUptiResult rc_flush2 =
      cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);

  CUptiResult first_err = CUPTI_SUCCESS;
  for (CUptiResult r : {rc_ts,
                        rc_dis_drv,
                        rc_dis_rt,
                        rc_dis_e,
                        rc_dis_k,
                        rc_flush1,
                        rc_flush2}) {
    if (r != CUPTI_SUCCESS && first_err == CUPTI_SUCCESS) {
      first_err = r;
    }
  }
  g_last_cupti_status = static_cast<int32_t>(first_err);
  if (first_err != CUPTI_SUCCESS) {
    g_detail = "CUPTI stop/flush error: " + cupti_error_str(first_err);
  }

  std::lock_guard<std::mutex> dlock(g_data_mutex);
  g_snapshot_records.clear();
  g_snapshot_names.clear();
  g_snapshot_name_ptrs.clear();
  g_snapshot_records.reserve(g_inflight_kernels.size());

  std::unordered_map<std::string, uint32_t> name_to_id;
  name_to_id.reserve(128);

  for (const auto& ev : g_inflight_kernels) {
    uint32_t name_id = 0;
    auto nit = name_to_id.find(ev.name);
    if (nit == name_to_id.end()) {
      name_id = static_cast<uint32_t>(g_snapshot_names.size());
      name_to_id.emplace(ev.name, name_id);
      g_snapshot_names.push_back(ev.name);
    } else {
      name_id = nit->second;
    }

    uint64_t step_id = 0;
    auto cit = g_ext_corr_map.find(ev.correlation_id);
    if (cit != g_ext_corr_map.end()) {
      step_id = cit->second;
    }

    SglangCuptiKernelRecord rec{};
    rec.start_ns = ev.start_ns;
    rec.end_ns = ev.end_ns;
    rec.step_id = step_id;
    rec.graph_node_id = ev.graph_node_id;
    rec.device_id = ev.device_id;
    rec.context_id = ev.context_id;
    rec.stream_id = ev.stream_id;
    rec.correlation_id = ev.correlation_id;
    rec.graph_id = ev.graph_id;
    rec.name_id = name_id;
    rec.flags = ev.flags;
    rec.reserved = 0;
    g_snapshot_records.push_back(rec);
  }

  g_snapshot_name_ptrs.reserve(g_snapshot_names.size());
  for (const auto& s : g_snapshot_names) {
    g_snapshot_name_ptrs.push_back(s.c_str());
  }

  g_inflight_kernels.clear();
  g_ext_corr_map.clear();

  if (out_meta) {
    std::memset(out_meta, 0, sizeof(*out_meta));
    out_meta->window_start_ns = g_window_start_ns;
    out_meta->window_end_ns = g_window_end_ns;
    out_meta->dropped_records =
        g_dropped_records.load(std::memory_order_relaxed);
    out_meta->truncated_records =
        g_truncated_records.load(std::memory_order_relaxed);
    out_meta->state_errors = g_state_errors.load(std::memory_order_relaxed);
    out_meta->parse_errors = g_parse_errors.load(std::memory_order_relaxed);
    out_meta->buffer_errors = g_buffer_errors.load(std::memory_order_relaxed);
    out_meta->total_kernel_records =
        g_total_kernel_records.load(std::memory_order_relaxed);
    out_meta->num_records = g_snapshot_records.size();
    out_meta->num_names = g_snapshot_name_ptrs.size();
    out_meta->hes_enabled = g_hes_enabled ? 1u : 0u;
    out_meta->header_version = static_cast<uint32_t>(CUPTI_API_VERSION);
    out_meta->library_version = g_library_version;
    copy_cstr(out_meta->mode, sizeof(out_meta->mode), g_mode);
    copy_cstr(
        out_meta->cupti_library_path,
        sizeof(out_meta->cupti_library_path),
        g_cupti_library_path);
    copy_cstr(out_meta->detail, sizeof(out_meta->detail), g_detail);
  }

  return first_err == CUPTI_SUCCESS ? 0 : -2;
}

const SglangCuptiKernelRecord* sglang_cupti_hes_snapshot_records(
    uint64_t* out_count) {
  std::lock_guard<std::mutex> lock(g_lifecycle_mutex);
  if (out_count) *out_count = g_snapshot_records.size();
  return g_snapshot_records.empty() ? nullptr : g_snapshot_records.data();
}

const char* const* sglang_cupti_hes_snapshot_names(uint64_t* out_count) {
  std::lock_guard<std::mutex> lock(g_lifecycle_mutex);
  if (out_count) *out_count = g_snapshot_name_ptrs.size();
  return g_snapshot_name_ptrs.empty() ? nullptr : g_snapshot_name_ptrs.data();
}

int sglang_cupti_hes_shutdown() {
  std::lock_guard<std::mutex> lock(g_lifecycle_mutex);
  if (g_active.exchange(false, std::memory_order_acq_rel)) {
    cuptiActivityDisable(CUPTI_ACTIVITY_KIND_DRIVER);
    cuptiActivityDisable(CUPTI_ACTIVITY_KIND_RUNTIME);
    cuptiActivityDisable(CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION);
    cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    cuptiActivityFlushAll(0);
    cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
  }
  if (g_subscribed && g_subscriber != nullptr) {
    cuptiUnsubscribe(g_subscriber);
    g_subscriber = nullptr;
    g_subscribed = false;
  }
  {
    std::lock_guard<std::mutex> dlock(g_data_mutex);
    g_inflight_kernels.clear();
    g_ext_corr_map.clear();
    g_snapshot_records.clear();
    g_snapshot_names.clear();
    g_snapshot_name_ptrs.clear();
  }
  g_armed = false;
  g_armed_atomic.store(false, std::memory_order_release);
  g_hes_enabled = false;
  g_mode = "unarmed";
  return 0;
}

}  // extern "C"
