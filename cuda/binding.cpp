#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "env_kernel.h"
#include "rl_binding.h"
#include "rsc/arena_geom.h"
#include "rsc/boost_pads.h"
#include "rsc/broadphase.h"
#include "rsc/cmf.h"
#include "rsc/grid_bp.h"
#include "rsc/interior_box.h"
#include "rsc/zone_build.h"

namespace {

template <class T>
torch::Tensor upload(const std::vector<T> &values,
                     const torch::Device &device) {
  const int64_t bytes = std::max<int64_t>(sizeof(T) * values.size(), 1);
  torch::Tensor host = torch::zeros({bytes}, torch::kUInt8);
  if (!values.empty()) {
    std::memcpy(host.data_ptr(), values.data(), sizeof(T) * values.size());
  }
  return host.to(device);
}

template <class T> const T *device_ptr(const torch::Tensor &tensor) {
  return reinterpret_cast<const T *>(tensor.data_ptr());
}

rsc::ZoneTable upload_zone(const rsc::ZoneLists &lists,
                           const torch::Device &device,
                           torch::Tensor &cells, torch::Tensor &tris) {
  cells = upload(lists.cells, device);
  tris = upload(lists.tris, device);
  rsc::ZoneTable zone = lists.shape;
  zone.cells = device_ptr<uint32_t>(cells);
  zone.tris = device_ptr<uint16_t>(tris);
  return zone;
}

struct GeometryBuffers {
  rsc::env::Shared shared;
  torch::Tensor tris, edges, tri_local, leaves, subtrees, meshes;
  torch::Tensor cell_mask, static_lo, static_hi, perm, layout;
  torch::Tensor grid_offsets, grid_tris, grid_mesh_offsets;
  torch::Tensor ray_cells, ray_tris, ball_cells, ball_tris;
  torch::Tensor car_cells, car_tris;

  void init(const std::string &soccar_dir, const torch::Device &device) {
    auto meshes_cpu = rsc::load_arena_meshes(soccar_dir);
    TORCH_CHECK(meshes_cpu.has_value(), "failed to load arena meshes from ",
                soccar_dir);
    const rsc::ArenaGeom geom = rsc::build_arena_geom(*meshes_cpu);
    const rsc::Broadphase bp = rsc::build_broadphase(*meshes_cpu);
    const rsc::ArenaGrid grid = rsc::build_arena_grid(geom);
    tris = upload(geom.tris, device);
    edges = upload(geom.edges, device);
    tri_local = upload(geom.tri_local, device);
    leaves = upload(geom.leaves, device);
    subtrees = upload(geom.subtrees, device);
    meshes = upload(geom.meshes, device);
    cell_mask = upload(bp.cell_mask, device);
    static_lo = upload(bp.static_lo, device);
    static_hi = upload(bp.static_hi, device);
    perm = upload(bp.quicksort_perm, device);
    layout =
        upload(std::vector<rsc::pads::PadLayout>{rsc::pads::make_pad_layout()},
               device);
    grid_offsets = upload(grid.cell_offsets, device);
    grid_tris = upload(grid.cell_tris, device);
    grid_mesh_offsets = upload(grid.mesh_tri_offsets, device);
    rsc::ArenaView &v = shared.arena;
    v.tris = device_ptr<rsc::Tri>(tris);
    v.edges = device_ptr<rsc::EdgeInfo>(edges);
    v.tri_local = device_ptr<int32_t>(tri_local);
    v.leaves = device_ptr<rsc::QBox>(leaves);
    v.subtrees = device_ptr<rsc::SubtreeRange>(subtrees);
    v.meshes = device_ptr<rsc::MeshQuant>(meshes);
    v.num_meshes = static_cast<int32_t>(geom.meshes.size());
    v.flat = geom.flat;
    for (int32_t i = 0; i < rsc::kNumFlatBoxes; ++i)
      v.flat_boxes[i] = geom.flat_boxes[i];
    v.grid = grid.view();
    v.grid.cell_offsets = device_ptr<uint32_t>(grid_offsets);
    v.grid.cell_tris = device_ptr<uint16_t>(grid_tris);
    v.grid.mesh_tri_offsets = device_ptr<int32_t>(grid_mesh_offsets);
    const auto zones = rsc::build_arena_zones(geom, shared.cfg);
    TORCH_CHECK(zones.has_value(), "arena zone tables overflow their packing");
    v.zones.ray = upload_zone(zones->ray, device, ray_cells, ray_tris);
    v.zones.ball = upload_zone(zones->ball, device, ball_cells, ball_tris);
    v.zones.car = upload_zone(zones->car, device, car_cells, car_tris);
    shared.bp = bp.params;
    shared.bp.cell_mask = device_ptr<uint32_t>(cell_mask);
    shared.bp.static_lo = device_ptr<rsc::Vec3>(static_lo);
    shared.bp.static_hi = device_ptr<rsc::Vec3>(static_hi);
    shared.bp.quicksort_perm = device_ptr<uint8_t>(perm);
    shared.layout = device_ptr<rsc::pads::PadLayout>(layout);
    rsc::env::fill_interior_boxes(shared, geom.tris.data(),
                                  static_cast<int32_t>(geom.tris.size()));
  }
};

struct CompactionBuffers {
  torch::Tensor active;
  torch::Tensor wall_active;
  torch::Tensor remaining;
  torch::Tensor active_count;

  void init(int64_t count, torch::Device device) {
    const auto i32 = torch::TensorOptions().dtype(torch::kInt32).device(device);
    const auto u8 = torch::TensorOptions().dtype(torch::kUInt8).device(device);
    active = torch::empty({count}, i32);
    wall_active = torch::empty({count}, i32);
    remaining = torch::empty({count}, u8);
    active_count =
        torch::zeros({count > 0 ? rsc::env::kColdCounterWords : 0}, i32);
  }

  rsc::env::StepScratch view() const {
    if (active.numel() == 0)
      return {};
    return {active.data_ptr<int32_t>(), remaining.data_ptr<uint8_t>(),
            active_count.data_ptr<int32_t>(), wall_active.data_ptr<int32_t>()};
  }
};

struct StepGraphRunner {
  struct Entry {
    int32_t ticks = 0;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
  };

  std::vector<Entry> graphs;
  bool disabled = false;

  ~StepGraphRunner() { release(); }

  void release() {
    for (Entry &entry : graphs) {
      if (entry.exec != nullptr) {
        cudaGraphExecDestroy(entry.exec);
        entry.exec = nullptr;
      }
      if (entry.graph != nullptr) {
        cudaGraphDestroy(entry.graph);
        entry.graph = nullptr;
      }
    }
    graphs.clear();
  }

  cudaGraphExec_t find(int32_t ticks) const {
    for (const Entry &entry : graphs) {
      if (entry.ticks == ticks)
        return entry.exec;
    }
    return nullptr;
  }

  template <class Fn> bool capture(int32_t ticks, Fn &&launch_fn, Entry &out) {
    cudaStream_t cap_stream = nullptr;
    if (cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking) !=
        cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    if (cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal) !=
        cudaSuccess) {
      cudaGetLastError();
      cudaStreamDestroy(cap_stream);
      return false;
    }
    const cudaError_t err = launch_fn(ticks, cap_stream);
    cudaGraph_t graph = nullptr;
    const cudaError_t end_err = cudaStreamEndCapture(cap_stream, &graph);
    cudaStreamDestroy(cap_stream);
    if (err != cudaSuccess || end_err != cudaSuccess || graph == nullptr) {
      if (graph != nullptr)
        cudaGraphDestroy(graph);
      cudaGetLastError();
      return false;
    }
    cudaGraphExec_t exec = nullptr;
    if (cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess ||
        exec == nullptr) {
      if (exec != nullptr)
        cudaGraphExecDestroy(exec);
      cudaGraphDestroy(graph);
      cudaGetLastError();
      return false;
    }
    out.ticks = ticks;
    out.graph = graph;
    out.exec = exec;
    return true;
  }

  template <class Fn>
  cudaError_t run(int64_t ticks, cudaStream_t stream, Fn &&launch_fn) {
    cudaGraphExec_t exec = nullptr;
    const int32_t tick_arg = static_cast<int32_t>(ticks);
    if (!disabled && ticks >= 0 && ticks <= INT32_MAX) {
      exec = find(tick_arg);
      if (exec == nullptr) {
        Entry entry;
        if (capture(tick_arg, launch_fn, entry)) {
          graphs.push_back(entry);
          exec = entry.exec;
        } else {
          disabled = true;
        }
      }
    }
    return exec != nullptr ? cudaGraphLaunch(exec, stream)
                           : launch_fn(tick_arg, stream);
  }
};

class Stepper {
public:
  Stepper(const std::string &soccar_dir, int64_t count, int64_t device_index)
      : count_(count),
        device_(torch::kCUDA, static_cast<c10::DeviceIndex>(device_index)) {
    geom_.init(soccar_dir, device_);
    const auto f32 =
        torch::TensorOptions().dtype(torch::kFloat32).device(device_);
    const auto i32 =
        torch::TensorOptions().dtype(torch::kInt32).device(device_);
    state_ =
        torch::zeros({static_cast<int64_t>(rsc::env::kArenaWords), count}, i32);
    scratch_.init(count, device_);
    controls_ = torch::empty({count, rsc::env::kControlWidth}, f32);
    out_ = torch::zeros({count, rsc::env::kExportWidth}, f32);
  }

  Stepper(const Stepper &) = delete;
  Stepper &operator=(const Stepper &) = delete;

  void reset(const torch::Tensor &ball_pos, const torch::Tensor &car_pos,
             const torch::Tensor &car_yaw) {
    TORCH_CHECK(ball_pos.sizes() == torch::IntArrayRef({count_, 3}),
                "ball_pos must be [N,3]");
    TORCH_CHECK(car_pos.sizes() == torch::IntArrayRef({count_, 3}),
                "car_pos must be [N,3]");
    TORCH_CHECK(car_yaw.sizes() == torch::IntArrayRef({count_}),
                "car_yaw must be [N]");
    const torch::Tensor bp = ball_pos.to(torch::kFloat32).cpu().contiguous();
    const torch::Tensor cp = car_pos.to(torch::kFloat32).cpu().contiguous();
    const torch::Tensor cy = car_yaw.to(torch::kFloat32).cpu().contiguous();
    torch::Tensor host_soa = torch::empty(
        {static_cast<int64_t>(rsc::env::kArenaWords), count_}, torch::kInt32);
    int32_t *dst = host_soa.data_ptr<int32_t>();
    for (int64_t i = 0; i < count_; ++i) {
      const float *b = bp.data_ptr<float>() + i * 3;
      const float *c = cp.data_ptr<float>() + i * 3;
      const float yaw = cy.data_ptr<float>()[i];
      rsc::env::Arena a;
      a.ball = rsc::ball::from_uu({b[0], b[1], b[2]}, {}, {});
      a.car.pos = rsc::Vec3{c[0], c[1], c[2]} * rsc::kUuToBt;
      a.car.basis = {{std::cos(yaw), std::sin(yaw), 0.f},
                     {-std::sin(yaw), std::cos(yaw), 0.f},
                     {0.f, 0.f, 1.f}};
      int32_t src[rsc::env::kArenaWords];
      std::memcpy(src, &a, sizeof(a));
      for (int32_t w = 0; w < rsc::env::kArenaWords; ++w) {
        dst[static_cast<int64_t>(w) * count_ + i] = src[w];
      }
    }
    state_.copy_(host_soa);
  }

  void step(const torch::Tensor &controls, int64_t ticks) {
    TORCH_CHECK(controls.is_cuda() && controls.is_contiguous() &&
                    controls.scalar_type() == torch::kFloat32 &&
                    controls.sizes() ==
                        torch::IntArrayRef({count_, rsc::env::kControlWidth}),
                "controls must be a contiguous cuda float32 [N,8] tensor");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaError_t err = cudaSuccess;
    const size_t copy_bytes = static_cast<size_t>(count_) *
                              static_cast<size_t>(rsc::env::kControlWidth) *
                              sizeof(float);
    if (copy_bytes > 0) {
      err = cudaMemcpyAsync(controls_.data_ptr<float>(),
                            controls.data_ptr<float>(), copy_bytes,
                            cudaMemcpyDeviceToDevice, stream);
    }
    if (err == cudaSuccess) {
      err = graphs_.run(ticks, stream, [&](int32_t t, cudaStream_t s) {
        return rsc::env::launch_step_1v0(
            state_view(), controls_.data_ptr<float>(), geom_.shared,
            scratch_.view(), static_cast<int32_t>(count_), t, s);
      });
    }
    if (err != cudaSuccess)
      cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess,
                "step launch failed: ", cudaGetErrorString(err));
  }

  torch::Tensor state() {
    const cudaError_t err = rsc::env::launch_export_1v0(
        state_view(), out_.data_ptr<float>(), static_cast<int32_t>(count_),
        at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(err == cudaSuccess,
                "export launch failed: ", cudaGetErrorString(err));
    return out_.clone();
  }

private:
  rsc::env::ArenaSoa state_view() const {
    return {reinterpret_cast<uint32_t *>(state_.data_ptr<int32_t>()),
            static_cast<int32_t>(count_)};
  }

  int64_t count_;
  torch::Device device_;
  GeometryBuffers geom_;
  torch::Tensor state_, controls_, out_;
  CompactionBuffers scratch_;
  StepGraphRunner graphs_;
};

class Stepper1v1 {
public:
  Stepper1v1(const std::string &soccar_dir, int64_t count, int64_t device_index,
             int64_t seed, int64_t num_blue = 1, int64_t num_orange = 1,
             py::object modes = py::none())
      : count_(count), seed_(static_cast<uint32_t>(seed)),
        mixed_(!modes.is_none()),
        num_blue_(mixed_ ? kMixedTeamCap : static_cast<int32_t>(num_blue)),
        num_orange_(mixed_ ? kMixedTeamCap : static_cast<int32_t>(num_orange)),
        num_cars_(num_blue_ + num_orange_),
        obs_dim_(rsc::env::match_obs_width(num_cars_)),
        device_(torch::kCUDA, static_cast<c10::DeviceIndex>(device_index)) {
    TORCH_CHECK(num_blue >= 0 && num_orange >= 0 && num_cars_ >= 1 &&
                    num_cars_ <= rsc::env::kMaxMatchCars,
                "num_blue + num_orange must be in [1, 6]");
    geom_.init(soccar_dir, device_);
    if (mixed_)
      set_modes(modes.cast<torch::Tensor>());
    const auto f32 =
        torch::TensorOptions().dtype(torch::kFloat32).device(device_);
    const auto i32 =
        torch::TensorOptions().dtype(torch::kInt32).device(device_);
    const auto i64 =
        torch::TensorOptions().dtype(torch::kInt64).device(device_);
    const int64_t words =
        static_cast<int64_t>(rsc::env::match_state_words(num_cars_));
    state_ = torch::empty({words, count}, i32);
    scratch_.init(count, device_);
    controls_ = torch::empty({count, num_cars_, rsc::env::kControlWidth}, f32);
    ball_ = torch::zeros({count, rsc::env::kExport1v1BallWidth}, f32);
    cars_ = torch::zeros({count, num_cars_, rsc::env::kExport1v1CarWidth}, f32);
    car_flags_ = torch::zeros({count, num_cars_}, i32);
    pads_ = torch::zeros({count, rsc::pads::kNumPads}, f32);
    events_ =
        torch::zeros({count, rsc::env::match_event_width(num_cars_)}, i32);
    obs_ = torch::zeros({count, obs_dim_}, f32);
    obs_f16_ = torch::zeros(
        {count, obs_dim_},
        torch::TensorOptions().dtype(torch::kFloat16).device(device_));
    stats_ = torch::zeros({rsc::env::kNumDeviceStats}, i64);
    reset(py::none(), py::none());
  }

  Stepper1v1(const Stepper1v1 &) = delete;
  Stepper1v1 &operator=(const Stepper1v1 &) = delete;

  int32_t num_blue() const { return num_blue_; }
  int32_t num_orange() const { return num_orange_; }
  int32_t num_cars() const { return num_cars_; }
  int32_t obs_dim() const { return obs_dim_; }
  bool mixed() const { return mixed_; }

  py::object modes() const {
    if (!mixed_)
      return py::none();
    return py::cast(torch::bitwise_and(env_modes_, 0xFF).to(torch::kInt64));
  }

  void set_modes(const torch::Tensor &team_sizes) {
    TORCH_CHECK(mixed_, "set_modes requires a stepper built with modes=");
    TORCH_CHECK(team_sizes.dim() == 1 && team_sizes.numel() == count_ &&
                    !team_sizes.is_floating_point(),
                "modes must be an integer tensor [N] of team sizes");
    const torch::Tensor t = team_sizes.to(device_, torch::kInt32);
    TORCH_CHECK(
        torch::logical_and(t >= 1, t <= kMixedTeamCap).all().item<bool>(),
        "modes entries must be team sizes in [1, 3]");
    const torch::Tensor cars = t * 2;
    const torch::Tensor bucket =
        (cars > 2).to(torch::kInt32) + (cars > 4).to(torch::kInt32);
    env_modes_ = (t + t * 256 + cars * 65536 + bucket * 16777216).contiguous();
  }

  void reset(py::object mask_obj, py::object seed_obj) {
    const uint8_t *mask_ptr = nullptr;
    torch::Tensor mask_u8;
    if (!mask_obj.is_none()) {
      mask_u8 = mask_obj.cast<torch::Tensor>();
      TORCH_CHECK(mask_u8.is_cuda() && mask_u8.numel() == count_,
                  "mask must be a CUDA tensor with N elements");
      mask_u8 = mask_u8.to(torch::kUInt8).contiguous();
      mask_ptr = mask_u8.data_ptr<uint8_t>();
    }
    const uint32_t use_seed =
        seed_obj.is_none() ? ++seed_ : seed_obj.cast<uint32_t>();
    const uint32_t *modes_ptr =
        mixed_
            ? reinterpret_cast<const uint32_t *>(env_modes_.data_ptr<int32_t>())
            : nullptr;
    const cudaError_t err = rsc::env::launch_reset_match(
        state_view(), mask_ptr, modes_ptr, use_seed, num_blue_, num_cars_,
        static_cast<int32_t>(count_), at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(err == cudaSuccess,
                "reset_match failed: ", cudaGetErrorString(err));
  }

  void set_state(const torch::Tensor &ball, const torch::Tensor &cars,
                 py::object flags_obj, py::object pads_obj,
                 py::object mask_obj) {
    TORCH_CHECK(
        ball.is_cuda() && ball.is_contiguous() &&
            ball.scalar_type() == torch::kFloat32 &&
            ball.sizes() ==
                torch::IntArrayRef({count_, rsc::env::kExport1v1BallWidth}),
        "ball must be cuda float32 [N,9]");
    TORCH_CHECK(cars.is_cuda() && cars.is_contiguous() &&
                    cars.scalar_type() == torch::kFloat32 &&
                    cars.sizes() ==
                        torch::IntArrayRef(
                            {count_, num_cars_, rsc::env::kExport1v1CarWidth}),
                "cars must be cuda float32 [N,C,20]");
    const int32_t *flags_ptr = nullptr;
    torch::Tensor flags_t;
    if (!flags_obj.is_none()) {
      flags_t = flags_obj.cast<torch::Tensor>();
      TORCH_CHECK(flags_t.is_cuda() && flags_t.is_contiguous() &&
                      flags_t.scalar_type() == torch::kInt32 &&
                      flags_t.sizes() ==
                          torch::IntArrayRef({count_, num_cars_}),
                  "car_flags must be cuda int32 [N,C]");
      flags_ptr = flags_t.data_ptr<int32_t>();
    }
    const float *pads_ptr = nullptr;
    torch::Tensor pads_t;
    if (!pads_obj.is_none()) {
      pads_t = pads_obj.cast<torch::Tensor>();
      TORCH_CHECK(pads_t.is_cuda() && pads_t.is_contiguous() &&
                      pads_t.scalar_type() == torch::kFloat32 &&
                      pads_t.sizes() ==
                          torch::IntArrayRef({count_, rsc::pads::kNumPads}),
                  "pads must be cuda float32 [N,34]");
      pads_ptr = pads_t.data_ptr<float>();
    }
    const uint8_t *mask_ptr = nullptr;
    torch::Tensor mask_u8;
    if (!mask_obj.is_none()) {
      mask_u8 = mask_obj.cast<torch::Tensor>().to(torch::kUInt8).contiguous();
      TORCH_CHECK(mask_u8.is_cuda() && mask_u8.numel() == count_,
                  "mask must be CUDA with N elements");
      mask_ptr = mask_u8.data_ptr<uint8_t>();
    }
    const cudaError_t err = rsc::env::launch_set_state_match(
        state_view(), ball.data_ptr<float>(), cars.data_ptr<float>(), flags_ptr,
        pads_ptr, mask_ptr, num_cars_, static_cast<int32_t>(count_),
        at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(err == cudaSuccess,
                "set_state failed: ", cudaGetErrorString(err));
  }

  void step(const torch::Tensor &controls, int64_t ticks) {
    step_impl(controls, ticks, nullptr, nullptr, graphs_);
  }

  torch::Tensor step_obs(const torch::Tensor &controls, int64_t ticks,
                         bool copy, bool half) {
    if (half) {
      auto *ptr = reinterpret_cast<uint16_t *>(obs_f16_.data_ptr<at::Half>());
      step_impl(controls, ticks, nullptr, ptr, obs_f16_graphs_);
      return copy ? obs_f16_.clone() : obs_f16_;
    }
    step_impl(controls, ticks, obs_.data_ptr<float>(), nullptr, obs_graphs_);
    return copy ? obs_.clone() : obs_;
  }

  py::dict state(bool copy) {
    const cudaError_t err = rsc::env::launch_export_match(
        state_view(), num_cars_, ball_.data_ptr<float>(),
        cars_.data_ptr<float>(), car_flags_.data_ptr<int32_t>(),
        pads_.data_ptr<float>(), events_.data_ptr<int32_t>(),
        static_cast<int32_t>(count_), at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(err == cudaSuccess,
                "export_match failed: ", cudaGetErrorString(err));
    py::dict d;
    d["ball"] = copy ? ball_.clone() : ball_;
    d["cars"] = copy ? cars_.clone() : cars_;
    d["car_flags"] = copy ? car_flags_.clone() : car_flags_;
    d["pads"] = copy ? pads_.clone() : pads_;
    d["events"] = copy ? events_.clone() : events_;
    return d;
  }

  torch::Tensor export_obs(bool copy) {
    const cudaError_t err = rsc::env::launch_export_obs(
        state_view(), num_cars_, obs_.data_ptr<float>(),
        static_cast<int32_t>(count_), at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(err == cudaSuccess,
                "export_obs failed: ", cudaGetErrorString(err));
    return copy ? obs_.clone() : obs_;
  }

  py::dict pop_stats() {
    torch::Tensor cpu = stats_.cpu();
    stats_.zero_();
    const int64_t *s = cpu.data_ptr<int64_t>();
    py::dict d;
    d["steps"] = steps_;
    d["physics_ticks"] = physics_ticks_;
    d["goals_blue"] = s[rsc::env::kStatGoalsBlue];
    d["goals_orange"] = s[rsc::env::kStatGoalsOrange];
    d["touches_blue"] = s[rsc::env::kStatTouchesBlue];
    d["touches_orange"] = s[rsc::env::kStatTouchesOrange];
    d["bumps_blue"] = s[rsc::env::kStatBumpsBlue];
    d["bumps_orange"] = s[rsc::env::kStatBumpsOrange];
    d["demos_blue"] = s[rsc::env::kStatDemosBlue];
    d["demos_orange"] = s[rsc::env::kStatDemosOrange];
    d["pickups_blue"] = s[rsc::env::kStatPickupsBlue];
    d["pickups_orange"] = s[rsc::env::kStatPickupsOrange];
    steps_ = 0;
    physics_ticks_ = 0;
    return d;
  }

private:
  void step_impl(const torch::Tensor &controls, int64_t ticks, float *obs_out,
                 uint16_t *obs_out_f16, StepGraphRunner &runner) {
    const bool ok_shape =
        controls.sizes() ==
            torch::IntArrayRef({count_, num_cars_, rsc::env::kControlWidth}) ||
        controls.sizes() ==
            torch::IntArrayRef({count_ * num_cars_, rsc::env::kControlWidth});
    TORCH_CHECK(controls.is_cuda() && controls.is_contiguous() &&
                    controls.scalar_type() == torch::kFloat32 && ok_shape,
                "controls must be cuda float32 [N,C,8] or [C*N,8]");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaError_t err = cudaSuccess;
    const size_t copy_bytes =
        static_cast<size_t>(count_) * static_cast<size_t>(num_cars_) *
        static_cast<size_t>(rsc::env::kControlWidth) * sizeof(float);
    if (copy_bytes > 0) {
      err = cudaMemcpyAsync(controls_.data_ptr<float>(),
                            controls.data_ptr<float>(), copy_bytes,
                            cudaMemcpyDeviceToDevice, stream);
    }
    if (err == cudaSuccess) {
      err = runner.run(ticks, stream, [&](int32_t t, cudaStream_t s) {
        return rsc::env::launch_step_match(
            state_view(), controls_.data_ptr<float>(), geom_.shared,
            stats_ptr(), scratch_.view(), num_cars_,
            static_cast<int32_t>(count_), t, s, obs_out, obs_out_f16);
      });
    }
    if (err != cudaSuccess)
      cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess,
                "step_match failed: ", cudaGetErrorString(err));
    ++steps_;
    physics_ticks_ += count_ * ticks;
  }

  rsc::env::SoaBuffer state_view() {
    return {reinterpret_cast<uint32_t *>(state_.data_ptr<int32_t>()),
            static_cast<int32_t>(count_)};
  }

  unsigned long long *stats_ptr() {
    return reinterpret_cast<unsigned long long *>(stats_.data_ptr<int64_t>());
  }

  static constexpr int32_t kMixedTeamCap = 3;

  int64_t count_;
  uint32_t seed_;
  bool mixed_;
  int32_t num_blue_;
  int32_t num_orange_;
  int32_t num_cars_;
  int32_t obs_dim_;
  int64_t steps_ = 0;
  int64_t physics_ticks_ = 0;
  torch::Device device_;
  GeometryBuffers geom_;
  torch::Tensor state_, controls_;
  torch::Tensor ball_, cars_, car_flags_, pads_, events_, obs_, obs_f16_,
      stats_;
  torch::Tensor env_modes_;
  CompactionBuffers scratch_;
  StepGraphRunner graphs_;
  StepGraphRunner obs_graphs_;
  StepGraphRunner obs_f16_graphs_;
};

} // namespace

PYBIND11_MODULE(rocketsim_cuda_ext, m) {
  m.def(
      "set_warp_cold_max_count",
      [](int32_t count) {
        TORCH_CHECK(count >= 0, "warp cold max count must be >= 0");
        rsc::env::warp_cold_max_count() = count;
      },
      py::arg("count"));
  m.def("get_warp_cold_max_count",
        []() { return rsc::env::warp_cold_max_count(); });
  m.def(
      "set_obs_staged", [](bool staged) { rsc::env::obs_staged() = staged; },
      py::arg("staged"));
  m.def("get_obs_staged", []() { return rsc::env::obs_staged(); });
  py::class_<Stepper>(m, "Stepper")
      .def(py::init<const std::string &, int64_t, int64_t>(),
           py::arg("soccar_dir"), py::arg("num_envs"), py::arg("device") = 0)
      .def("reset", &Stepper::reset)
      .def("step", &Stepper::step, py::arg("controls"), py::arg("ticks") = 8)
      .def("state", &Stepper::state);

  py::class_<Stepper1v1>(m, "Stepper1v1")
      .def(py::init<const std::string &, int64_t, int64_t, int64_t, int64_t,
                    int64_t, py::object>(),
           py::arg("soccar_dir"), py::arg("num_envs"), py::arg("device") = 0,
           py::arg("seed") = 1, py::arg("num_blue") = 1,
           py::arg("num_orange") = 1, py::arg("modes") = py::none())
      .def_property_readonly("mixed", &Stepper1v1::mixed)
      .def_property_readonly("modes", &Stepper1v1::modes)
      .def("set_modes", &Stepper1v1::set_modes, py::arg("modes"))
      .def_property_readonly("num_blue", &Stepper1v1::num_blue)
      .def_property_readonly("num_orange", &Stepper1v1::num_orange)
      .def_property_readonly("num_cars", &Stepper1v1::num_cars)
      .def_property_readonly("obs_dim", &Stepper1v1::obs_dim)
      .def("reset", &Stepper1v1::reset, py::arg("mask") = py::none(),
           py::arg("seed") = py::none())
      .def("set_state", &Stepper1v1::set_state, py::arg("ball"),
           py::arg("cars"), py::arg("car_flags") = py::none(),
           py::arg("pads") = py::none(), py::arg("mask") = py::none())
      .def("step", &Stepper1v1::step, py::arg("controls"), py::arg("ticks") = 8)
      .def("step_obs", &Stepper1v1::step_obs, py::arg("controls"),
           py::arg("ticks") = 8, py::arg("copy") = false,
           py::arg("half") = false)
      .def("state", &Stepper1v1::state, py::arg("copy") = true)
      .def("export_obs", &Stepper1v1::export_obs, py::arg("copy") = true)
      .def("pop_stats", &Stepper1v1::pop_stats);

  m.attr("MatchStepper") = m.attr("Stepper1v1");
  rsc::rl::register_rl(m);
}
