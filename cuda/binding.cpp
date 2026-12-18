#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "env_kernel.h"
#include "rsc/arena_geom.h"
#include "rsc/boost_pads.h"
#include "rsc/broadphase.h"
#include "rsc/cmf.h"

namespace {

template <class T>
torch::Tensor upload(const std::vector<T>& values,
                     const torch::Device& device) {
  const int64_t bytes = std::max<int64_t>(sizeof(T) * values.size(), 1);
  torch::Tensor host = torch::zeros({bytes}, torch::kUInt8);
  if (!values.empty()) {
    std::memcpy(host.data_ptr(), values.data(), sizeof(T) * values.size());
  }
  return host.to(device);
}

template <class T>
const T* device_ptr(const torch::Tensor& tensor) {
  return reinterpret_cast<const T*>(tensor.data_ptr());
}

struct GeometryBuffers {
  rsc::env::Shared shared;
  torch::Tensor tris, edges, tri_local, leaves, subtrees, meshes;
  torch::Tensor cell_mask, static_lo, static_hi, perm, layout;

  void init(const std::string& soccar_dir, const torch::Device& device) {
    auto meshes_cpu = rsc::load_arena_meshes(soccar_dir);
    TORCH_CHECK(meshes_cpu.has_value(), "failed to load arena meshes from ",
                soccar_dir);
    const rsc::ArenaGeom geom = rsc::build_arena_geom(*meshes_cpu);
    const rsc::Broadphase bp = rsc::build_broadphase(*meshes_cpu);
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
    rsc::ArenaView& v = shared.arena;
    v.tris = device_ptr<rsc::Tri>(tris);
    v.edges = device_ptr<rsc::EdgeInfo>(edges);
    v.tri_local = device_ptr<int32_t>(tri_local);
    v.leaves = device_ptr<rsc::QBox>(leaves);
    v.subtrees = device_ptr<rsc::SubtreeRange>(subtrees);
    v.meshes = device_ptr<rsc::MeshQuant>(meshes);
    v.num_meshes = static_cast<int32_t>(geom.meshes.size());
    v.flat = geom.flat;
    shared.bp = bp.params;
    shared.bp.cell_mask = device_ptr<uint32_t>(cell_mask);
    shared.bp.static_lo = device_ptr<rsc::Vec3>(static_lo);
    shared.bp.static_hi = device_ptr<rsc::Vec3>(static_hi);
    shared.bp.quicksort_perm = device_ptr<uint8_t>(perm);
    shared.layout = device_ptr<rsc::pads::PadLayout>(layout);
  }
};

class Stepper {
 public:
  Stepper(const std::string& soccar_dir, int64_t count, int64_t device_index)
      : count_(count),
        device_(torch::kCUDA, static_cast<c10::DeviceIndex>(device_index)) {
    geom_.init(soccar_dir, device_);
    arenas_ = upload(std::vector<rsc::env::Arena>(static_cast<size_t>(count)),
                     device_);
    out_ = torch::zeros(
        {count, rsc::env::kExportWidth},
        torch::TensorOptions().dtype(torch::kFloat32).device(device_));
  }

  void reset(const torch::Tensor& ball_pos, const torch::Tensor& car_pos,
             const torch::Tensor& car_yaw) {
    TORCH_CHECK(ball_pos.sizes() == torch::IntArrayRef({count_, 3}),
                "ball_pos must be [N,3]");
    TORCH_CHECK(car_pos.sizes() == torch::IntArrayRef({count_, 3}),
                "car_pos must be [N,3]");
    TORCH_CHECK(car_yaw.sizes() == torch::IntArrayRef({count_}),
                "car_yaw must be [N]");
    const torch::Tensor bp = ball_pos.to(torch::kFloat32).cpu().contiguous();
    const torch::Tensor cp = car_pos.to(torch::kFloat32).cpu().contiguous();
    const torch::Tensor cy = car_yaw.to(torch::kFloat32).cpu().contiguous();
    std::vector<rsc::env::Arena> host(static_cast<size_t>(count_));
    for (int64_t i = 0; i < count_; ++i) {
      const float* b = bp.data_ptr<float>() + i * 3;
      const float* c = cp.data_ptr<float>() + i * 3;
      const float yaw = cy.data_ptr<float>()[i];
      rsc::env::Arena& a = host[static_cast<size_t>(i)];
      a.ball = rsc::ball::from_uu({b[0], b[1], b[2]}, {}, {});
      a.car.pos = rsc::Vec3{c[0], c[1], c[2]} * rsc::kUuToBt;
      a.car.basis = {{std::cos(yaw), std::sin(yaw), 0.f},
                     {-std::sin(yaw), std::cos(yaw), 0.f},
                     {0.f, 0.f, 1.f}};
    }
    arenas_ = upload(host, device_);
  }

  void step(const torch::Tensor& controls, int64_t ticks) {
    TORCH_CHECK(controls.is_cuda() && controls.is_contiguous() &&
                    controls.scalar_type() == torch::kFloat32 &&
                    controls.sizes() ==
                        torch::IntArrayRef({count_, rsc::env::kControlWidth}),
                "controls must be a contiguous cuda float32 [N,8] tensor");
    const cudaError_t err = rsc::env::launch_step(
        reinterpret_cast<rsc::env::Arena*>(arenas_.data_ptr()),
        controls.data_ptr<float>(), geom_.shared, static_cast<int32_t>(count_),
        static_cast<int32_t>(ticks), at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(err == cudaSuccess,
                "step launch failed: ", cudaGetErrorString(err));
  }

  torch::Tensor state() {
    const cudaError_t err = rsc::env::launch_export(
        reinterpret_cast<const rsc::env::Arena*>(arenas_.data_ptr()),
        out_.data_ptr<float>(), static_cast<int32_t>(count_),
        at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(err == cudaSuccess,
                "export launch failed: ", cudaGetErrorString(err));
    return out_.clone();
  }

 private:
  int64_t count_;
  torch::Device device_;
  GeometryBuffers geom_;
  torch::Tensor arenas_, out_;
};

class Stepper1v1 {
 public:
  Stepper1v1(const std::string& soccar_dir, int64_t count, int64_t device_index,
             int64_t seed)
      : count_(count),
        seed_(static_cast<uint32_t>(seed)),
        device_(torch::kCUDA, static_cast<c10::DeviceIndex>(device_index)) {
    geom_.init(soccar_dir, device_);
    const auto f32 =
        torch::TensorOptions().dtype(torch::kFloat32).device(device_);
    const auto i32 =
        torch::TensorOptions().dtype(torch::kInt32).device(device_);
    const auto u8 = torch::TensorOptions().dtype(torch::kUInt8).device(device_);
    const auto i64 =
        torch::TensorOptions().dtype(torch::kInt64).device(device_);
    arenas_ = torch::empty(
        {count * static_cast<int64_t>(sizeof(rsc::env::Arena1v1))}, u8);
    ball_ = torch::zeros({count, rsc::env::kExport1v1BallWidth}, f32);
    cars_ = torch::zeros({count, 2, rsc::env::kExport1v1CarWidth}, f32);
    flags_ = torch::zeros({count, 2}, i32);
    pads_ = torch::zeros({count, rsc::pads::kNumPads}, f32);
    events_ = torch::zeros({count, rsc::env::kExport1v1EventWidth}, i32);
    stats_ = torch::zeros({rsc::env::kNumDeviceStats}, i64);
    reset(py::none(), py::none());
  }

  void reset(py::object mask_obj, py::object seed_obj) {
    const uint8_t* mask_ptr = nullptr;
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
    const cudaError_t err = rsc::env::launch_reset_1v1(
        reinterpret_cast<rsc::env::Arena1v1*>(arenas_.data_ptr()), mask_ptr,
        use_seed, static_cast<int32_t>(count_),
        at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(err == cudaSuccess,
                "reset_1v1 failed: ", cudaGetErrorString(err));
  }

  void set_state(const torch::Tensor& ball, const torch::Tensor& cars,
                 py::object flags_obj, py::object pads_obj,
                 py::object mask_obj) {
    TORCH_CHECK(
        ball.is_cuda() && ball.is_contiguous() &&
            ball.scalar_type() == torch::kFloat32 &&
            ball.sizes() ==
                torch::IntArrayRef({count_, rsc::env::kExport1v1BallWidth}),
        "ball must be cuda float32 [N,9]");
    TORCH_CHECK(
        cars.is_cuda() && cars.is_contiguous() &&
            cars.scalar_type() == torch::kFloat32 &&
            cars.sizes() ==
                torch::IntArrayRef({count_, 2, rsc::env::kExport1v1CarWidth}),
        "cars must be cuda float32 [N,2,20]");
    const int32_t* flags_ptr = nullptr;
    torch::Tensor flags_t;
    if (!flags_obj.is_none()) {
      flags_t = flags_obj.cast<torch::Tensor>();
      TORCH_CHECK(flags_t.is_cuda() && flags_t.is_contiguous() &&
                      flags_t.scalar_type() == torch::kInt32 &&
                      flags_t.sizes() == torch::IntArrayRef({count_, 2}),
                  "car_flags must be cuda int32 [N,2]");
      flags_ptr = flags_t.data_ptr<int32_t>();
    }
    const float* pads_ptr = nullptr;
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
    const uint8_t* mask_ptr = nullptr;
    torch::Tensor mask_u8;
    if (!mask_obj.is_none()) {
      mask_u8 = mask_obj.cast<torch::Tensor>().to(torch::kUInt8).contiguous();
      TORCH_CHECK(mask_u8.is_cuda() && mask_u8.numel() == count_,
                  "mask must be CUDA with N elements");
      mask_ptr = mask_u8.data_ptr<uint8_t>();
    }
    const cudaError_t err = rsc::env::launch_set_state_1v1(
        reinterpret_cast<rsc::env::Arena1v1*>(arenas_.data_ptr()),
        ball.data_ptr<float>(), cars.data_ptr<float>(), flags_ptr, pads_ptr,
        mask_ptr, static_cast<int32_t>(count_),
        at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(err == cudaSuccess,
                "set_state failed: ", cudaGetErrorString(err));
  }

  void step(const torch::Tensor& controls, int64_t ticks) {
    const bool ok_shape =
        controls.sizes() ==
            torch::IntArrayRef({count_, 2, rsc::env::kControlWidth}) ||
        controls.sizes() ==
            torch::IntArrayRef({count_ * 2, rsc::env::kControlWidth});
    TORCH_CHECK(controls.is_cuda() && controls.is_contiguous() &&
                    controls.scalar_type() == torch::kFloat32 && ok_shape,
                "controls must be cuda float32 [N,2,8] or [2N,8]");
    const cudaError_t err = rsc::env::launch_step_1v1(
        reinterpret_cast<rsc::env::Arena1v1*>(arenas_.data_ptr()),
        controls.data_ptr<float>(), geom_.shared,
        reinterpret_cast<unsigned long long*>(stats_.data_ptr<int64_t>()),
        static_cast<int32_t>(count_), static_cast<int32_t>(ticks),
        at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(err == cudaSuccess,
                "step_1v1 failed: ", cudaGetErrorString(err));
    ++steps_;
    physics_ticks_ += count_ * ticks;
  }

  py::dict state(bool copy) {
    const cudaError_t err = rsc::env::launch_export_1v1(
        reinterpret_cast<const rsc::env::Arena1v1*>(arenas_.data_ptr()),
        ball_.data_ptr<float>(), cars_.data_ptr<float>(),
        flags_.data_ptr<int32_t>(), pads_.data_ptr<float>(),
        events_.data_ptr<int32_t>(), static_cast<int32_t>(count_),
        at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(err == cudaSuccess,
                "export_1v1 failed: ", cudaGetErrorString(err));
    py::dict d;
    d["ball"] = copy ? ball_.clone() : ball_;
    d["cars"] = copy ? cars_.clone() : cars_;
    d["car_flags"] = copy ? flags_.clone() : flags_;
    d["pads"] = copy ? pads_.clone() : pads_;
    d["events"] = copy ? events_.clone() : events_;
    return d;
  }

  py::dict pop_stats() {
    torch::Tensor cpu = stats_.cpu();
    stats_.zero_();
    const int64_t* s = cpu.data_ptr<int64_t>();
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
  int64_t count_;
  uint32_t seed_;
  int64_t steps_ = 0;
  int64_t physics_ticks_ = 0;
  torch::Device device_;
  GeometryBuffers geom_;
  torch::Tensor arenas_, ball_, cars_, flags_, pads_, events_, stats_;
};

}  // namespace

PYBIND11_MODULE(rocketsim_cuda_ext, m) {
  py::class_<Stepper>(m, "Stepper")
      .def(py::init<const std::string&, int64_t, int64_t>(),
           py::arg("soccar_dir"), py::arg("num_envs"), py::arg("device") = 0)
      .def("reset", &Stepper::reset)
      .def("step", &Stepper::step, py::arg("controls"), py::arg("ticks") = 8)
      .def("state", &Stepper::state);

  py::class_<Stepper1v1>(m, "Stepper1v1")
      .def(py::init<const std::string&, int64_t, int64_t, int64_t>(),
           py::arg("soccar_dir"), py::arg("num_envs"), py::arg("device") = 0,
           py::arg("seed") = 1)
      .def("reset", &Stepper1v1::reset, py::arg("mask") = py::none(),
           py::arg("seed") = py::none())
      .def("set_state", &Stepper1v1::set_state, py::arg("ball"),
           py::arg("cars"), py::arg("car_flags") = py::none(),
           py::arg("pads") = py::none(), py::arg("mask") = py::none())
      .def("step", &Stepper1v1::step, py::arg("controls"), py::arg("ticks") = 8)
      .def("state", &Stepper1v1::state, py::arg("copy") = true)
      .def("pop_stats", &Stepper1v1::pop_stats);
}
