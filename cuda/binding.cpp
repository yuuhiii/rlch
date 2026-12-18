#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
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
torch::Tensor upload(const std::vector<T>& values, const torch::Device& device) {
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

class Stepper {
 public:
  Stepper(const std::string& soccar_dir, int64_t count, int64_t device_index)
      : count_(count),
        device_(torch::kCUDA, static_cast<c10::DeviceIndex>(device_index)) {
    auto meshes = rsc::load_arena_meshes(soccar_dir);
    TORCH_CHECK(meshes.has_value(), "failed to load arena meshes from ",
                soccar_dir);
    const rsc::ArenaGeom geom = rsc::build_arena_geom(*meshes);
    const rsc::Broadphase broadphase = rsc::build_broadphase(*meshes);
    upload_geometry(geom, broadphase);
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
        controls.data_ptr<float>(), shared_, static_cast<int32_t>(count_),
        static_cast<int32_t>(ticks), at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(err == cudaSuccess, "step launch failed: ",
                cudaGetErrorString(err));
  }

  torch::Tensor state() {
    const cudaError_t err = rsc::env::launch_export(
        reinterpret_cast<const rsc::env::Arena*>(arenas_.data_ptr()),
        out_.data_ptr<float>(), static_cast<int32_t>(count_),
        at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(err == cudaSuccess, "export launch failed: ",
                cudaGetErrorString(err));
    return out_.clone();
  }

 private:
  void upload_geometry(const rsc::ArenaGeom& geom,
                       const rsc::Broadphase& broadphase) {
    tris_ = upload(geom.tris, device_);
    edges_ = upload(geom.edges, device_);
    tri_local_ = upload(geom.tri_local, device_);
    leaves_ = upload(geom.leaves, device_);
    subtrees_ = upload(geom.subtrees, device_);
    meshes_ = upload(geom.meshes, device_);
    cell_mask_ = upload(broadphase.cell_mask, device_);
    static_lo_ = upload(broadphase.static_lo, device_);
    static_hi_ = upload(broadphase.static_hi, device_);
    perm_ = upload(broadphase.quicksort_perm, device_);
    layout_ = upload(std::vector<rsc::pads::PadLayout>{rsc::pads::make_pad_layout()},
                     device_);
    rsc::ArenaView& v = shared_.arena;
    v.tris = device_ptr<rsc::Tri>(tris_);
    v.edges = device_ptr<rsc::EdgeInfo>(edges_);
    v.tri_local = device_ptr<int32_t>(tri_local_);
    v.leaves = device_ptr<rsc::QBox>(leaves_);
    v.subtrees = device_ptr<rsc::SubtreeRange>(subtrees_);
    v.meshes = device_ptr<rsc::MeshQuant>(meshes_);
    v.num_meshes = static_cast<int32_t>(geom.meshes.size());
    v.flat = geom.flat;
    shared_.bp = broadphase.params;
    shared_.bp.cell_mask = device_ptr<uint32_t>(cell_mask_);
    shared_.bp.static_lo = device_ptr<rsc::Vec3>(static_lo_);
    shared_.bp.static_hi = device_ptr<rsc::Vec3>(static_hi_);
    shared_.bp.quicksort_perm = device_ptr<uint8_t>(perm_);
    shared_.layout = device_ptr<rsc::pads::PadLayout>(layout_);
  }

  int64_t count_;
  torch::Device device_;
  rsc::env::Shared shared_;
  torch::Tensor tris_, edges_, tri_local_, leaves_, subtrees_, meshes_;
  torch::Tensor cell_mask_, static_lo_, static_hi_, perm_, layout_;
  torch::Tensor arenas_, out_;
};

}  // namespace

PYBIND11_MODULE(rocketsim_cuda_ext, m) {
  py::class_<Stepper>(m, "Stepper")
      .def(py::init<const std::string&, int64_t, int64_t>(),
           py::arg("soccar_dir"), py::arg("num_envs"), py::arg("device") = 0)
      .def("reset", &Stepper::reset)
      .def("step", &Stepper::step, py::arg("controls"), py::arg("ticks") = 8)
      .def("state", &Stepper::state);
}
