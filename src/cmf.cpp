#include "rsc/cmf.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

namespace rsc {
namespace {

constexpr int32_t kMaxCount = 1000 * 1000;

std::expected<std::vector<char>, CmfError> read_all(
    const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) return std::unexpected(CmfError::kOpenFailed);
  return std::vector<char>(std::istreambuf_iterator<char>(file),
                           std::istreambuf_iterator<char>());
}

}  // namespace

std::expected<TriMesh, CmfError> load_cmf(const std::filesystem::path& path) {
  auto bytes = read_all(path);
  if (!bytes) return std::unexpected(bytes.error());
  if (bytes->size() < 8) return std::unexpected(CmfError::kBadHeader);

  int32_t num_tris = 0;
  int32_t num_verts = 0;
  std::memcpy(&num_tris, bytes->data(), 4);
  std::memcpy(&num_verts, bytes->data() + 4, 4);
  if (num_tris <= 0 || num_verts <= 0 || num_tris > kMaxCount ||
      num_verts > kMaxCount) {
    return std::unexpected(CmfError::kBadHeader);
  }

  const size_t tri_bytes = static_cast<size_t>(num_tris) * 12;
  const size_t vert_bytes = static_cast<size_t>(num_verts) * 12;
  if (bytes->size() < 8 + tri_bytes + vert_bytes) {
    return std::unexpected(CmfError::kTruncated);
  }

  TriMesh mesh;
  mesh.tris.resize(num_tris);
  mesh.verts.resize(num_verts);
  std::memcpy(mesh.tris.data(), bytes->data() + 8, tri_bytes);
  std::memcpy(mesh.verts.data(), bytes->data() + 8 + tri_bytes, vert_bytes);

  for (const auto& tri : mesh.tris) {
    for (int32_t index : tri) {
      if (index < 0 || index >= num_verts) {
        return std::unexpected(CmfError::kBadIndex);
      }
    }
  }
  return mesh;
}

std::expected<std::vector<TriMesh>, CmfError> load_arena_meshes(
    const std::filesystem::path& soccar_dir) {
  std::vector<std::filesystem::path> paths;
  std::error_code ec;
  for (const auto& entry :
       std::filesystem::directory_iterator(soccar_dir, ec)) {
    if (entry.path().extension() == ".cmf") paths.push_back(entry.path());
  }
  if (ec) return std::unexpected(CmfError::kOpenFailed);
  std::sort(paths.begin(), paths.end());
  if (paths.empty()) return std::unexpected(CmfError::kNoMeshes);

  std::vector<TriMesh> meshes;
  for (const auto& path : paths) {
    auto mesh = load_cmf(path);
    if (!mesh) return std::unexpected(mesh.error());
    meshes.push_back(std::move(*mesh));
  }
  return meshes;
}

TriMesh merge_meshes(const std::vector<TriMesh>& meshes) {
  TriMesh merged;
  for (const auto& part : meshes) {
    const auto base = static_cast<int32_t>(merged.verts.size());
    for (auto tri : part.tris) {
      merged.tris.push_back({tri[0] + base, tri[1] + base, tri[2] + base});
    }
    merged.verts.insert(merged.verts.end(), part.verts.begin(),
                        part.verts.end());
  }
  return merged;
}

}  // namespace rsc
