#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <vector>

#include "rsc/vec3.h"

namespace rsc {

enum class CmfError {
  kOpenFailed,
  kBadHeader,
  kTruncated,
  kBadIndex,
  kNoMeshes,
};

struct TriMesh {
  std::vector<std::array<int32_t, 3>> tris;
  std::vector<Vec3> verts;
};

std::expected<TriMesh, CmfError> load_cmf(const std::filesystem::path& path);

std::expected<std::vector<TriMesh>, CmfError> load_arena_meshes(
    const std::filesystem::path& soccar_dir);

TriMesh merge_meshes(const std::vector<TriMesh>& meshes);

}  // namespace rsc
