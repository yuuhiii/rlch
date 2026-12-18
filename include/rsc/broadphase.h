#pragma once

#include <cstdint>
#include <vector>

#include "rsc/broadphase_view.h"
#include "rsc/cmf.h"
#include "rsc/hd.h"
#include "rsc/units.h"
#include "rsc/vec3.h"

namespace rsc {

struct Broadphase {
  BroadphaseView params;
  std::vector<uint32_t> cell_mask;
  std::vector<Vec3> static_lo;
  std::vector<Vec3> static_hi;
  std::vector<uint8_t> quicksort_perm;

  BroadphaseView view() const {
    BroadphaseView v = params;
    v.cell_mask = cell_mask.data();
    v.static_lo = static_lo.data();
    v.static_hi = static_hi.data();
    v.quicksort_perm = quicksort_perm.data();
    return v;
  }
};

Broadphase build_broadphase(const std::vector<TriMesh>& meshes);

}  // namespace rsc
