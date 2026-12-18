#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "rsc/bullet_order.h"
#include "rsc/cmf.h"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: test_bullet_order <soccar dir> <dump>\n");
    return 2;
  }
  auto meshes = rsc::load_arena_meshes(argv[1]);
  if (!meshes) return 1;
  std::ifstream dump(argv[2]);
  std::string line;
  size_t m = 0;
  int bad_meshes = 0;
  while (std::getline(dump, line) && m < meshes->size()) {
    std::istringstream in(line);
    size_t n = 0;
    in >> n;
    std::vector<int32_t> want(n);
    for (auto& v : want) in >> v;
    const auto got = rsc::bullet_leaf_order((*meshes)[m]);
    if (got != want) {
      ++bad_meshes;
      std::printf("mesh %zu: order mismatch (%zu tris)\n", m, n);
    }
    ++m;
  }
  std::printf("checked %zu meshes, %d mismatched\n", m, bad_meshes);
  return (bad_meshes == 0 && m == meshes->size()) ? 0 : 1;
}
