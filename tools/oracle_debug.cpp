#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>

#include "RocketSim.h"

#include "../libsrc/bullet3-3.24/BulletCollision/CollisionDispatch/btCollisionDispatcher.h"
#include "../libsrc/bullet3-3.24/BulletCollision/NarrowPhaseCollision/btPersistentManifold.h"
#include "../libsrc/bullet3-3.24/BulletCollision/CollisionShapes/btBvhTriangleMeshShape.h"
#include "../libsrc/bullet3-3.24/BulletCollision/CollisionShapes/btOptimizedBvh.h"

namespace {

RocketSim::BallState random_state(std::mt19937& rng) {
  std::uniform_real_distribution<float> px(-3800.f, 3800.f);
  std::uniform_real_distribution<float> py(-4800.f, 4800.f);
  std::uniform_real_distribution<float> pz(100.f, 1900.f);
  std::uniform_real_distribution<float> v(-3000.f, 3000.f);
  std::uniform_real_distribution<float> w(-6.f, 6.f);
  RocketSim::BallState s;
  s.pos = {px(rng), py(rng), pz(rng)};
  s.vel = {v(rng), v(rng), v(rng)};
  s.angVel = {w(rng), w(rng), w(rng)};
  return s;
}

void dump_manifolds(RocketSim::Arena* arena) {
  auto* disp = arena->_bulletWorld.getDispatcher();
  for (int m = 0; m < disp->getNumManifolds(); ++m) {
    btPersistentManifold* man = disp->getManifoldByIndexInternal(m);
    if (man->getNumContacts() == 0) continue;
    const auto* other = man->getBody1();
    std::printf("   manifold %d shape=%d obj=%d/%d n=%d\n", m,
                other->getCollisionShape()->getShapeType(),
                man->getBody0()->getWorldArrayIndex(),
                other->getWorldArrayIndex(), man->getNumContacts());
    for (int p = 0; p < man->getNumContacts(); ++p) {
      const btManifoldPoint& cp = man->getContactPoint(p);
      std::printf("     n(%.6f %.6f %.6f) d=%.6f A(%.5f %.5f %.5f) "
                  "B(%.5f %.5f %.5f) tri=%d\n",
                  cp.m_normalWorldOnB.x(), cp.m_normalWorldOnB.y(),
                  cp.m_normalWorldOnB.z(), cp.getDistance(),
                  cp.m_positionWorldOnA.x(), cp.m_positionWorldOnA.y(),
                  cp.m_positionWorldOnA.z(), cp.m_positionWorldOnB.x(),
                  cp.m_positionWorldOnB.y(), cp.m_positionWorldOnB.z(),
                  cp.m_index1);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: oracle_debug <mesh root> <traj> <ticks>\n");
    return 2;
  }
  RocketSim::Init(argv[1], true);
  if (std::string(argv[2]) == "order") {
    RocketSim::Arena* a =
        RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);
    for (auto* shape : a->_worldCollisionBvhShapes) {
      const unsigned char* vb;
      int nv, vs, is, nf;
      const unsigned char* ib;
      shape->getMeshInterface()->getLockedReadOnlyVertexIndexBase(
          &vb, nv, vs, &ib, is, nf);
      auto* bvh = shape->getOptimizedBvh();
      auto& nodes = bvh->getQuantizedNodeArray();
      auto& headers = bvh->getSubtreeInfoArray();
      std::printf("%d", nf);
      for (int h = 0; h < headers.size(); ++h) {
        const int root = headers[h].m_rootNodeIndex;
        for (int i = root; i < root + headers[h].m_subtreeSize; ++i) {
          if (nodes[i].isLeafNode()) {
            std::printf(" %d", nodes[i].getTriangleIndex());
          }
        }
      }
      std::printf("\n");
    }
    delete a;
    return 0;
  }
  const int idx = std::atoi(argv[2]);
  const int ticks = std::atoi(argv[3]);
  const unsigned seed = argc >= 5 ? static_cast<unsigned>(std::atoi(argv[4]))
                                  : 42u;
  std::mt19937 rng(seed);
  RocketSim::BallState s;
  for (int i = 0; i <= idx; ++i) s = random_state(rng);

  RocketSim::Arena* arena =
      RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);
  arena->ball->SetState(s);
  for (int t = 1; t <= ticks; ++t) {
    arena->Step(1);
    const auto st = arena->ball->GetState();
    std::printf("t=%3d p(%.3f %.3f %.3f) v(%.3f %.3f %.3f)\n", t, st.pos.x,
                st.pos.y, st.pos.z, st.vel.x, st.vel.y, st.vel.z);
    dump_manifolds(arena);
  }
  delete arena;
  return 0;
}
