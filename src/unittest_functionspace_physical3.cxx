// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_physical.hpp"

namespace iganet::unittests {
namespace {
using Physical3D = PhysicalTest<UniformBSpline<real_t, 1, 2, 2, 2>,
                                UniformBSpline<real_t, 3, 2, 2, 2>, 3>;
TEST_F(Physical3D, AffineChainRule) { checkAffine(); }

} // namespace
} // namespace iganet::unittests
