// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_physical.hpp"

namespace iganet::unittests {
namespace {
using Physical4D = PhysicalTest<UniformBSpline<real_t, 1, 2, 2, 2, 2>,
                                UniformBSpline<real_t, 4, 2, 2, 2, 2>, 4>;
TEST_F(Physical4D, AffineChainRule) { checkAffine(); }

} // namespace
} // namespace iganet::unittests
