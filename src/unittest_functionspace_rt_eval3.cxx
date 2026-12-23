// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_eval.hpp"

namespace iganet::unittests {
namespace {
struct RT3D {
  static constexpr std::array<int64_t, 3> counts{5, 6, 7};
  template <short_t G> using Space = RT<NonUniformBSpline<real_t, G, 2, 3, 4>>;

  template <short_t G> static auto references(const Options<real_t> &options) {
    return std::tuple{NonUniformBSpline<real_t, G, 3, 3, 4>(
                          {6, 6, 7}, init::greville, options),
                      NonUniformBSpline<real_t, G, 2, 4, 4>(
                          {5, 7, 7}, init::greville, options),
                      NonUniformBSpline<real_t, G, 2, 3, 5>(
                          {5, 6, 8}, init::greville, options),
                      NonUniformBSpline<real_t, G, 2, 3, 4>(
                          {5, 6, 7}, init::greville, options)};
  }
};
INSTANTIATE_TYPED_TEST_SUITE_P(RT3D, Interior, RT3D);
} // namespace
} // namespace iganet::unittests
