// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_eval.hpp"

namespace iganet::unittests {
namespace {
struct S4D {
  static constexpr std::array<int64_t, 4> counts{5, 4, 7, 3};
  template <short_t G> using Space = S<UniformBSpline<real_t, G, 2, 3, 4, 1>>;

  template <short_t G> static auto references(const Options<real_t> &options) {
    return std::tuple{UniformBSpline<real_t, G, 2, 3, 4, 1>(
        {5, 4, 7, 3}, init::greville, options)};
  }
};
INSTANTIATE_TYPED_TEST_SUITE_P(S4D, Interior, S4D);
} // namespace
} // namespace iganet::unittests
