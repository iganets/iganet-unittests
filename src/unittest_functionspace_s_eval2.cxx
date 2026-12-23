// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_eval.hpp"

namespace iganet::unittests {
namespace {
struct S2D {
  static constexpr std::array<int64_t, 2> counts{5, 4};
  template <short_t G> using Space = S<UniformBSpline<real_t, G, 2, 3>>;

  template <short_t G> static auto references(const Options<real_t> &options) {
    return std::tuple{
        UniformBSpline<real_t, G, 2, 3>({5, 4}, init::greville, options)};
  }
};
INSTANTIATE_TYPED_TEST_SUITE_P(S2D, Interior, S2D);
} // namespace
} // namespace iganet::unittests
