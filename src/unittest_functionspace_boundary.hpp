// SPDX-License-Identifier: MPL-2.0

#pragma once

#include "unittest_functionspace_fields.hpp"

namespace iganet::unittests {

// Faces are ordered in lower/upper pairs. Local coordinates omit the axis
// normal to the face, preserving the order of the remaining axes.
template <class Space, std::size_t D>
class TraceTest : public FunctionSpaceTest {
  static auto counts() {
    std::array<int64_t, D> n;
    for (std::size_t d = 0; d < D; ++d)
      n[d] = 3 + d;
    return n;
  }

  Space space{counts(), init::zeros, options};
  utils::TensorArray<D - 1> local;

  auto coordinates() const {
    auto faces = [&]<std::size_t... F>(std::index_sequence<F...>) {
      return std::make_tuple((static_cast<void>(F), local)...);
    }(std::make_index_sequence<2 * D>{});
    return perComponent<Space>(faces);
  }

  auto onFace(std::size_t face) const {
    utils::TensorArray<D> x;
    for (std::size_t d = 0; d < D; ++d) {
      if (d == face / 2) {
        if constexpr (D == 1)
          x[d] = torch::full({1}, static_cast<real_t>(face % 2), options);
        else
          x[d] = torch::full_like(local[0], static_cast<real_t>(face % 2));
      } else {
        x[d] = local[d < face / 2 ? d : d - 1];
      }
    }
    return x;
  }

  template <class Result, class Expected>
  void compare(const Result &result, Expected expected) {
    forEachIndex<Space::nspaces()>([&]<std::size_t I>() {
      const auto &faces = [&]() -> const auto & {
        if constexpr (Space::nspaces() == 1)
          return result;
        else
          return std::get<I>(result);
      }();
      forEachIndex<2 * D>([&]<std::size_t F>() {
        SCOPED_TRACE(::testing::Message()
                     << "component " << I << ", face " << F);
        expectField(*std::get<F>(faces)[0], expected(I, F, onFace(F)));
      });
    });
  }

protected:
  void SetUp() override {
    assignFields(space);
    space.boundary_from_full_tensor(space.as_tensor());
    if constexpr (D > 1)
      local = evaluationPoints<D - 1>(options);
  }

  void checkKnotRestrictions() {
    forEachIndex<Space::nspaces()>([&]<std::size_t I>() {
      const auto &spline = space.template space<I>();
      const auto &faces = space.template boundary<I>().sides();
      forEachIndex<2 * D>([&]<std::size_t F>() {
        const auto &face = std::get<F>(faces);
        SCOPED_TRACE(::testing::Message()
                     << "component " << I << ", face " << F);
        for (std::size_t j = 0; j + 1 < D; ++j) {
          auto axis = j < F / 2 ? j : j + 1;
          EXPECT_EQ(face.ncoeffs(j), spline.ncoeffs(axis));
          EXPECT_TRUE(torch::equal(face.knots(j), spline.knots(axis)));
        }
      });
    });
  }

  void checkRefinement() {
    const auto x = evaluationPoints<D>(options);
    auto check = [&] {
      checkKnotRestrictions();
      checkValues();
      checkDerivatives();
      forEachIndex<Space::nspaces()>([&]<std::size_t I>() {
        auto &s = space.template space<I>();
        expectField(*s.eval(x)[0], field(I, x));
      });
    };
    auto before = space.template space<0>().ncoeffs();
    space.uniform_refine(2, D - 1);
    auto after = space.template space<0>().ncoeffs();
    EXPECT_GT(after[D - 1], before[D - 1]);
    for (std::size_t j = 0; j + 1 < D; ++j)
      EXPECT_EQ(after[j], before[j]);
    check();
    space.uniform_refine(1, 0);
    check();
  }

  void checkValues() {
    constexpr auto b = functionspace::boundary;
    auto xi = coordinates();
    auto expected = [](auto i, auto, const auto &x) { return field(i, x); };
    compare(space.template eval<b>(xi), expected);
    auto k = space.template find_knot_indices<b>(xi);
    auto indices = space.template find_coeff_indices<b>(k);
    if constexpr (D == 1) {
      // A point has no parameter array from which to infer a batch shape.
      compare(space.template eval<b>(xi, k, indices), expected);
    } else {
      auto basis = space.template eval_basfunc<b>(xi, k);
      compare(space.template eval_from_precomputed<b>(basis, indices, xi),
              expected);
    }
  }

  void checkDerivatives() {
    auto xi = coordinates();
    if constexpr (D == 1) {
      compare(
          space.template eval<functionspace::boundary, deriv::dx>(xi),
          [](auto, auto, const auto &x) { return torch::zeros_like(x[0]); });
    } else {
      forEachIndex<D - 1>([&]<std::size_t J>() {
        SCOPED_TRACE(::testing::Message() << "tangent " << J);
        compare(space.template eval<functionspace::boundary, axes[J]>(xi),
                [](auto i, auto face, const auto &x) {
                  return partial(i, J < face / 2 ? J : J + 1, x);
                });
      });
    }
  }
};
} // namespace iganet::unittests
