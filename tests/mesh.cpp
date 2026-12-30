#include <mesh/mesh.hpp>
#include <generic/matrix.hpp>
#include <catch2/catch_test_macros.hpp>

TEST_CASE("Fixed-rank mesh and matrix traversal", "[mesh]") {
  const Ensign::mesh<1> grid(3, {5}, {6}, {0.0, 10.0}, {-3.0, 3.0});
  REQUIRE(grid.r == 3);
  REQUIRE(grid.r_max == grid.r);
  REQUIRE(grid.dxxh_mult == 3);
  REQUIRE(grid.dvvh_mult == 4);
  REQUIRE(grid.x(0, 4) == 8.0);
  REQUIRE(grid.v(0, 5) == 2.0);

  Ensign::multi_array<Index,2> values({grid.dxx_mult, grid.r});
  Ensign::componentwise_mat_omp(grid.N_xx, grid.r,
    [&](Index idx, array<Index,1> i, Index column) {
      values(idx, column) += 1 + i[0] + 10*column;
    });
  for(Index column = 0; column < grid.r; ++column)
    for(Index i = 0; i < grid.dxx_mult; ++i)
      REQUIRE(values(i, column) == 1 + i + 10*column);
}

TEST_CASE("Adaptive mesh uses independent space and velocity grids", "[mesh]") {
  Ensign::mesh<3> grid(2, 8, {5, 3, 2}, {4, 2, 4},
                       {-2, 3, 10, 16, -1, 0}, {-4, 4, -1, 0, 0, 12});
  REQUIRE(grid.r == 2);
  grid.update_rank(5);
  REQUIRE(grid.r == 5);
  REQUIRE(grid.r_max == 8);
  REQUIRE(grid.dxx_mult == 30);
  REQUIRE(grid.dvv_mult == 32);
  REQUIRE(grid.dxxh_mult == 18);
  REQUIRE(grid.dvvh_mult == 24);

  const array<Index,3> i = {3, 1, 1};
  REQUIRE(grid.lin_idx_x(i) == 23);
  REQUIRE(grid.lin_idx_v(i) == 15);
  REQUIRE(grid.x(i) == array<double,3>{1.0, 12.0, -0.5});
  REQUIRE(grid.v(i) == array<double,3>{2.0, -0.5, 3.0});
}

TEST_CASE("Grid traversal uses column-major indices", "[mesh]") {
  array<Index,6> xy{};
  Ensign::componentwise_vec_omp(array<Index,2>{3, 2}, [&](Index idx, array<Index,2> i) {
    xy[idx] += 1 + i[0] + 10*i[1];
  });
  REQUIRE(xy == array<Index,6>{1, 2, 3, 11, 12, 13});

  array<Index,12> xyz{};
  Ensign::componentwise_vec_omp(array<Index,3>{2, 3, 2}, [&](Index idx, array<Index,3> i) {
    xyz[idx] += 1 + i[0] + 10*i[1] + 100*i[2];
  });
  REQUIRE(xyz == array<Index,12>{1, 2, 11, 12, 21, 22, 101, 102, 111, 112, 121, 122});
}
