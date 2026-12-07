#include <array>
#include <filesystem>
#include <iostream>
#include <string>

#include <generic/netcdf.hpp>
#include <generic/storage.hpp>

int main() {
    constexpr Index n_y = 3;
    constexpr Index n_vx = 2;
    constexpr Index n_vy = 3;
    constexpr Index rank = 2;
    const std::array<double, n_y> y = {0, 1, 2};
    const std::array<double, n_vx> vx = {-1, 1};
    const std::array<double, n_vy> vy = {-2, 0, 2};
    const std::array<double, rank> r = {0, 1};

    Ensign::multi_array<double, 2> X({n_y, rank});
    Ensign::multi_array<double, 2> S({rank, rank});
    Ensign::multi_array<double, 2> V({n_vx * n_vy, rank});

    for (Index k = 0; k < rank; ++k) {
        for (Index iy = 0; iy < n_y; ++iy) {
            X(iy, k) = 10 * (k + 1) + iy + 1;
        }
        for (Index ivy = 0; ivy < n_vy; ++ivy) {
            for (Index ivx = 0; ivx < n_vx; ++ivx) {
                // Match grid_info::lin_idx_v in lhd_instability.hpp.
                const Index iv = ivx + n_vx * ivy;
                V(iv, k) = 100 * (k + 1) + 10 * (ivy + 1) + ivx + 1;
            }
        }
    }

    S(0, 0) = 1;
    S(0, 1) = 2;
    S(1, 0) = 3;
    S(1, 1) = 4;

    const std::string output_dir = "result/nc_writer_test";
    std::filesystem::create_directories(output_dir);
    const std::string filename = output_dir + "/nc_writer_test.nc";
    {
        Ensign::nc_writer writer(filename, {n_y, n_vx, n_vy, rank}, {"y", "vx", "vy", "r"});
        writer.add_var("y", {"y"});
        writer.add_var("vx", {"vx"});
        writer.add_var("vy", {"vy"});
        writer.add_var("r", {"r"});

        // Ensign's first axis varies fastest. The NetCDF C API uses the last axis.
        writer.add_var("X", {"r", "y"});
        writer.add_var("S", {"r", "r"});
        writer.add_var("V", {"r", "vy", "vx"});
        writer.start_write_mode();

        writer.write("y", y.data());
        writer.write("vx", vx.data());
        writer.write("vy", vy.data());
        writer.write("r", r.data());
        writer.write("X", X.data());
        writer.write("S", S.data());
        writer.write("V", V.data());
    }

    std::cout << "Wrote " << filename << "\n\n";
    std::cout << "X in C++ (y, r). NetCDF C dimensions (r, y).\n";
    Ensign::print(X);
    std::cout << "S in C++ (r, r). NetCDF C dimensions (r, r).\n";
    Ensign::print(S);
    std::cout << "V in C++ (flattened velocity, r). NetCDF C dimensions (r, vy, vx).\n";
    Ensign::print(V);
}
