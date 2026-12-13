// Read one OpenVDB fog field without linking another C++ runtime into Blender.
// The caller retains the affine map and writes a standard Mitsuba VolumeGrid.
#include <openvdb/openvdb.h>

#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace openvdb;

template<int Channels, class Grid>
static void extract(const Grid &grid, const char *path, uint64_t limit) {
    if (grid.getGridClass() == GRID_LEVEL_SET || grid.getGridClass() == GRID_STAGGERED)
        throw std::runtime_error("Expected collocated fog data, not a level set or staggered grid");
    if (!grid.transform().isLinear() || grid.background() != typename Grid::ValueType(0.f))
        throw std::runtime_error("A volume field requires an affine transform and zero background");
    if (grid.empty())
        throw std::runtime_error("The volume grid has no active voxels");

    // OpenVDB's maximum coordinate is inclusive. A zero halo on each side
    // preserves linear interpolation between boundary voxels and empty space.
    const CoordBBox box = grid.evalActiveVoxelBoundingBox();
    std::array<int, 3> lo, size;
    uint64_t count = 1;
    for (int j = 0; j < 3; ++j) {
        const int64_t first = int64_t(box.min()[j]) - 1;
        const int64_t end = int64_t(box.max()[j]) + 1;
        const int64_t length = end - first + 1;
        if (first < std::numeric_limits<int>::min() ||
            end > std::numeric_limits<int>::max() ||
            length > std::numeric_limits<int>::max() ||
            uint64_t(length) > limit / count)
            throw std::runtime_error("Grid exceeds the requested dense voxel budget");
        lo[j] = int(first);
        size[j] = int(length);
        count *= uint64_t(length);
    }

    // Integer VDB indices refer to sample centers. In gridvolume the first
    // sample is half a texel from the unit cube's lower corner.
    const Vec3d start(lo[0] - .5, lo[1] - .5, lo[2] - .5);
    const Vec3d origin = grid.indexToWorld(start);
    std::array<Vec3d, 3> basis;
    for (int j = 0; j < 3; ++j) {
        Vec3d next = start;
        next[j] += size[j];
        basis[j] = grid.indexToWorld(next) - origin;
    }
    auto access = grid.getConstAccessor();
    std::ofstream file;
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(path, std::ios::binary);
    std::vector<float> row(size_t(size[0]) * Channels);
    float maximum = 0;
    for (int k = 0; k < size[2]; ++k) {
        for (int j = 0; j < size[1]; ++j) {
            for (int i = 0; i < size[0]; ++i) {
                auto voxel = access.getValue(Coord(lo[0] + i, lo[1] + j, lo[2] + k));
                for (int c = 0; c < Channels; ++c) {
                    float v;
                    if constexpr (Channels == 1)
                        v = voxel;
                    else
                        v = voxel[c];
                    if (!std::isfinite(v) || v < 0)
                        throw std::runtime_error("Invalid negative or nonfinite voxel value");
                    row[size_t(i) * Channels + c] = v;
                    maximum = std::max(maximum, v);
                }
            }
            file.write(reinterpret_cast<const char *>(row.data()), row.size() * sizeof(float));
        }
    }
    file.close();
    std::cout << std::setprecision(17)
              << "{\"shape_zyx\":[" << size[2] << "," << size[1] << "," << size[0]
              << "],\"max\":" << maximum << ",\"unit_to_object\":[";
    for (int i = 0; i < 3; ++i)
        std::cout << "[" << basis[0][i] << "," << basis[1][i] << ","
                  << basis[2][i] << "," << origin[i] << "],";
    std::cout << "[0,0,0,1]]}\n";
}

int main(int argc, char **argv) {
    try {
        if (argc != 5 && !(argc == 6 && std::string(argv[5]) == "--rgb"))
            throw std::runtime_error("Usage: mi-vdb-density INPUT.vdb GRID OUTPUT.f32 MAX_VOXELS [--rgb]");
        uint64_t limit = 0;
        const std::string arg(argv[4]);
        const auto end = arg.data() + arg.size();
        const auto result = std::from_chars(arg.data(), end, limit);
        if (result.ec != std::errc{} || result.ptr != end || limit == 0)
            throw std::runtime_error("Expected a positive maximum voxel count");
        openvdb::initialize();
        io::File file(argv[1]);
        file.open(false);
        auto base = file.readGrid(argv[2]);
        file.close();
        if (argc == 6) {
            auto grid = gridPtrCast<Vec3fGrid>(base);
            if (!grid)
                throw std::runtime_error("Expected a single precision three-channel color grid");
            extract<3>(*grid, argv[3], limit);
        } else {
            auto grid = gridPtrCast<FloatGrid>(base);
            if (!grid)
                throw std::runtime_error("Expected a single precision scalar field");
            extract<1>(*grid, argv[3], limit);
        }
    } catch (const std::exception &e) {
        std::cerr << "mi-vdb-density: " << e.what() << "\n";
        return 1;
    }
}
