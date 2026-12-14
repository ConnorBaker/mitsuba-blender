// Read one OpenVDB fog field without linking another C++ runtime into Blender.
// The caller retains the affine map and writes a standard Mitsuba VolumeGrid.
#include <openvdb/openvdb.h>
#include <openvdb/tools/Activate.h>
#define NANOVDB_USE_OPENVDB
#define NANOVDB_USE_TBB
#include <nanovdb/tools/CreateNanoGrid.h>
#include <tbb/global_control.h>

#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace openvdb;

using SampleExtent = std::array<int, 3>;

struct Window {
    SampleExtent lo, size;
};

static void check_budget(const Window &window, uint64_t limit) {
    uint64_t count = 1;
    for (int j = 0; j < 3; ++j) {
        const int length = window.size[j];
        if (length < 1 ||
            int64_t(window.lo[j]) + length - 1 > std::numeric_limits<int>::max() ||
            uint64_t(length) > limit / count)
            throw std::runtime_error("Grid exceeds the requested dense voxel budget or integer bounds");
        count *= uint64_t(length);
    }
}

static void print_bounds(const CoordBBox &active, const SampleExtent &lo) {
    if (active.empty()) {
        std::cout << "null";
        return;
    }
    for (int j = 0; j < 2; ++j) {
        std::cout << (j ? ",[" : "[[");
        for (int i = 0; i < 3; ++i) {
            const int64_t index = j ? int64_t(active.max()[i]) + 1 : active.min()[i];
            std::cout << (i ? "," : "") << index - lo[i];
        }
        std::cout << (j ? "]]" : "]");
    }
}

template<class Grid>
static void print_affine(const Grid &grid, const Vec3d &start, const SampleExtent &size) {
    const Vec3d origin = grid.indexToWorld(start);
    std::array<Vec3d, 3> basis;
    for (int j = 0; j < 3; ++j) {
        Vec3d next = start;
        next[j] += size[j];
        basis[j] = grid.indexToWorld(next) - origin;
    }
    for (int i = 0; i < 3; ++i)
        std::cout << "[" << basis[0][i] << "," << basis[1][i] << ","
                  << basis[2][i] << "," << origin[i] << "],";
    std::cout << "[0,0,0,1]]}\n";
}

template<int Channels, class Lookup>
static float write_values(const char *path, const SampleExtent &lo, const SampleExtent &size, Lookup lookup) {
    std::ofstream file;
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(path, std::ios::binary);
    std::vector<float> row(size_t(size[0]) * Channels);
    float maximum = 0;
    for (int k = 0; k < size[2]; ++k) {
        for (int j = 0; j < size[1]; ++j) {
            for (int i = 0; i < size[0]; ++i) {
                auto voxel = lookup(lo[0] + i, lo[1] + j, lo[2] + k);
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
    return maximum;
}

template<class Type>
static float quantized(const FloatGrid &grid, const char *path, const SampleExtent &lo, const SampleExtent &size) {
    // Cycles util/nanovdb.cpp uses per-leaf quantization. A binary16 cast
    // has different precision and cannot represent the variable-width mode.
    auto handle = nanovdb::tools::createNanoGrid<FloatGrid, Type>(
        grid, nanovdb::tools::StatsMode::Disable);
    auto encoded = handle.template grid<Type>();
    if (!encoded)
        throw std::runtime_error("NanoVDB conversion failed");
    auto access = encoded->getAccessor();
    return write_values<1>(path, lo, size, [&](int x, int y, int z) {
        return access.getValue(nanovdb::Coord(x, y, z));
    });
}

template<int Channels, class Grid>
static void extract(Grid &grid, const char *path, uint64_t limit,
                    const std::string &precision, float clipping, bool describe,
                    std::optional<Window> requested) {
    if (grid.getGridClass() == GRID_LEVEL_SET || grid.getGridClass() == GRID_STAGGERED)
        throw std::runtime_error("Expected collocated fog data, not a level set or staggered grid");
    if (!grid.transform().isLinear() || grid.background() != typename Grid::ValueType(0.f))
        throw std::runtime_error("A volume field requires an affine transform and zero background");
    if (grid.empty())
        throw std::runtime_error("The volume grid has no active voxels");

    // Keep the legacy window based on the original, unclipped topology.
    if (!describe && !requested) {
        const CoordBBox box = grid.evalActiveVoxelBoundingBox();
        Window window;
        for (int j = 0; j < 3; ++j) {
            const int64_t first = int64_t(box.min()[j]) - 1;
            const int64_t length = int64_t(box.max()[j]) - first + 2;
            if (first < std::numeric_limits<int>::min() || length > std::numeric_limits<int>::max())
                throw std::runtime_error("Grid exceeds the requested dense voxel budget");
            window.lo[j] = int(first);
            window.size[j] = int(length);
        }
        requested = window;
    }
    if (requested)
        check_budget(*requested, limit);

    // The mask sets the boundary. Inactive values may still contribute to
    // filtering within the shared window and are read through the accessor.
    using Value = typename Grid::ValueType;
    if (clipping > 0.f)
        tools::deactivate(grid, Value(0.f), Value(clipping));
    const CoordBBox active = grid.evalActiveVoxelBoundingBox();
    if (describe) {
        std::cout << std::setprecision(17) << "{\"active_index_xyz\":";
        print_bounds(active, {0, 0, 0});
        std::cout << ",\"index_to_object\":[";
        // OpenVDB applies matrices to row vectors. Emit the transposed
        // affine so the caller can map column vectors without differencing.
        const auto matrix = grid.transform().baseMap()->getAffineMap()->getMat4();
        for (int i = 0; i < 4; ++i) {
            std::cout << (i ? ",[" : "[");
            for (int j = 0; j < 4; ++j)
                std::cout << (j ? "," : "") << matrix(j, i);
            std::cout << "]";
        }
        std::cout << "]}\n";
        return;
    }

    const auto &lo = requested->lo;
    const auto &size = requested->size;
    auto write = [&] {
        if constexpr (Channels == 1) {
            if (precision != "FULL" && grid.tree().leafCount()) {
                // Validate before quantization, including values that could
                // be hidden by an inexact compressed representation.
                for (auto it = grid.cbeginValueAll(); it; ++it)
                    if (!std::isfinite(*it) || *it < 0.f)
                        throw std::runtime_error("Invalid negative or nonfinite scalar value");
                if (precision == "HALF")
                    return quantized<nanovdb::Fp16>(grid, path, lo, size);
                return quantized<nanovdb::FpN>(grid, path, lo, size);
            }
        }
        auto access = grid.getConstAccessor();
        return write_values<Channels>(path, lo, size, [&](int x, int y, int z) {
            return access.getValue(Coord(x, y, z));
        });
    };
    const float maximum = write();
    std::cout << std::setprecision(17) << "{\"active_xyz\":";
    print_bounds(active, lo);
    std::cout << ",\"shape_zyx\":[" << size[2] << "," << size[1] << "," << size[0]
              << "],\"max\":" << maximum << ",\"unit_to_object\":[";
    // VDB indices are sample centers. The unit cube starts half a texel earlier.
    print_affine(grid, Vec3d(lo[0] - .5, lo[1] - .5, lo[2] - .5), size);
}

int main(int argc, char **argv) {
    try {
        if (argc < 5)
            throw std::runtime_error("Usage: mi-vdb-density INPUT.vdb GRID OUTPUT.f32 MAX_VOXELS "
                                     "[--rgb] [--precision FULL|HALF|VARIABLE] [--clipping T] "
                                     "[--describe | --window X Y Z NX NY NZ]");
        bool rgb = false, describe = false;
        std::optional<Window> window;
        std::string precision = "FULL";
        float clipping = 0.f;
        for (int i = 5; i < argc; ++i) {
            const std::string arg(argv[i]);
            if (arg == "--rgb")
                rgb = true;
            else if (arg == "--describe")
                describe = true;
            else if (arg == "--window" && !window && i + 6 < argc) {
                window.emplace();
                for (auto *extent : {&window->lo, &window->size}) {
                    for (int &axis : *extent) {
                        const std::string value(argv[++i]);
                        const auto end = value.data() + value.size();
                        const auto result = std::from_chars(value.data(), end, axis);
                        if (result.ec != std::errc{} || result.ptr != end)
                            throw std::runtime_error("Expected integer window coordinates and size");
                    }
                }
            } else if (arg == "--precision" && i + 1 < argc) {
                precision = argv[++i];
                if (precision != "FULL" && precision != "HALF" && precision != "VARIABLE")
                    throw std::runtime_error("Invalid precision");
            } else if (arg == "--clipping" && i + 1 < argc) {
                const std::string value(argv[++i]);
                const auto end = value.data() + value.size();
                const auto result = std::from_chars(value.data(), end, clipping);
                if (result.ec != std::errc{} || result.ptr != end ||
                    !std::isfinite(clipping) || clipping < 0.f)
                    throw std::runtime_error("Invalid clipping threshold");
            } else
                throw std::runtime_error("Unknown or incomplete OpenVDB reader argument " + arg);
        }
        if (describe && window)
            throw std::runtime_error("Cannot combine --describe and --window");
        uint64_t limit = 0;
        const std::string arg(argv[4]);
        const auto end = arg.data() + arg.size();
        const auto result = std::from_chars(arg.data(), end, limit);
        if (result.ec != std::errc{} || result.ptr != end || limit == 0)
            throw std::runtime_error("Expected a positive maximum voxel count");
        tbb::global_control workers(tbb::global_control::max_allowed_parallelism, 2);
        openvdb::initialize();
        io::File file(argv[1]);
        file.open(false);
        auto base = file.readGrid(argv[2]);
        file.close();
        if (rgb) {
            auto grid = gridPtrCast<Vec3fGrid>(base);
            if (!grid)
                throw std::runtime_error("Expected a single precision three-channel color grid");
            extract<3>(*grid, argv[3], limit, precision, clipping, describe, window);
        } else {
            auto grid = gridPtrCast<FloatGrid>(base);
            if (!grid)
                throw std::runtime_error("Expected a single precision scalar field");
            extract<1>(*grid, argv[3], limit, precision, clipping, describe, window);
        }
    } catch (const std::exception &e) {
        std::cerr << "mi-vdb-density: " << e.what() << "\n";
        return 1;
    }
}
