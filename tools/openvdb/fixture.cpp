#include <openvdb/openvdb.h>
#include <openvdb/math/Transform.h>

// A rotated voxel grid with nonzero origin, an empty middle cell and
// singleton axes exposes off-by-one, axis-order and texel-center errors.
int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    openvdb::initialize();
    auto grid = openvdb::FloatGrid::create(0.f);
    grid->setName("density");
    grid->setGridClass(openvdb::GRID_FOG_VOLUME);
    auto transform = openvdb::math::Transform::createLinearTransform(0.25);
    transform->postRotate(1.5707963267948966, openvdb::math::Z_AXIS);
    transform->postTranslate(openvdb::Vec3d(3, -2, .5));
    grid->setTransform(transform);
    grid->tree().setValue(openvdb::Coord(-2, 3, 1), .25f);
    grid->tree().setValue(openvdb::Coord(0, 3, 1), 2.f);
    auto negative = openvdb::FloatGrid::create(0.f);
    negative->setName("invalid");
    negative->tree().setValue(openvdb::Coord(0), -.1f);
    auto sdf = openvdb::FloatGrid::create(1.f);
    sdf->setName("distance");
    sdf->setGridClass(openvdb::GRID_LEVEL_SET);
    openvdb::io::File file(argv[1]);
    file.write(openvdb::GridPtrVec{grid, negative, sdf});
    file.close();
}
