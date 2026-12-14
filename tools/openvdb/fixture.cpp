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
    // Separate supports exercise both sides of the density bounding box.
    auto temperature = openvdb::FloatGrid::create(0.f);
    temperature->setName("temperature");
    temperature->setTransform(transform->copy());
    temperature->tree().setValue(openvdb::Coord(-1, 3, 1), .25f);
    temperature->tree().setValue(openvdb::Coord(0, 3, 1), .625f);
    temperature->tree().setValue(openvdb::Coord(1, 3, 1), 1.f);
    auto flame = openvdb::FloatGrid::create(0.f);
    flame->setName("flame");
    flame->setTransform(transform->copy());
    flame->tree().setValue(openvdb::Coord(-3, 3, 1), .5f);
    flame->tree().setValue(openvdb::Coord(0, 3, 1), .25f);
    flame->tree().setValue(openvdb::Coord(1, 3, 1), 1.5f);
    auto shifted = openvdb::FloatGrid::create(0.f);
    shifted->setName("shifted");
    shifted->setTransform(transform->copy());
    shifted->transform().postTranslate(openvdb::Vec3d(0, .125, 0));
    shifted->tree().setValue(openvdb::Coord(0, 3, 1), 1.f);
    auto color = openvdb::Vec3fGrid::create(openvdb::Vec3f(0.f));
    color->setName("color");
    color->setTransform(transform->copy());
    color->tree().setValue(openvdb::Coord(-2, 3, 1), openvdb::Vec3f(.25f, .5f, .75f));
    color->tree().setValue(openvdb::Coord(0, 3, 1), openvdb::Vec3f(1.f, .6f, .2f));
    auto negative = openvdb::FloatGrid::create(0.f);
    negative->setName("invalid");
    negative->tree().setValue(openvdb::Coord(0), -.1f);
    auto sdf = openvdb::FloatGrid::create(1.f);
    sdf->setName("distance");
    sdf->setGridClass(openvdb::GRID_LEVEL_SET);
    auto thin = openvdb::FloatGrid::create(0.f);
    thin->setGridClass(openvdb::GRID_FOG_VOLUME);
    thin->setName("thin");
    thin->setTransform(transform->copy());
    // The second leaf has a different quantization range. Clipping at
    // .006 removes its topology while leaving all six sample values.
    const float profile[] = {.4987f, 1.f, .005f, .001f, .0005f};
    for (int x = 0; x < 5; ++x)
        thin->tree().setValue(openvdb::Coord(x, 3, 1), profile[x]);
    thin->tree().setValue(openvdb::Coord(8, 3, 1), .004f);
    auto off = openvdb::FloatGrid::create(0.f);
    off->setName("off_topology");
    off->setTransform(transform->copy());
    off->tree().setValueOn(openvdb::Coord(0, 3, 1), 1.f);
    off->tree().setValueOff(openvdb::Coord(4, 3, 1), .375f);

    auto off_color = openvdb::Vec3fGrid::create(openvdb::Vec3f(0.f));
    off_color->setName("off_topology_color");
    off_color->setTransform(transform->copy());
    // One integral x-voxel offset in the rotated index basis.
    off_color->transform().postTranslate(openvdb::Vec3d(0, .25, 0));
    off_color->tree().setValueOn(openvdb::Coord(3, 3, 1), openvdb::Vec3f(.5f));

    openvdb::io::File file(argv[1]);
    file.write(openvdb::GridPtrVec{grid, negative, sdf, temperature, flame, shifted, color, thin,
                                  off, off_color});
    file.close();
}
