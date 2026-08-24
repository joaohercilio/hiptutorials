#ifndef MRLBM_FACE_HPP_
#define MRLBM_FACE_HPP_

#include <istream>
#include <string>

enum class Face : int { xMin = 0, xMax, yMin, yMax, zMin, zMax, Count };

constexpr int FACE_COUNT = static_cast<int>(Face::Count);

inline const char *faceName(Face f)
{
    switch (f) {
        case Face::xMin: return "xMin";
        case Face::xMax: return "xMax";
        case Face::yMin: return "yMin";
        case Face::yMax: return "yMax";
        case Face::zMin: return "zMin";
        case Face::zMax: return "zMax";
        default: return "?";
    }
}

inline constexpr int faceAxis(Face f) { return static_cast<int>(f) / 2; }
inline constexpr bool faceIsMax(Face f) { return static_cast<int>(f) % 2 == 1; }

struct FaceSpec
{
    enum class Kind { Periodic, Wall, MovingWall };

    Kind kind = Kind::Periodic;
    double velocity[3] = {};

    [[nodiscard]] bool isWall() const { return kind == Kind::Wall || kind == Kind::MovingWall; }
};

inline std::istream &operator>>(std::istream &in, FaceSpec &spec)
{
    std::string kind;
    if (!(in >> kind)) return in;

    if (kind == "periodic") {
        spec.kind = FaceSpec::Kind::Periodic;
    } else if (kind == "wall") {
        spec.kind = FaceSpec::Kind::Wall;
    } else if (kind == "movingWall") {
        spec.kind = FaceSpec::Kind::MovingWall;
        in >> spec.velocity[0] >> spec.velocity[1] >> spec.velocity[2];
    } else {
        in.setstate(std::ios::failbit);
    }
    return in;
}

#endif
