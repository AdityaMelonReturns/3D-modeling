"""Orientation conventions and ray intersection.

Azimuth/tilt conventions are the kind of thing that is either exactly right or
silently mirrored, and a mirrored azimuth swaps north and south roofs -- which
is the one comparison this project exists to make.
"""
import numpy as np
import pytest
import trimesh

from geo import azimuth_tilt_to_normal, normal_to_azimuth_tilt
from raytrace import Ellipsoid, any_hit, cosine_hemisphere, occlude


class TestOrientation:
    def test_flat_roof_normal_points_up(self):
        n = azimuth_tilt_to_normal(180.0, 0.0)
        assert np.allclose(n, [0, 0, 1], atol=1e-12)

    @pytest.mark.parametrize("azimuth,expected", [
        (0.0,   [0, 1, 0]),      # north-facing wall
        (90.0,  [1, 0, 0]),      # east
        (180.0, [0, -1, 0]),     # south
        (270.0, [-1, 0, 0]),     # west
    ])
    def test_vertical_wall_normals(self, azimuth, expected):
        n = azimuth_tilt_to_normal(azimuth, 90.0)
        assert np.allclose(n, expected, atol=1e-12), f"azimuth {azimuth} mapped to {n}"

    @pytest.mark.parametrize("az", [0, 37, 90, 164.5, 180, 270, 344.5])
    @pytest.mark.parametrize("tilt", [5, 30, 45, 90])
    def test_round_trip(self, az, tilt):
        n = azimuth_tilt_to_normal(az, tilt)
        az2, tilt2 = normal_to_azimuth_tilt(n)
        assert tilt2 == pytest.approx(tilt, abs=1e-6)
        assert (az2 - az + 180) % 360 - 180 == pytest.approx(0.0, abs=1e-6)

    def test_normals_are_unit(self):
        for az in range(0, 360, 15):
            for tilt in (0, 22, 45, 68, 90):
                n = azimuth_tilt_to_normal(az, tilt)
                assert np.linalg.norm(n) == pytest.approx(1.0, abs=1e-12)

    def test_south_roof_faces_south(self):
        """House 1's two slopes: 164.5 must have a southward normal, 344.5 north."""
        assert azimuth_tilt_to_normal(164.5, 45.0)[1] < 0
        assert azimuth_tilt_to_normal(344.5, 45.0)[1] > 0


class TestRayTriangle:
    @pytest.fixture
    def wall(self):
        """A 10x10 vertical square at y = 5, spanning x and z."""
        v = np.array([[-5, 5, -5], [5, 5, -5], [5, 5, 5], [-5, 5, 5]], float)
        return trimesh.Trimesh(vertices=v, faces=np.array([[0, 1, 2], [0, 2, 3]]))

    def test_ray_straight_at_it_hits(self, wall):
        o = np.array([[0.0, 0.0, 0.0]])
        d = np.array([[0.0, 1.0, 0.0]])
        assert any_hit(o, d, wall)[0]

    def test_ray_away_misses(self, wall):
        o = np.array([[0.0, 0.0, 0.0]])
        d = np.array([[0.0, -1.0, 0.0]])
        assert not any_hit(o, d, wall)[0]

    def test_ray_past_the_edge_misses(self, wall):
        o = np.array([[20.0, 0.0, 0.0]])
        d = np.array([[0.0, 1.0, 0.0]])
        assert not any_hit(o, d, wall)[0]

    def test_ray_starting_beyond_it_misses(self, wall):
        o = np.array([[0.0, 10.0, 0.0]])
        d = np.array([[0.0, 1.0, 0.0]])
        assert not any_hit(o, d, wall)[0]

    def test_grazing_ray_in_the_plane_misses(self, wall):
        o = np.array([[0.0, 5.0, 0.0]])
        d = np.array([[1.0, 0.0, 0.0]])
        assert not any_hit(o, d, wall)[0]

    def test_batch_of_mixed_rays(self, wall):
        o = np.zeros((4, 3))
        d = np.array([[0, 1, 0], [0, -1, 0], [1, 0, 0], [0, 1, 0]], float)
        assert list(any_hit(o, d, wall)) == [True, False, False, True]


class TestEllipsoid:
    @pytest.fixture
    def crown(self):
        return Ellipsoid(centre=np.array([0.0, 10.0, 5.0]),
                         radii=np.array([3.0, 3.0, 4.0]))

    def test_ray_through_the_centre_hits(self, crown):
        o = np.array([[0.0, 0.0, 5.0]])
        d = np.array([[0.0, 1.0, 0.0]])
        assert occlude(o, d, crown)[0]

    def test_ray_wide_of_it_misses(self, crown):
        o = np.array([[20.0, 0.0, 5.0]])
        d = np.array([[0.0, 1.0, 0.0]])
        assert not occlude(o, d, crown)[0]

    def test_ray_pointing_away_misses(self, crown):
        o = np.array([[0.0, 0.0, 5.0]])
        d = np.array([[0.0, -1.0, 0.0]])
        assert not occlude(o, d, crown)[0]

    def test_just_inside_and_just_outside_the_radius(self, crown):
        o = np.array([[2.9, 0.0, 5.0], [3.1, 0.0, 5.0]])
        d = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
        hit = occlude(o, d, crown)
        assert hit[0] and not hit[1]


class TestCosineHemisphere:
    def test_samples_lie_in_the_hemisphere(self):
        n = np.array([0.0, 0.0, 1.0])
        d = cosine_hemisphere(n, 2000, seed=1)
        assert np.allclose(np.linalg.norm(d, axis=1), 1.0, atol=1e-9)
        assert (d @ n > 0).all()

    def test_distribution_is_cosine_weighted(self):
        """<cos> over a cosine-weighted hemisphere is 2/3."""
        n = np.array([0.0, 0.0, 1.0])
        d = cosine_hemisphere(n, 40000, seed=2)
        assert (d @ n).mean() == pytest.approx(2 / 3, abs=0.02)

    def test_follows_a_tilted_normal(self):
        n = azimuth_tilt_to_normal(180.0, 45.0)
        d = cosine_hemisphere(n, 5000, seed=3)
        assert (d @ n > 0).all()
        mean = d.mean(axis=0); mean /= np.linalg.norm(mean)
        assert mean @ n > 0.9

    def test_is_reproducible(self):
        n = np.array([0.0, 0.0, 1.0])
        assert np.array_equal(cosine_hemisphere(n, 100, seed=5),
                              cosine_hemisphere(n, 100, seed=5))
