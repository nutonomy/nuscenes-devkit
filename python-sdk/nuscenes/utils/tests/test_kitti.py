# nuScenes dev-kit.

import unittest

from nuscenes.utils.data_classes import Box
from nuscenes.utils.kitti import KittiDB
from pyquaternion import Quaternion


class TestKittiDB(unittest.TestCase):

    def test_box_dimensions_round_trip(self):
        for height in (0.50, 1.56, 1.44, 10.45):
            with self.subTest(height=height):
                box = Box([1.0, 2.0, 30.0], [1.87, 4.52, height], Quaternion())
                label = KittiDB.box_to_string('car', box)
                self.assertEqual(label.split()[8:11], [f'{height:.2f}', '1.87', '4.52'])
                self.assertEqual(KittiDB.parse_label_line(label)['wlh'], (1.87, 4.52, height))


if __name__ == '__main__':
    unittest.main()
