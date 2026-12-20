# nuScenes dev-kit.
# Unit test for the optional interpolation of predicted tracks in create_tracks.

import unittest
from unittest.mock import patch

from nuscenes.eval.common.config import config_factory
from nuscenes.eval.common.data_classes import EvalBoxes
from nuscenes.eval.tracking.data_classes import TrackingBox
from nuscenes.eval.tracking.loaders import create_tracks


class _FakeNusc:
    """One scene with three consecutive samples; just enough of the NuScenes API for create_tracks."""
    def __init__(self):
        self.samples = {'s0': dict(scene_token='sc', timestamp=0, next='s1'),
                        's1': dict(scene_token='sc', timestamp=500000, next='s2'),
                        's2': dict(scene_token='sc', timestamp=1000000, next='')}
        self.scene = dict(name='scene-0001', first_sample_token='s0', last_sample_token='s2')

    def get(self, table, token):
        return self.samples[token] if table == 'sample' else self.scene


def _boxes():
    """A track seen in the first and last sample only, i.e. with a one-frame gap in the middle."""
    eb = EvalBoxes()
    for tok, x in (('s0', 0.0), ('s2', 2.0)):
        eb.add_boxes(tok, [TrackingBox(sample_token=tok, translation=(x, 0.0, 0.0), size=(1.0, 1.0, 1.0),
                                       rotation=(1.0, 0.0, 0.0, 0.0), velocity=(0.0, 0.0), tracking_id='t1',
                                       tracking_name='car', tracking_score=0.5)])
    eb.add_boxes('s1', [])
    return eb


class TestCreateTracks(unittest.TestCase):

    def setUp(self):
        config_factory('tracking_nips_2019')  # Registers the tracking class names, as every evaluation does.

    @patch('nuscenes.eval.tracking.loaders.get_scenes_of_split', return_value=['scene-0001'])
    def test_interpolation_optional(self, _):
        nusc = _FakeNusc()
        on = create_tracks(_boxes(), nusc, 'val', gt=False)  # Official default.
        off = create_tracks(_boxes(), nusc, 'val', gt=False, interpolate=False)

        # Default: the gap at the middle sample is filled with one box halfway between its neighbours.
        self.assertEqual(len(on['sc'][500000]), 1)
        self.assertAlmostEqual(on['sc'][500000][0].translation[0], 1.0)

        # interpolate=False: the gap stays empty and the submitted boxes are unchanged.
        self.assertEqual(off['sc'][500000], [])
        self.assertEqual([b.translation[0] for b in off['sc'][0] + off['sc'][1000000]], [0.0, 2.0])
        self.assertEqual(list(off['sc'].keys()), [0, 500000, 1000000])  # Still sorted in time.


if __name__ == '__main__':
    unittest.main()
