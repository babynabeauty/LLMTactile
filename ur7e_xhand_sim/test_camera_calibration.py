"""The chosen RGB calibration drives render intrinsics and preserves camera poses."""
import json
import unittest
from pathlib import Path

import numpy as np
from cameras import camera_kwargs, configure_intrinsics, load_camera_views
from genesis.ext.pyrender import IntrinsicsCamera


class CameraCalibrationTest(unittest.TestCase):
    def test_views_use_selected_rgb_k_and_preserve_original_poses(self):
        views, source = load_camera_views()
        config = json.loads(Path(source['rgb_intrinsics_file']).read_text())
        for name in ('scene_front','scene_left','wrist'):
            view, selected = views[name], config['views'][name]
            self.assertEqual(view['resolution'], [640,480])
            K = np.asarray(view['intrinsics'])
            np.testing.assert_allclose(K, [[selected['fx'],0,selected['cx']],
                                           [0,selected['fy'],selected['cy']],[0,0,1]], atol=0, rtol=0)
            self.assertFalse(view['distortion_applied'])
            self.assertEqual(camera_kwargs(view)['res'], (640,480))
        np.testing.assert_allclose(views['scene_front']['position_m'],
            [-.6283084128129911,-.8683926678556529,.9831789873773211],atol=1e-12)
        np.testing.assert_allclose(views['scene_left']['position_m'],
            [.08527090340184479,-.5182037571409527,.8274463554969547],atol=1e-12)
        np.testing.assert_allclose(views['wrist']['position_m'],[.05829646,0.,-.03219188],atol=1e-12)

    def test_pinhole_projection_matches_selected_camera_matrix(self):
        views,_=load_camera_views()
        for view in views.values():
            K=np.asarray(view['intrinsics']); w,h=view['resolution']
            renderer=IntrinsicsCamera(K[0,0],K[1,1],K[0,2],K[1,2],znear=.02,zfar=20.)
            P=renderer.get_projection_matrix(w,h)
            xyz=np.array([.1,-.05,1.5])
            clip=P@np.array([xyz[0],-xyz[1],-xyz[2],1.])
            pixel=np.array([(clip[0]/clip[3]+1)*w/2,(1-clip[1]/clip[3])*h/2])
            target=np.array([K[0,0]*xyz[0]/xyz[2]+K[0,2],K[1,1]*xyz[1]/xyz[2]+K[1,2]])
            np.testing.assert_allclose(pixel,target,atol=1e-10)

    def test_overrides_are_copied_and_reject_built_cameras(self):
        views,_=load_camera_views(); view=views['scene_front']
        class Camera:
            is_built=False
        cam=Camera(); cam.intrinsics='old cached value'; cam.projection_matrix='old cached value'
        self.assertIs(configure_intrinsics(cam,view),cam)
        self.assertNotIn('intrinsics',cam.__dict__)
        view['intrinsics'][0][0]=1.
        self.assertNotEqual(cam._intrinsics_override[0,0],1.)
        cam.is_built=True
        with self.assertRaises(ValueError): configure_intrinsics(cam,view)


if __name__ == '__main__': unittest.main()
