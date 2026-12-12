import numpy as np
import pycolmap
from pycolmap import IncrementalTriangulator, IncrementalTriangulatorOptions

from mpsfm.baseclass import BaseClass
from mpsfm.utils import diag
from mpsfm.utils.geometry import has_point_positive_depth, lift_choice


class ColmapTriangulatorWrapper:
    def __getattr__(self, name):
        if name in self.__dict__:
            return self.__dict__[name]
        return getattr(self._triangulator, name)


class MpsfmTriangulator(BaseClass, ColmapTriangulatorWrapper):
    """MP-SfM triangulator wrapper for COLMAP triangulator."""

    default_conf = {
        "hard_angle": 1.5,  # colmap default
        "colmap_options": "<--->",
        "new_retry_nbatch": 5,
        "re_ignore_two_view_tracks": False,
        "retri_min_angle": 1.5,
        "lift_low_parallax": True,
        "nsafe_threshold": 60,
        "depth_factor": "<--->",
        "lift_best_candidate": "<--->",
        "verbose": 0,
    }

    def _init(self, mpsfm_rec, correspondences_graph, **kwargs):
        self.mpsfm_rec = mpsfm_rec
        self._triangulator = IncrementalTriangulator(correspondences_graph, self.mpsfm_rec.rec, self.mpsfm_rec.obs)

        self.options = IncrementalTriangulatorOptions(
            **{
                k: v
                for k, v in self.conf.colmap_options.items()
                if k in set(IncrementalTriangulatorOptions().todict().keys())
            }
        )

    def triangulate_image(self, *args, **kwargs) -> bool:
        """Triangulate image with the given image id."""
        return self._triangulate_image(*args, **kwargs)

    def _lift_best(self):
        return self.conf.lift_best_candidate is True and self.conf.depth_factor == "maxmix"

    def _pick_lift(self, limid, ptid, xy, d, xyz, imids, ptids, cams_from_world, decisions):
        """At a two-mode keypoint, the lift from the first or the second mode, whichever the track's other views
        reproject better; the first mode is the read xyz unless the fit is free (mixture_pin false)."""
        image = self.mpsfm_rec.images[limid]
        d_alt = image.depth.second_mode_at_kps(np.array([ptid]))
        if d_alt is None or np.isnan(d_alt[0]):
            return xyz
        d0 = image.depth.first_mode_at_kps(np.array([ptid]))
        camera = self.mpsfm_rec.rec.cameras[image.camera_id]
        ray = np.concatenate([camera.cam_from_img(xy), np.ones((xy.shape[0], 1))], -1)
        alt = image.cam_from_world.inverse() * (ray * d_alt[:, None])
        first = xyz if np.isnan(d0[0]) else image.cam_from_world.inverse() * (ray * d0[:, None])
        views = [
            (P.matrix(), self.mpsfm_rec.rec.cameras[self.mpsfm_rec.images[i].camera_id].calibration_matrix(),
             np.array(self.mpsfm_rec.images[i].points2D[p].xy))
            for i, p, P in zip(imids, ptids, cams_from_world)
            if i != limid
        ]
        pick, err = lift_choice(np.vstack([first[0], alt[0]]), views)
        err_read = err[0] if first is xyz else lift_choice(np.vstack([xyz[0], xyz[0]]), views)[1][0]
        scale = image.depth.scale
        d_first = d[0, 0] if np.isnan(d0[0]) else d0[0]
        decisions.append((limid, ptid, d[0, 0] / scale, d_alt[0] / scale, err_read, err[1], len(views), pick,
                          d_first / scale, err[0]))
        return alt if pick else first

    @staticmethod
    def _dump_lifts(place, decisions):
        if decisions and diag.enabled():
            cols = np.array(decisions, dtype=float).T
            # picked: 0 the first candidate offered (mode0: the read unless the fit is free), 1 the second mode
            names = ("imid", "p2d", "read", "mode2", "err_read", "err_mode2", "n_views", "picked")
            names += ("mode0", "err_mode0")
            diag.dump(f"lift_{place}", **dict(zip(names, cols)))

    def _triangulate_image(self, imid, **kwargs) -> bool:
        in3D = set(self.mpsfm_rec.points3D.keys())
        decisions = []
        self._triangulator.triangulate_image(self.options, imid)
        if self.conf.lift_low_parallax:
            diff3D = np.array(list(set(self.mpsfm_rec.points3D.keys()) - in3D))
            if len(diff3D) == 0:
                return True
            risky_mask = self.mpsfm_rec.find_points3D_with_small_triangulation_angle(
                min_angle=self.conf.hard_angle, point3D_ids=diff3D
            )
            diff3D = diff3D[risky_mask]
            for point3D_id in diff3D:
                point3D = self.mpsfm_rec.points3D[point3D_id]
                imids = [el.image_id for el in point3D.track.elements]
                ptids = [el.point2D_idx for el in point3D.track.elements]
                cams_from_world = [self.mpsfm_rec.images[imid].cam_from_world for imid in imids]

                self.mpsfm_rec.obs.delete_point3D(point3D_id)
                for liftid, limid in enumerate(imids):
                    if self.mpsfm_rec.images[limid].depth.activated:
                        lift_image = self.mpsfm_rec.images[limid]
                        xy = np.array([self.mpsfm_rec.images[limid].points2D[ptids[liftid]].xy])
                        valid = self.mpsfm_rec.images[limid].depth.valid_at_kps(xy)
                        if not valid[0]:
                            continue
                        d = self.mpsfm_rec.images[limid].depth.data_at_kps(xy)[:, None]

                        lift_camera = self.mpsfm_rec.rec.cameras[lift_image.camera_id]
                        xyz = lift_image.cam_from_world.inverse() * (
                            np.concatenate([lift_camera.cam_from_img(xy), np.ones((xy.shape[0], 1))], -1) * d
                        )
                        if self._lift_best():
                            xyz = self._pick_lift(
                                limid, ptids[liftid], xy, d, xyz, imids, ptids, cams_from_world, decisions
                            )

                        track = pycolmap.Track()
                        for imid_, ptid, cam_from_world in zip(imids, ptids, cams_from_world):
                            if has_point_positive_depth(cam_from_world.matrix(), xyz):
                                track.add_element(imid_, ptid)
                        self.mpsfm_rec.obs.add_point3D(xyz[0], track)
                        break
            self._dump_lifts("triangulate", decisions)

        return True

    def complete_image(self, imid):
        return self._triangulator.complete_image(self.options, imid)

    def complete_all_tracks(self):
        return self._triangulator.complete_all_tracks(self.options)

    def complete_tracks(self, points3D):
        return self._triangulator.complete_tracks(self.options, points3D)

    def merge_tracks(self, points3D):
        return self._triangulator.merge_tracks(self.options, points3D)

    def merge_all_tracks(self):
        return self._triangulator.merge_all_tracks(self.options)

    def retriangulate(self):
        colmap_options = dict(self.conf.colmap_options)  # copy to avoid modifying the original
        colmap_options["ignore_two_view_tracks"] = self.conf.re_ignore_two_view_tracks

        if self.conf.new_retry_nbatch is not None:
            risky_imids = []
            for imid in list(self.mpsfm_rec.registered_images):
                p3d = set(self.mpsfm_rec.images[imid].point3D_ids()) - {18446744073709551615}
                nsafe = (np.array([len(self.mpsfm_rec.points3D[p].track.elements) for p in p3d]) > 2).sum()
                self.log(f"Image {imid} has {nsafe} points with track length > 2", level=3)
                if nsafe < self.conf.nsafe_threshold:
                    risky_imids.append(imid)
            expanded_risky_imids = []
            for imid in risky_imids:
                expanded_risky_imids.append(self.mpsfm_rec.find_local_bundle_ids(imid, self.conf.new_retry_nbatch))
            expanded_risky_imids = sum(expanded_risky_imids, [])
            risky_imids = risky_imids + expanded_risky_imids
        else:
            risky_imids = []
        self.log("safe iamges:", set(self.mpsfm_rec.registered_images) - set(risky_imids), level=3)
        self.log("risky images:", risky_imids, level=3)
        out = self._triangulator.retriangulate(self.options, set(risky_imids))  # Pass the set of image IDs to ignore

        p3ds = np.array(list(self.mpsfm_rec.points3D.keys()))
        risky_mask = self.mpsfm_rec.find_points3D_with_small_triangulation_angle(
            min_angle=self.conf.retri_min_angle, point3D_ids=p3ds
        )
        risky_p3ds = p3ds[risky_mask]

        ids = []
        count = 0
        decisions = []
        for point3D_id in risky_p3ds:
            point3D = self.mpsfm_rec.points3D[point3D_id]
            imids = [el.image_id for el in point3D.track.elements]
            ptids = [el.point2D_idx for el in point3D.track.elements]
            cams_from_world = [self.mpsfm_rec.images[imid].cam_from_world for imid in imids]

            self.mpsfm_rec.obs.delete_point3D(point3D_id)
            for liftid, imid in enumerate(imids):
                if self.mpsfm_rec.images[imid].depth.activated:
                    lift_image = self.mpsfm_rec.images[imid]
                    xy = np.array([self.mpsfm_rec.images[imid].points2D[ptids[liftid]].xy])
                    valid = self.mpsfm_rec.images[imid].depth.valid_at_kps(xy)
                    if not valid[0]:
                        continue
                    d = self.mpsfm_rec.images[imid].depth.data_at_kps(xy)[:, None]

                    lift_camera = self.mpsfm_rec.rec.cameras[lift_image.camera_id]
                    xyz = lift_image.cam_from_world.inverse() * (
                        np.concatenate([lift_camera.cam_from_img(xy), np.ones((xy.shape[0], 1))], -1) * d
                    )
                    if self._lift_best():
                        xyz = self._pick_lift(
                            imid, ptids[liftid], xy, d, xyz, imids, ptids, cams_from_world, decisions
                        )

                    track = pycolmap.Track()
                    for imid_, ptid, cam_from_world in zip(imids, ptids, cams_from_world):
                        if has_point_positive_depth(cam_from_world.matrix(), xyz):
                            track.add_element(imid_, ptid)
                    pts3didx = self.mpsfm_rec.obs.add_point3D(xyz[0], track)
                    ids.append(pts3didx)
                    count += 1
                    break
        self._dump_lifts("retriangulate", decisions)

        return out

    def complete_and_merge_all_tracks(self) -> int:
        """Completes and merges all tracks in recosntruction"""
        num_completed = self.complete_all_tracks()
        num_merged = self.merge_all_tracks()
        return num_completed + num_merged

    def complete_and_merge_tracks(self, points3D) -> int:
        """Completes and merges tracks of sepcific 3d points"""
        num_completed = self.complete_tracks(points3D)
        num_merged = self.merge_tracks(points3D)
        return num_completed + num_merged
