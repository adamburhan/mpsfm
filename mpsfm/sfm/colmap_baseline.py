"""Standard COLMAP on the pipeline's cached features, matches and pairs: the no-depth arm (`baseline: colmap`)."""

import shutil
from copy import deepcopy

import numpy as np
import pycolmap
from omegaconf import OmegaConf

from mpsfm.extraction import Extraction
from mpsfm.sfm.mapper import MpsfmMapper
from mpsfm.sfm.scene.reconstruction import MpsfmReconstruction
from mpsfm.utils.io import get_keypoints, get_matches
from mpsfm.utils.parsers import read_unique_pairs


def open_database(path):
    """Open or create a COLMAP database (Database.open in newer pycolmap, the constructor in older)."""
    try:
        return pycolmap.Database.open(str(path))
    except (AttributeError, TypeError):
        return pycolmap.Database(str(path))


def colmap_reconstruct(conf, references, cache_dir, sfm_outputs_dir, scene_parser, models):
    """Largest COLMAP model as a reconstruction holding every test-set image; unregistered ones have no pose."""
    conf = OmegaConf.merge(MpsfmMapper.default_conf, conf)
    conf.extractors.matches_mode = conf.matches_mode  # as MpsfmMapper._propagate_conf
    conf.extractors.dataset = conf.dataset
    extractor = Extraction(
        conf.extractors,
        scene_parser=scene_parser,
        models=models,
        cache_dir=cache_dir,
        sfm_outputs_dir=sfm_outputs_dir,
        references=references,
        extract=conf.extract,
    )
    if conf.pairs_type == "retrieval":
        extractor.extract_retrieval()
    extractor.extract_pairs(conf.pairs_type)
    extractor.extract_pairwise()

    out = sfm_outputs_dir / "colmap"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    db_path = out / "database.db"
    open_database(db_path).close()  # import_images needs an existing database
    camera_mode = pycolmap.CameraMode.PER_IMAGE
    pycolmap.import_images(str(db_path), str(scene_parser.rgb_dir), camera_mode, image_names=references)
    gt_ids = {im.name: imid for imid, im in scene_parser.rec.images.items()}
    db = open_database(db_path)
    db_ids, cams, kps = {}, {}, {}
    for image in db.read_all_images():
        db_ids[image.name] = image.image_id
        # same calibration as the pipeline arms, used as known (calibrated two-view geometry)
        camera = deepcopy(scene_parser.rec.cameras[scene_parser.rec.images[gt_ids[image.name]].camera_id])
        camera.camera_id = image.camera_id
        camera.has_prior_focal_length = True
        db.update_camera(camera)
        cams[image.name] = camera
        kps[image.name] = (get_keypoints(extractor.match_dirs["sfeats"], image.name) + 0.5).astype(np.float32)
        db.write_keypoints(image.image_id, kps[image.name])  # COLMAP origin, as the pipeline
    for name0, name1 in read_unique_pairs(extractor.sfm_pairs_path):
        matches, _ = get_matches(extractor.match_dirs["smatches"], name0, name1)
        matches = matches.astype(np.uint32)
        db.write_matches(db_ids[name0], db_ids[name1], matches)
        # verified here, one pair at a time: the multi-threaded verify_matches of this build aborts at random
        tvg = pycolmap.estimate_calibrated_two_view_geometry(cams[name0], kps[name0], cams[name1], kps[name1], matches)
        db.write_two_view_geometry(db_ids[name0], db_ids[name1], tvg)
    db.close()

    options = pycolmap.IncrementalPipelineOptions()
    options.min_model_size = 2  # test sets can be a handful of images
    # intrinsics fixed, as in the pipeline's registration and bundle adjustment
    options.ba_refine_focal_length = False
    options.ba_refine_extra_params = False
    options.mapper.abs_pose_refine_focal_length = False
    options.mapper.abs_pose_refine_extra_params = False
    models = pycolmap.incremental_mapping(str(db_path), str(scene_parser.rgb_dir), str(out), options=options)

    rec = MpsfmReconstruction.initialize_from_reconstruction(conf.reconstruction, scene_parser, references=references)
    if models:
        model = max(models.values(), key=lambda m: m.num_reg_images())
        for imid in model.reg_image_ids():
            gt_id = gt_ids[model.images[imid].name]
            rec.images[gt_id].cam_from_world = model.images[imid].cam_from_world
            rec.rec.register_image(gt_id)
    print(f"COLMAP registered {rec.num_reg_images()}/{rec.num_images()} images")
    return rec
