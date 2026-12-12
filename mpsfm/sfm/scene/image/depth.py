"""Moudle for depth class"""

import cv2
import numpy as np

from mpsfm.baseclass import BaseClass
from mpsfm.sfm.scene.image.mixins.priorutils import PriorUtils
from mpsfm.sfm.scene.image.mixture import fit_hole_modes, fit_mixture, fit_mixture_components
from mpsfm.sfm.scene.image.utils import get_continuity_mask


class Depth(BaseClass, PriorUtils):
    """Class for image depth."""

    hole_modes = None  # per keypoint: candidates fitted for a keypoint without a valid read (mixture_holes)

    default_conf = {
        "inherent_noise": 0.02,
        "std_multiplier": 1,
        "lc_std_multiplier": 10,
        "prior_std_multiplier": 3.33,
        "max_std": None,
        "use_continuity": True,
        "depth_lim": None,
        "fixed_uncertainty_val": 0.03,
        "fixed_uncertainty": False,
        "fill": True,
        "prior_uncertainty": True,  # uncertainties predicted by the model
        "flip_consistency": False,  # uncertainties via computing difference between the depth estimates of
        # the image and the flipped image
        "depth_uncertainty": 0.0263,  # uncertainty created by multiplying the depth by a constant
        # K=2 patch-GMM mixtures at keypoints for the max-mixture depth factor
        "mixture": False,
        "mixture_method": "em",  # [em, components]
        "mixture_radius": 6,  # patch radius in depth-map pixels
        "mixture_wmin": 0.05,
        "mixture_sig_floor": 0.05,  # log-sigma floor (~5% relative)
        "mixture_sep_min": 0.1,  # min mode separation in log depth (~10%)
        "mixture_em_iters": 30,
        "mixture_contour_dilation": 1,  # ramp-pixel exclusion band (components)
        "mixture_uniform_weights": True,
        # em only: mode 0 pinned to the read; False fits both modes (mode 0 started at the read), and the factor's two
        # candidates are then the fitted clusters while lifting, the per-image scale and the dumps' obs_depths keep
        # the read
        "mixture_pin": True,
        # keypoints without a valid read get candidates from the valid cells of their fitting disk, used only by the
        # max-mixture factor in bundle adjustment; registration lifting, the per-image scale estimate, the truncation
        # multiplier and the triangulator keep using valid reads only
        "mixture_holes": False,
        "verbose": 0,
    }

    def _init(self, depth_dict, camera, kps, mask=None, **kwargs):
        self.kps = kps
        self.camera = camera

        self.scale = 1
        self.shift = 0
        self.activated = False

        variances = []
        mews = []
        if self.conf.flip_consistency and not self.conf.prior_uncertainty:  # just loop consistency
            assert "depth2" in depth_dict, "Second depth must be provided for loop consistency"
            mews.append((depth_dict["depth2"] + depth_dict["depth"]) / 2)
            variances.append((depth_dict["depth"] - depth_dict["depth2"]) ** 2)
        elif self.conf.flip_consistency:  # both loop consistency and prior uncertainty
            assert (
                "depth_variance" in depth_dict
            ), "Variance must be provided for prior uncertainty. Force reextraction of mono-prior"
            mews += [depth_dict["depth"], depth_dict["depth2"]]
            variances += [depth_dict["depth_variance"], depth_dict["depth_variance2"]]
        elif self.conf.prior_uncertainty:
            assert "depth_variance" in depth_dict, "Variance must be provided for prior uncertainty"
            mews.append(depth_dict["depth"])
            variances.append(depth_dict["depth_variance"])
        else:
            mews.append(depth_dict["depth"])
        valid_mask = depth_dict["depth"] > 0
        if "valid" in depth_dict:
            valid_mask *= depth_dict["valid"]
        if "valid2" in depth_dict:
            valid_mask *= depth_dict["valid2"]
        if self.conf.use_continuity:
            continuity_mask = get_continuity_mask(depth_dict["depth"])

            if "depth2" in depth_dict:
                continuity_mask *= get_continuity_mask(depth_dict["depth2"])
        if len(mews) > 1:
            self.data_prior = np.sum(mewi / (vari + 1e-6) for mewi, vari in zip(mews, variances)) / (
                np.sum(1 / (vari + 1e-6) for vari in variances) + 1e-6
            )
        else:
            self.data_prior = mews[0]

        if self.conf.depth_uncertainty is not None:
            new_var = []
            if self.conf.prior_uncertainty:
                for mewi, vari in zip(mews, variances):
                    new_var.append(
                        np.maximum(vari * self.conf.prior_std_multiplier**2, (mewi * self.conf.depth_uncertainty) ** 2)
                    )
                if len(new_var) > 1:
                    self.uncertainty = 1 / (np.sum(1 / (vari + 1e-6) for vari in new_var) + 1e-6)
                else:
                    self.uncertainty = new_var[0]
            else:
                self.uncertainty = (self.data_prior * self.conf.depth_uncertainty) ** 2
        elif self.conf.flip_consistency:
            self.uncertainty = (
                1 / (np.sum(1 / (vari + 1e-6) for vari in variances) + 1e-6)
            ) * self.conf.prior_std_multiplier**2
        elif self.conf.fixed_uncertainty:
            self.uncertainty = np.ones_like(mews[0]) * self.conf.fixed_uncertainty_val * self.conf.std_multiplier**2
        else:
            assert len(variances) == 1, "Only one variance is supported for now"
            self.uncertainty = variances[0]

        self.uncertainty = self.uncertainty.clip(
            self.conf.inherent_noise**2, self.conf.max_std if self.conf.max_std is None else self.conf.max_std**2
        )
        self.uncertainty = self.uncertainty * (self.conf.std_multiplier**2)

        if camera.int_height != self.data_prior.shape[0] or camera.int_width != self.data_prior.shape[1]:
            self.data_prior = cv2.resize(self.data_prior, (camera.int_width, camera.int_height))
            self.uncertainty = cv2.resize(self.uncertainty, (camera.int_width, camera.int_height))
            valid_mask = cv2.resize(valid_mask.astype(float), (camera.int_width, camera.int_height)) == 1
            if self.conf.use_continuity:
                self.continuity_mask = (
                    cv2.resize(continuity_mask.astype(float), (camera.int_width, camera.int_height)) == 1
                )

        if mask is not None and self.uncertainty is not None:
            if mask.shape != self.uncertainty.shape:
                mask = (
                    cv2.resize(mask.astype(np.float32), self.uncertainty.shape[::-1], interpolation=cv2.INTER_NEAREST)
                    > 0.5
                )
            valid_mask *= mask
        self.uncertainty[~valid_mask] = 1e6
        self.valid = valid_mask
        zero_depth_mask = self.data_prior == 0
        self.data_prior[zero_depth_mask] = 0.1
        self.valid[zero_depth_mask] = False

        if self.conf.depth_lim is not None:
            self.valid[self.data_prior > self.conf.depth_lim] = False

        self.uncertainty_update = self.uncertainty_at_kps(kps)
        self.mixture = None
        if self.conf.mixture:
            self._fit_mixture()

    def _fit_mixture(self):
        """Fits K=2 patch-GMM mixtures at keypoints on the (unscaled) prior.
        Candidates are keypoints with a depth discontinuity within the patch;
        the rest keep a degenerate unimodal-equivalent stack."""
        kps_scaled = self.kps * np.array([self.camera.sx, self.camera.sy])
        radius = self.conf.mixture_radius
        continuity = getattr(self, "continuity_mask", None)
        if continuity is not None:
            # candidate = any discontinuity within the patch disk
            kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
            ambiguous = cv2.dilate((~continuity).astype(np.uint8), kernel) > 0
            h, w = ambiguous.shape
            u = np.clip(np.floor(kps_scaled[:, 0]).astype(np.int64), 0, w - 1)
            v = np.clip(np.floor(kps_scaled[:, 1]).astype(np.int64), 0, h - 1)
            candidates = ambiguous[v, u]
        else:
            candidates = np.ones(len(self.kps), dtype=bool)
        candidates &= self.valid_at_kps(self.kps)

        common = dict(
            radius=radius,
            wmin=self.conf.mixture_wmin,
            sig_floor=self.conf.mixture_sig_floor,
            sep_min=self.conf.mixture_sep_min,
            uniform_weights=self.conf.mixture_uniform_weights,
        )
        if self.conf.mixture_method == "components" and continuity is not None:
            modes, weights, sigmas = fit_mixture_components(
                self.data_prior,
                self.uncertainty,
                self.valid,
                continuity,
                kps_scaled,
                self.data_prior_at_kps(self.kps),
                candidates,
                contour_dilation=self.conf.mixture_contour_dilation,
                **common,
            )
        else:
            if self.conf.mixture_method == "components":
                print("WARNING: no continuity mask available, falling back to EM mixture fit")
            modes, weights, sigmas = fit_mixture(
                self.data_prior,
                self.uncertainty,
                self.valid,
                kps_scaled,
                self.data_prior_at_kps(self.kps),
                candidates,
                em_iters=self.conf.mixture_em_iters,
                pin=self.conf.mixture_pin,
                **common,
            )
        if self.conf.mixture_holes:
            holes = ~self.valid_at_kps(self.kps)
            hm, hw, hs, has = fit_hole_modes(
                self.data_prior,
                self.uncertainty,
                self.valid,
                kps_scaled,
                holes,
                radius,
                self.conf.mixture_wmin,
                self.conf.mixture_sig_floor,
                self.conf.mixture_sep_min,
            )
            rows = np.flatnonzero(holes)[has]
            modes[rows], weights[rows], sigmas[rows] = hm[has], hw[has], hs[has]
            self.hole_modes = np.zeros(len(self.kps), bool)
            self.hole_modes[rows] = True
        self.set_mixture(modes, weights, sigmas)
        self.log(f"Mixture fitted at {candidates.sum()}/{len(candidates)} candidate kps", level=1)

    def set_mixture(self, modes, weights, sigmas):
        """Per-keypoint depth mixture, each (num_kps, K): mode depths in the
        current (scaled) linear depth units, mode weights, and log-space stds.
        Modes are rescaled alongside data_prior (see _rescale_prior and
        reset); log-space sigmas and weights are scale-invariant."""
        assert modes.shape == weights.shape == sigmas.shape
        assert len(modes) == len(self.kps)
        self.mixture = {"modes": modes, "weights": weights, "sigmas": sigmas}

    def mixture_at_kps(self, pt2D_ids):
        """Returns (modes, weights, sigmas) stacks at the given keypoint ids,
        or None if no mixture was set."""
        if self.mixture is None:
            return None
        return (
            self.mixture["modes"][pt2D_ids],
            self.mixture["weights"][pt2D_ids],
            self.mixture["sigmas"][pt2D_ids],
        )

    def second_mode_at_kps(self, pt2D_ids):
        """Depth of the second mixture mode at the given keypoint ids, nan
        where there is none. None if no mixture was set."""
        if self.mixture is None:
            return None
        modes = self.mixture["modes"][pt2D_ids]
        d = modes[:, 1].copy()
        d[np.abs(np.log(modes[:, 1].clip(1e-6, None)) - np.log(modes[:, 0].clip(1e-6, None))) <= 1e-9] = np.nan
        if self.hole_modes is not None:
            d[self.hole_modes[pt2D_ids]] = np.nan  # hole candidates are for bundle adjustment only
        return d

    def first_mode_at_kps(self, pt2D_ids):
        """Depth of the first mixture mode at the given keypoint ids where it is fitted (mixture_pin false) and a
        second mode exists, nan elsewhere (the read is the first candidate there). None if no mixture was set."""
        d = self.second_mode_at_kps(pt2D_ids)
        if d is None:
            return None
        d0 = np.full(len(d), np.nan)
        if not self.conf.mixture_pin:  # a pinned first mode is the read
            has = ~np.isnan(d)
            d0[has] = self.mixture["modes"][np.asarray(pt2D_ids)[has], 0]
        return d0

    def reset(self):
        """Reset the depth class to its initial state."""
        self.data_prior /= self.scale
        self.uncertainty /= self.scale**2
        self.uncertainty_update = self.uncertainty_at_kps(self.kps)
        if self.mixture is not None:
            self.mixture["modes"] = self.mixture["modes"] / self.scale
        self.scale = 1
        self.shift = 0
        self.activated = False
        self.data = None
