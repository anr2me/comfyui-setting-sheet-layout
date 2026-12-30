import numpy as np
import torch

from . import layout


def to_image(array):
    return torch.from_numpy(array.astype(np.float32) / 255.0).unsqueeze(0)


class SettingSheetDetectPrompt:
    CATEGORY = "setting sheet"
    FUNCTION = "run"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def run(self):
        return (layout.DETECT_PROMPT,)


class SettingSheetLayout:
    CATEGORY = "setting sheet"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("plan", "layout_360", "report", "directions")

    @classmethod
    def INPUT_TYPES(cls):
        def metres(value, low, high):
            return ("FLOAT", {"default": value, "min": low, "max": high, "step": 0.05})

        return {"required": {
            "detections": ("STRING", {"multiline": True, "forceInput": True}),
            "room_width": metres(4.0, 1.0, 30.0),
            "room_depth": metres(5.0, 1.0, 30.0),
            "room_height": metres(3.0, 2.0, 10.0),
            "camera_height": metres(1.6, 0.3, 5.0),
        }, "optional": {
            "camera_x": metres(0.0, -15.0, 15.0),
            "camera_y": metres(0.0, -15.0, 15.0),
            "show_camera": ("BOOLEAN", {"default": False}),
        }}

    def run(self, detections, room_width, room_depth, room_height, camera_height,
            camera_x=0.0, camera_y=0.0, show_camera=False):
        found = layout.parse(detections)
        if not found:
            raise ValueError("No boxes found in the detections text: " + detections[:200])
        height = min(camera_height, room_height - 0.1)
        objects = layout.solve(found, room_width, room_depth, room_height, height,
                               camera_x, camera_y)
        plan = layout.render_plan(objects, room_width, room_depth,
                                  camera=(camera_x, camera_y) if show_camera else None)
        lines = layout.render_360(objects, room_width, room_depth, room_height, height,
                                  cam_x=camera_x, cam_y=camera_y)
        return (to_image(plan), to_image(lines), layout.report(objects),
                layout.describe(objects))


class SettingSheetSamBoxes:
    CATEGORY = "setting sheet"
    FUNCTION = "run"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("detections",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "bboxes": ("BOUNDING_BOX", {"forceInput": True}),
                "image": ("IMAGE",),
                "label": ("STRING", {"default": "stool"}),
                "min_score": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0,
                                        "step": 0.01}),
            },
            "optional": {"previous": ("STRING", {"forceInput": True})},
        }

    def run(self, bboxes, image, label, min_score, previous=""):
        _, height, width, _ = image.shape
        return (layout.from_boxes(bboxes, label, width, height, min_score, previous),)


class SettingSheetEdgeMask:
    CATEGORY = "setting sheet"
    FUNCTION = "run"
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("repaint",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "masks": ("MASK",),
                "inset": ("FLOAT", {"default": 0.01, "min": 0.0, "max": 0.2,
                                    "step": 0.005}),
                "expand": ("INT", {"default": 8, "min": 0, "max": 128}),
            },
            "optional": {"previous": ("MASK",)},
        }

    def run(self, masks, inset, expand, previous=None):
        array = masks.cpu().numpy()
        if array.ndim == 2:
            array = array[None]
        out = layout.edge_mask(array, inset=inset, expand=expand)
        if previous is not None:
            out = out | (previous.cpu().numpy()[0] > 0.5)
        return (torch.from_numpy(out.astype(np.float32)).unsqueeze(0),)


class SettingSheetPanoramaView:
    CATEGORY = "setting sheet"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("view",)

    @classmethod
    def INPUT_TYPES(cls):
        def number(value, low, high, step):
            return ("FLOAT", {"default": value, "min": low, "max": high, "step": step})

        def size(value):
            return ("INT", {"default": value, "min": 64, "max": 4096, "step": 16})

        return {"required": {
            "panorama": ("IMAGE",),
            "yaw": number(0.0, -180.0, 180.0, 1.0),
            "pitch": number(0.0, -80.0, 80.0, 1.0),
            "fov": number(75.0, 20.0, 120.0, 1.0),
            "width": size(1280),
            "height": size(720),
        }}

    def run(self, panorama, yaw, pitch, fov, width, height):
        views = [layout.camera_view(image.cpu().numpy(), yaw, pitch, fov, width, height)
                 for image in panorama]
        return (torch.from_numpy(np.stack(views)),)


NODE_CLASS_MAPPINGS = {
    "SettingSheetPanoramaView": SettingSheetPanoramaView,
    "SettingSheetSamBoxes": SettingSheetSamBoxes,
    "SettingSheetEdgeMask": SettingSheetEdgeMask,
    "SettingSheetDetectPrompt": SettingSheetDetectPrompt,
    "SettingSheetLayout": SettingSheetLayout,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SettingSheetPanoramaView": "Setting Sheet Panorama View",
    "SettingSheetSamBoxes": "Setting Sheet SAM Boxes",
    "SettingSheetEdgeMask": "Setting Sheet Edge Mask",
    "SettingSheetDetectPrompt": "Setting Sheet Detect Prompt",
    "SettingSheetLayout": "Setting Sheet Layout",
}
