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
        }}

    def run(self, detections, room_width, room_depth, room_height, camera_height):
        found = layout.parse(detections)
        if not found:
            raise ValueError("No boxes found in the detections text: " + detections[:200])
        height = min(camera_height, room_height - 0.1)
        objects = layout.solve(found, room_width, room_depth, room_height, height)
        plan = layout.render_plan(objects, room_width, room_depth)
        lines = layout.render_360(objects, room_width, room_depth, room_height, height)
        return (to_image(plan), to_image(lines), layout.report(objects),
                layout.describe(objects))


NODE_CLASS_MAPPINGS = {
    "SettingSheetDetectPrompt": SettingSheetDetectPrompt,
    "SettingSheetLayout": SettingSheetLayout,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SettingSheetDetectPrompt": "Setting Sheet Detect Prompt",
    "SettingSheetLayout": "Setting Sheet Layout",
}
