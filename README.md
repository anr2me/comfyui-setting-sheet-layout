# ComfyUI Setting Sheet Layout

These nodes make a top-down floor plan and a 360 degree line layout from one 360 degree image of a room, or a normal camera view from 360 degree panorama view.

## Nodes

| Node | Function |
|---|---|
| Setting Sheet Detect Prompt | Gives the text prompt for the vision model. |
| Setting Sheet Layout | Changes the image boxes into room coordinates. It draws the plan and the 360 degree layout. |
| Setting Sheet SAM Boxes | Changes SAM 3.1 boxes into the detections text. |
| Setting Sheet Edge Mask | Makes a repaint mask for the objects that the reference frame cuts. |
| Setting Sheet Panorama View | Makes a normal camera view from a 360 degree image. |

The nodes use only NumPy and PyTorch. ComfyUI includes these libraries. The nodes operate on the CPU. CUDA and OpenGL are not necessary.

## Install

1. Go to the `ComfyUI/custom_nodes` folder.
2. Clone this repository into that folder.
3. Start ComfyUI again.

For a container deployment, add the clone step to the image build. Then deploy the image again.

## Connect the nodes

1. Add a `Load Image` node. Load a 360 degree equirectangular image (2:1).
2. Add a `Load CLIP` node. Select a vision model (ie. Qwen3.5 9B or Qwen3-VL 8B text encoder).
3. Add a `Generate Text` (`TextGenerate`) node. Connect the CLIP and the image.
4. Connect `Setting Sheet Detect Prompt` to the `prompt` input.
5. Set the maximum length to 1500. Set the sampling mode to off.
6. Connect the generated text to `Setting Sheet Layout`.
7. Set the room dimensions and the camera height.

**Note:** Qwen3-VL 8B might stuck with loop issue quite often.

## Use SAM 3.1 for detection

Use this method in place of the Qwen3-VL text steps.

1. Load a SAM 3.1 checkpoint.
2. Add one SAM 3 detect node for each object type. Examples are `stool` and `round table`.
3. Connect the `bboxes` output to `Setting Sheet SAM Boxes`.
4. Connect the image that you examined to the `image` input.
5. Set the `label` to the object type.
6. To add more object types, connect the `detections` output to the `previous` input of the next node.
7. Connect the last `detections` output to `Setting Sheet Layout`.

SAM 3.1 finds only the object types that you give to it.

The plan draws labels with `round`, `stool`, `barrel`, `globe` or `basket` as circles.

## Repaint objects that the frame cuts

A reference image can show only a part of an object at its edge. An outpaint keeps that part, which can cause artifacts.

1. Run a SAM 3 detect node on the reference image. Set `individual_masks` to on.
2. Connect the `masks` output to `Setting Sheet Edge Mask`.
3. Project the `repaint` mask to the 360 canvas together with the reference.
4. Add the projected mask to the outpaint mask.

The node selects each object that touches the frame. The full render then paints the complete object.

## Make camera views

Use a camera view as a reference image for a video model.

1. Connect the panorama to `Setting Sheet Panorama View`.
2. Set `yaw` to the view direction. 0 is the image centre. 90 is east. -90 is west. 180 is behind.
3. Set `pitch`. A positive value looks up.
4. Set `fov`, the horizontal field of view. A small value zooms in.
5. Set `width` and `height`.

For more views, add one node for each view.

A view cannot show more detail than the panorama. A view with `fov` 75 uses
approximately 427 columns of a 2048 pixel wide panorama.

## Outputs

| Output | Use |
|---|---|
| `plan` | Colored floor plan, 512 x 640. Use it as the image-to-image source. |
| `layout_360` | White lines on black, 1280 x 640. Use it as the ControlNet image. |
| `report` | The position and size of each object, in metres. Examine it before you render. |
| `directions` | The direction of each object. Add it to the panorama prompt. |

## Coordinates

- The centre of the image is north. The top of the plan is north.
- `x` increases to the east. `y` increases to the north.
- The camera is at the centre of the room by default.

## Move the camera

Use this when the room is not the same depth in front of the camera and behind it.

1. Estimate the distance to the front wall (F) and to the back wall (B).
2. Set `room_depth` to F + B.
3. Set `camera_y` to (B - F) / 2. A negative value moves the camera to the south.

For the side walls, set `room_width` to L + R and set `camera_x` to (L - R) / 2.

Set `show_camera` to on to draw the camera position on the plan.

The node keeps the camera a minimum of 0.3 m from each wall.

## Limits

- The input must be a 360 degree image. A normal perspective painting gives incorrect positions.
- The positions and sizes are estimates. An incorrect camera height changes all distances.
- The depth of each object comes from a default value for its label.
- All boxes align with the walls. The nodes do not find the rotation of an object.
- The vision model can miss objects or give them incorrect labels.
- The layout node removes duplicate boxes. If one label occurs more than 8 times, the node keeps one box.
- Examine the `report` output. A removed duplicate can be a real object.
- An object that crosses the left or right image edge can appear two times.
- The nodes do not make prop images or prop captions.
