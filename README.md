# ComfyUI Setting Sheet Layout

These nodes make a top-down floor plan and a 360 degree line layout from one 360 degree image of a room.

## Nodes

| Node | Function |
|---|---|
| Setting Sheet Detect Prompt | Gives the text prompt for the vision model. |
| Setting Sheet Layout | Changes the image boxes into room coordinates. It draws the plan and the 360 degree layout. |

The nodes use only NumPy and PyTorch. ComfyUI includes these libraries. The nodes operate on the CPU. CUDA and OpenGL are not necessary.

## Install

1. Go to the `ComfyUI/custom_nodes` folder.
2. Clone this repository into that folder.
3. Start ComfyUI again.

For a container deployment, add the clone step to the image build. Then deploy the image again.

## Connect the nodes

1. Add a `Load Image` node. Load a 360 degree equirectangular image (2:1).
2. Add a `Load CLIP` node. Select a Qwen3-VL 8B text encoder.
3. Add a `Generate Text` (`TextGenerate`) node. Connect the CLIP and the image.
4. Connect `Setting Sheet Detect Prompt` to the `prompt` input.
5. Set the maximum length to 1500. Set the sampling mode to off.
6. Connect the generated text to `Setting Sheet Layout`.
7. Set the room dimensions and the camera height.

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
- The camera is at the centre of the room.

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
