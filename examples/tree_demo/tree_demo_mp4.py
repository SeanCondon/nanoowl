# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import asyncio
import argparse
from aiohttp import web, WSCloseCode
import logging
import weakref
import cv2
import time
import PIL.Image
from typing import Dict, Any
from nanoowl.tree import Tree
from nanoowl.tree_predictor import (
    TreePredictor
)
from nanoowl.tree_drawing import draw_tree_output
from nanoowl.owl_predictor import OwlPredictor


def cv2_to_pil(image: cv2.Mat) -> PIL.Image.Image:
    """Converts a BGR OpenCV image to an RGB PIL Image."""
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return PIL.Image.fromarray(image)


async def handle_index_get(request: web.Request):
    logging.info("Serving index.html")
    return web.FileResponse("./index.html")


async def websocket_handler(request: web.Request):
    app_state = request.app['app_state']
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    logging.info("Websocket connected.")
    request.app['websockets'].add(ws)

    try:
        async for msg in ws:
            logging.info("Received message from websocket.")
            if "prompt" in msg.data:
                header, prompt = msg.data.split(":", 1)
                logging.info(f"Received prompt: {prompt}")
                try:
                    tree = Tree.from_prompt(prompt)
                    predictor = app_state['predictor']
                    clip_encodings = predictor.encode_clip_text(tree)
                    owl_encodings = predictor.encode_owl_text(tree)
                    app_state['prompt_data'] = {
                        "tree": tree,
                        "clip_encodings": clip_encodings,
                        "owl_encodings": owl_encodings
                    }
                    logging.info(f"Successfully set new prompt tree.")
                except Exception:
                    logging.exception("Failed to process prompt.")
    finally:
        request.app['websockets'].discard(ws)
        logging.info("Websocket disconnected.")

    return ws


async def on_shutdown(app: web.Application):
    for ws in set(app['websockets']):
        await ws.close(code=WSCloseCode.GOING_AWAY,
                       message='Server shutdown')


async def detection_loop(app: web.Application):
    loop = asyncio.get_running_loop()
    args = app['args']
    app_state = app['app_state']

    logging.info(f"Opening video file: {args.video_file}")
    camera = cv2.VideoCapture(args.video_file)

    if not camera.isOpened():
        logging.error(f"Error: Could not open video file '{args.video_file}'")
        return

    # Get video properties for FPS throttling
    fps = camera.get(cv2.CAP_PROP_FPS)
    # If FPS is 0 (e.g., from a bad file), default to 30
    frame_delay = 1.0 / fps if fps > 0 else 1.0 / 30.0
    logging.info(f"Video FPS: {fps:.2f}, Frame delay: {frame_delay:.3f}s")

    def _read_and_process_frame() -> (bool, bytes):
        re, image = camera.read()

        # If looping is enabled and video ends, reset to the beginning
        if not re and args.loop:
            logging.info("Video ended. Looping...")
            camera.set(cv2.CAP_PROP_POS_FRAMES, 0)
            re, image = camera.read()

        if not re:
            return False, None

        prompt_data = app_state.get('prompt_data')
        if prompt_data:
            image_pil = cv2_to_pil(image)
            detections = app_state['predictor'].predict(
                image_pil,
                tree=prompt_data['tree'],
                clip_text_encodings=prompt_data['clip_encodings'],
                owl_text_encodings=prompt_data['owl_encodings']
            )
            image = draw_tree_output(image, detections, prompt_data['tree'])

        image_jpeg = bytes(
            cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, args.image_quality])[1]
        )
        return True, image_jpeg

    while True:
        # Run blocking CV2 code in a separate thread to not block the event loop
        re, image_jpeg = await loop.run_in_executor(None, _read_and_process_frame)

        if not re:
            logging.info("Video processing finished.")
            break

        # Send frame to all connected clients
        for ws in app["websockets"]:
            await ws.send_bytes(image_jpeg)

        # Wait to maintain original video framerate
        await asyncio.sleep(frame_delay)

    camera.release()
    logging.info("Video source released.")


async def run_detection_loop_ctx(app: web.Application):
    """Context manager to run the detection loop as a background task."""
    task = asyncio.create_task(detection_loop(app))
    yield
    logging.info("Shutting down detection loop...")
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        logging.info("Detection loop successfully cancelled.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NanoOWL Tree Demo with video file input.")
    parser.add_argument("image_encode_engine", type=str, help="Path to the TensorRT image encoder engine.")
    parser.add_argument("--video_file", type=str, required=True, help="Path to the input MP4 video file.")
    parser.add_argument("--loop", action="store_true", help="Loop the video file when it ends.")
    parser.add_argument("--image_quality", type=int, default=50, help="JPEG quality for streaming (1-100).")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    app = web.Application()

    # Store shared state and config in the app object, avoiding globals
    app['args'] = args
    app['websockets'] = weakref.WeakSet()
    app['app_state'] = {
        "predictor": TreePredictor(
            owl_predictor=OwlPredictor(
                image_encoder_engine=args.image_encode_engine
            )
        ),
        "prompt_data": None
    }

    app.router.add_get("/", handle_index_get)
    app.router.add_route("GET", "/ws", websocket_handler)
    app.on_shutdown.append(on_shutdown)
    app.cleanup_ctx.append(run_detection_loop_ctx)

    web.run_app(app, host=args.host, port=args.port)
