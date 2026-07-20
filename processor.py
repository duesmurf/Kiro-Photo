"""
processor.py - Image Grid & Stylized Transformation Pipeline (Components B & C)

Handles:
1. Reading all valid images from the KIRO PHOTO folder.
2. Sorting them by creation time to preserve historical order.
3. Dynamically computing a grid canvas layout and stitching images together.
4. Sending the composite grid to an image-to-image API (AWS Bedrock Stable Diffusion)
   with the "Gardens by the Bay" pastel photorealistic prompt.
5. Saving the stylized output to KIRO PHOTO/outputs/ with a timestamp.
"""

import os
import io
import json
import math
import base64
import logging
from datetime import datetime

from PIL import Image

logger = logging.getLogger(__name__)


def get_valid_images(watch_folder, valid_extensions):
    """
    Retrieve all valid image files from the watch folder (excluding outputs/).
    Returns a list of full file paths sorted by file creation time.
    """
    output_folder = os.path.join(watch_folder, "outputs")
    images = []

    for filename in os.listdir(watch_folder):
        filepath = os.path.join(watch_folder, filename)

        # Skip directories (including outputs/)
        if os.path.isdir(filepath):
            continue

        # Check extension
        _, ext = os.path.splitext(filename)
        if ext.lower() in valid_extensions:
            images.append(filepath)

    # Sort by creation time (oldest first) to preserve historical order
    images.sort(key=lambda f: os.path.getctime(f))

    return images


def compute_grid_dimensions(num_images):
    """
    Dynamically compute grid dimensions based on the number of images.
    Returns (cols, rows) tuple.

    Examples:
        2 images -> 2x1 (side by side)
        3 images -> 2x2 grid (one cell empty)
        4 images -> 2x2 grid
        5-6 images -> 3x2 grid
        7-9 images -> 3x3 grid
    """
    if num_images <= 1:
        return (1, 1)
    elif num_images == 2:
        return (2, 1)
    else:
        cols = math.ceil(math.sqrt(num_images))
        rows = math.ceil(num_images / cols)
        return (cols, rows)


def create_image_grid(image_paths, target_size=(1024, 1024)):
    """
    Stitch all images into a grid layout on a single canvas.

    Args:
        image_paths: List of paths to image files, sorted by creation time.
        target_size: Final canvas size (width, height).

    Returns:
        PIL.Image object of the composited grid.
    """
    num_images = len(image_paths)
    cols, rows = compute_grid_dimensions(num_images)

    canvas_width, canvas_height = target_size
    cell_width = canvas_width // cols
    cell_height = canvas_height // rows

    # Create a blank canvas (white background)
    canvas = Image.new("RGB", (canvas_width, canvas_height), (255, 255, 255))

    for idx, img_path in enumerate(image_paths):
        try:
            img = Image.open(img_path).convert("RGB")

            # Resize image to fit the cell while maintaining aspect ratio
            img.thumbnail((cell_width, cell_height), Image.Resampling.LANCZOS)

            # Calculate position for centering within the cell
            col = idx % cols
            row = idx // cols
            x_offset = col * cell_width + (cell_width - img.width) // 2
            y_offset = row * cell_height + (cell_height - img.height) // 2

            canvas.paste(img, (x_offset, y_offset))
            logger.info(f"  Placed image {idx + 1}/{num_images}: {os.path.basename(img_path)}")
        except Exception as e:
            logger.warning(f"  Failed to process {img_path}: {e}")
            continue

    return canvas


def send_to_bedrock(grid_image, config):
    """
    Send the composite grid image to AWS Bedrock Stable Diffusion
    for image-to-image stylized transformation.

    Args:
        grid_image: PIL.Image of the composited grid.
        config: Full configuration dictionary.

    Returns:
        PIL.Image of the stylized output, or None on failure.
    """
    import boto3

    api_config = config["api"]
    gen_config = config["generation"]

    # Encode the grid image to base64 PNG
    buffer = io.BytesIO()
    grid_image.save(buffer, format="PNG")
    buffer.seek(0)
    init_image_b64 = base64.b64encode(buffer.read()).decode("utf-8")

    # Create Bedrock Runtime client
    client_kwargs = {
        "service_name": "bedrock-runtime",
        "region_name": api_config.get("region", "us-east-1"),
    }

    # Use explicit credentials if provided, otherwise fall back to default chain
    if (
        api_config.get("aws_access_key_id")
        and api_config["aws_access_key_id"] != "YOUR_AWS_ACCESS_KEY_ID"
    ):
        client_kwargs["aws_access_key_id"] = api_config["aws_access_key_id"]
        client_kwargs["aws_secret_access_key"] = api_config["aws_secret_access_key"]

    client = boto3.client(**client_kwargs)

    # Build the request payload for Stable Diffusion XL on Bedrock
    payload = {
        "text_prompts": [
            {
                "text": gen_config["prompt"],
                "weight": 1.0,
            }
        ],
        "init_image": init_image_b64,
        "init_image_mode": "IMAGE_STRENGTH",
        "image_strength": 1.0 - gen_config["denoising_strength"],
        "cfg_scale": 7,
        "samples": 1,
        "steps": 50,
        "style_preset": "photographic",
        "width": gen_config.get("output_width", 1024),
        "height": gen_config.get("output_height", 1024),
    }

    logger.info(f"  Sending request to Bedrock model: {api_config['model_id']}")
    logger.info(f"  Image strength: {payload['image_strength']} (denoising: {gen_config['denoising_strength']})")

    try:
        response = client.invoke_model(
            modelId=api_config["model_id"],
            contentType="application/json",
            accept="application/json",
            body=json.dumps(payload),
        )

        response_body = json.loads(response["body"].read())

        # Extract the generated image
        if "artifacts" in response_body and len(response_body["artifacts"]) > 0:
            image_data = base64.b64decode(response_body["artifacts"][0]["base64"])
            result_image = Image.open(io.BytesIO(image_data))
            logger.info("  Successfully received stylized image from Bedrock.")
            return result_image
        else:
            logger.error("  No artifacts returned in Bedrock response.")
            return None

    except Exception as e:
        logger.error(f"  Bedrock API call failed: {e}", exc_info=True)
        return None


def save_output(image, output_folder):
    """
    Save the stylized output image with a timestamped filename.

    Args:
        image: PIL.Image to save.
        output_folder: Path to the outputs directory.

    Returns:
        Path to the saved file.
    """
    os.makedirs(output_folder, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"combined_output_{timestamp}.png"
    output_path = os.path.join(output_folder, filename)
    image.save(output_path, "PNG")
    logger.info(f"  Output saved: {output_path}")
    return output_path


def process_images(config):
    """
    Main processing pipeline:
    1. Gather all valid images from the watch folder.
    2. If <= 1 image, exit early.
    3. Create a grid composite of all images.
    4. Send to Bedrock for stylized transformation.
    5. Save the output to the outputs folder.
    """
    watch_folder = config["watch_folder"]
    output_folder = config["output_folder"]
    valid_extensions = tuple(ext.lower() for ext in config["valid_extensions"])

    # Step 1: Gather valid images
    image_paths = get_valid_images(watch_folder, valid_extensions)
    logger.info(f"Found {len(image_paths)} valid image(s) in '{watch_folder}'.")

    # Step 2: Exit early if insufficient images
    if len(image_paths) <= 1:
        logger.info("Only 0-1 images present. Waiting for more images to process.")
        return

    # Step 3: Create grid composite
    logger.info(f"Creating grid composite from {len(image_paths)} images...")
    cols, rows = compute_grid_dimensions(len(image_paths))
    logger.info(f"  Grid layout: {cols} columns x {rows} rows")

    target_width = config["generation"].get("output_width", 1024)
    target_height = config["generation"].get("output_height", 1024)

    grid_image = create_image_grid(image_paths, target_size=(target_width, target_height))

    # Save intermediate grid for reference
    temp_grid_path = os.path.join(watch_folder, "temp_grid.png")
    grid_image.save(temp_grid_path, "PNG")
    logger.info(f"  Intermediate grid saved: {temp_grid_path}")

    # Step 4: Send to Bedrock for stylized transformation
    logger.info("Applying 'Gardens by the Bay' stylized transformation...")
    stylized_image = send_to_bedrock(grid_image, config)

    if stylized_image is None:
        logger.warning("  Stylized transformation failed. Saving raw grid as fallback.")
        save_output(grid_image, output_folder)
        return

    # Step 5: Save the final output
    save_output(stylized_image, output_folder)

    # Clean up temp grid
    try:
        os.remove(temp_grid_path)
    except OSError:
        pass

    logger.info("Pipeline complete!")
