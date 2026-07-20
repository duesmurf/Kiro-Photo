# Kiro Photo - Cumulative Image Merging Agent

A Python-based background worker that monitors a local directory (`KIRO PHOTO/`). Every time a new photo is added after the first one, the system triggers an image-to-image composition pipeline. It blends all photos into a single grid composition and applies a stylized generative overlay using the theme **"Gardens by the Bay"** in a pastel, photorealistic product style.

## Architecture

| Component | File | Description |
|-----------|------|-------------|
| **Config** | `config.json` | Folder paths, API keys, model parameters |
| **Watcher** | `monitor.py` | Watchdog-based directory monitor with debounce |
| **Processor** | `processor.py` | Grid composition + Bedrock SDXL style pipeline |
| **Dependencies** | `requirements.txt` | Python package requirements |

## How It Works

1. **Monitor** watches `KIRO PHOTO/` for new `.jpg`, `.jpeg`, or `.png` files
2. On detection, waits 2 seconds (debounce) for file copy to complete
3. If 2+ images exist, sorts them by creation time and builds a dynamic grid layout
4. Sends the grid to AWS Bedrock Stable Diffusion XL as an image-to-image request
5. Applies the "Gardens by the Bay" aesthetic at 0.55 denoising strength
6. Saves output to `KIRO PHOTO/outputs/combined_output_[timestamp].png`

## Setup

```bash
pip install -r requirements.txt
```

### Configure AWS Credentials

Edit `config.json` and replace the placeholder values:

```json
{
  "api": {
    "aws_access_key_id": "YOUR_AWS_ACCESS_KEY_ID",
    "aws_secret_access_key": "YOUR_AWS_SECRET_ACCESS_KEY"
  }
}
```

Alternatively, configure credentials via AWS CLI (`aws configure`) or environment variables.

## Usage

```bash
python3 monitor.py
```

Then drop images into the `KIRO PHOTO/` folder. Once 2+ images are present, the pipeline triggers automatically.

## Grid Layout Logic

| Images | Grid |
|--------|------|
| 2 | 2x1 (side by side) |
| 3-4 | 2x2 |
| 5-6 | 3x2 |
| 7-9 | 3x3 |

## Output

Stylized outputs are saved to `KIRO PHOTO/outputs/` with timestamped filenames to avoid triggering recursive processing loops.
