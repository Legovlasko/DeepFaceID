# DeepFaceID

Detection of Facial Deepfakes Using Interactive Liveness Tests

A real-time liveness detection system for remote identity verification that combines interactive tests (head rotation, hand occlusion, expression changes) with passive analysis (artifacts, textures, light reflections, micro-movements) to detect deepfake face-swapping attacks.

---

## Features

- **Interactive Liveness Tests**: Head rotation, hand occlusion, expression changes
- **Passive Detection**: Spatial, frequency and temporal models
- **Real-time Processing**: GPU-accelerated inference for live camera streams
- **Web Interface**: Browser-based verification for remote identity checks
- **Evaluation Tools**: Metrics computation and static video analysis

---

## Requirements

### Hardware
- **GPU**: NVIDIA RTX 5060 or equivalent (CUDA-capable)
- **CPU**: AMD Ryzen 7 250 or equivalent

### Software
- Python 3.11
- CUDA 12.8 (for GPU acceleration)
- FFmpeg
- Miniconda (recommended)

## Installation

1. **Install FFmpeg**
   - Download from [ffmpeg.org](https://ffmpeg.org/download.html)
   - Add to system PATH

2. **Install Miniconda**
   - Download from [conda.io](https://docs.conda.io/en/latest/miniconda.html)
   - Add to system PATH

3. **Create Python environment**
   ```bash
   conda create --name deepfaceid python=3.11
   conda activate deepfaceid
   ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Verify CUDA installation**
   ```bash
   python -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')"
   ```

6. **Import pre-trained weights**
   - Download pre-trained weights from project release and place files into `/src/passive/weights/`

7. **Install mkcert and create local HTTPS certificates**
   - Install [mkcert](https://github.com/FiloSottile/mkcert#installation). On Windows with Chocolatey, run `choco install mkcert` in an administrator terminal.
   - From the project root, install the local certificate authority and generate the certificate files expected by the web server:
   ```bash
   mkcert -install
   mkcert -cert-file src/cert.pem -key-file src/key.pem localhost 127.0.0.1 ::1
   ```
   - For access from another device, append the server's LAN IP address (for example, `192.168.1.100`) to the generation command and install the `rootCA.pem` from `mkcert -CAROOT` on that device as a trusted certificate authority. Regenerate the certificate if the IP address changes. Never share `rootCA-key.pem`.
   - `src/cert.pem` and `src/key.pem` are ignored by Git and must be generated locally.

---

## Usage

### Live Verification Mode (Default)

Start the real-time verification system with web interface:

```bash
python src/run.py
```

The system runs in live mode with debug overlays enabled by default. Access the web interface at `https://localhost:27027` (or `https://<your-ip>:27027` if that IP address was included in the certificate).

**Custom Configuration:**
```bash
# Specify network interface
python src/run.py --web-host=0.0.0.0 --web-port=27027

# Disable debug overlays
python src/run.py --no-debug

# Control visualization
python src/run.py --draw all          # Draw all landmarks
python src/run.py --draw face         # Draw face landmarks only
python src/run.py --draw hand         # Draw hand landmarks only
```

### Static Video Analysis

Process pre-recorded videos for evaluation and testing:

```bash
# Disable live mode for static analysis
python src/run.py --no-live --input-video path/to/video.mp4

# Analysis with frame sampling
python src/run.py --no-live --input-video video.mp4 --frame-sampling 30

# Quick test with frame limit
python src/run.py --no-live --input-video video.mp4 --max-frames 150

# Disable output saving
python src/run.py --no-live --input-video video.mp4 --no-saving-output
```

**Common Options:**
- `--live` / `--no-live`: Toggle live webcam mode (default: enabled)
- `--debug` / `--no-debug`: Toggle debug overlays and verbose logging (default: enabled)
- `--draw [all|face|hand]`: Render detection landmarks
- `--frame-sampling N`: Save every N-th processed frame as JPEG (default: 30)
- `--max-frames N`: Limit processing to N frames for quick tests
- `--no-saving-output`: Disable output video and frame saving

---

## Frontend development

The browser source is `src/web/frontend/app.ts`. With Node.js and npm installed, run these commands from the project root:

```bash
npm ci
npm run build
```

Use `npm run watch` to rebuild automatically while editing. The TypeScript compiler checks the source in strict mode and writes `src/web/static/app.js`. Commit both the TypeScript source and the generated JavaScript when making frontend changes.

The generated `app.js` remains tracked, so running the application from a fresh clone does not require Node.js or a frontend build. The launch command remains `python src/run.py`.

---

## License

MIT License - see [LICENSE](LICENSE) file for details

## Credits

The original [DeepFaceID](https://github.com/daviddrtil/DeepFaceID) was developed by David Drtil.

This fork is maintained by Štefan Ftorek for a bachelor’s thesis
focused on improving the verification interface and usability.

## Authors

David Drtil
@ Brno University of Technology<br>
Štefan Ftorek 
@ Brno University of Technology
