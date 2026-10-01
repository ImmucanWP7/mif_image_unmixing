# unmix_ometiff.py

Linear spectral unmixing for multiplex immunofluorescence OME-TIFF images 
from IMMUcan  8-channel panels (DAPI + Opal 480/520/570/620/690/780 + sample autofluorescence).

Given a raw (not-yet-unmixed) OME-TIFF, the script removes crosstalk between
channels and writes a new OME-TIFF with one image per unmixed fluorophore, in
quantitative units (background-subtracted camera counts per second of
exposure), suitable for downstream analysis.

Images are processed tile by tile, in both directions, so it works on
whole-slide images much larger than available RAM.

This tool only works with OME-TIFF files acquired with IMMUcan panels —
the unmixing matrix is built in and cannot be swapped out.

## Input format: convert qptiff to OME-TIFF first

**Important:** IMMUcan images come off the scanner as `.qptiff` files. This
script requires OME-TIFF input (`.ome.tiff`) and will not accept `.qptiff`
directly — convert first using:

- [bioformats2raw](https://github.com/glencoesoftware/bioformats2raw) — converts the qptiff into an intermediate raw/Zarr pyramid
- [raw2ometiff](https://github.com/glencoesoftware/raw2ometiff) — converts that pyramid into a pyramidal OME-TIFF

```bash
bioformats2raw INPUT.qptiff /path/to/raw_pyramid
raw2ometiff /path/to/raw_pyramid INPUT.ome.tiff
```

Then run `unmix_ometiff.py` on the resulting `INPUT.ome.tiff`.

## Low-signal check

After processing, the script reports, per channel, how the max unmixed value
compares to that channel's own max raw value. A channel whose signal
collapses after unmixing (mostly explained away as crosstalk from other
channels, or left near zero everywhere) is flagged as a `LOW SIGNAL` warning
— worth a look, since it can point to a mislabeled or misacquired channel.
Thresholds are tunable via `--low-signal-ratio-threshold` and
`--low-signal-abs-threshold`.

All warnings, plus the exact processing details, are written to a
`<output>.report.json` file alongside the output image, and embedded in the
output OME-TIFF itself.

## Requirements

Python 3.9+ and:

```
pip install -r requirements.txt
```

## Usage

```bash
python3 unmix_ometiff.py INPUT.ome.tiff -o OUTPUT.ome.tiff
```

Useful options:

```
--tile-size N               tile size for reading/writing (multiple of 16; default 1024)
--dtype float32|uint16       float32 (default) keeps true physical units; uint16 rescales
                              to [0,65535] for smaller files / broader tool compatibility
--scale N                    fixed scale factor for --dtype uint16 (default: auto)
--drop-autofluorescence      omit the unmixed autofluorescence channel from the output
--series N                   OME series to unmix (default: auto-detected largest C,Y,X series)
--scratch-dir DIR            where to put the temporary scratch file (default: system temp)
-v                            verbose logging
```

Run `python3 unmix_ometiff.py --help` for the full list.

### Example

```bash
python3 unmix_ometiff.py \
    IMMU-NSCLC-0095-FIXT-01-IF1-02.ome.tiff \
    -o IMMU-NSCLC-0095-FIXT-01-IF1-02.unmixed.ome.tiff
```

This writes an 8-channel float32 OME-TIFF (DAPI + 6 Opal dyes +
autofluorescence) plus a `.report.json` file next to it.

## Docker

If installing Python packages isn't convenient, the same script is packaged
into a Docker image:

```bash
docker build -t unmix-ometiff .

docker run --rm \
    -v /path/to/images:/data:ro \
    -v /path/to/output:/out \
    unmix-ometiff \
    /data/INPUT.ome.tiff -o /out/OUTPUT.ome.tiff
```

Mount the input directory read-only and a separate output directory
read-write; all paths passed to the script must be inside those mounts.

## Notes / limitations

- Only single-Z, single-T images (axes C, Y, X) are supported.
- Exposure time is read from the image's OME-XML metadata. If it's missing
  for a channel, the script assumes 1 second and prints a warning; unmixing
  will be inaccurate unless that channel truly used a 1-second exposure.
- Output channels are named after the fluorophore (e.g. "Opal 570"), not the
  antibody/marker (e.g. "CD15").
