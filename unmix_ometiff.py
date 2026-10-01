#!/usr/bin/env python3
"""
unmix_ometiff.py -- linear spectral unmixing for this project's multiplex IF
OME-TIFF images.

Given a raw (not-yet-unmixed) multi-channel OME-TIFF, this script performs
linear spectral unmixing (crosstalk removal) using a fixed, built-in unmixing
matrix and writes a new OME-TIFF with one plane per unmixed fluorophore.

The output is the unmixed signal in physical units (camera counts per second
of exposure, background-subtracted, negative values clipped to 0), suitable
for quantitative downstream analysis.

Math:
    for each pixel, and each raw channel r:
        x[r] = raw[r] / exposure_time_seconds[r]
    for each fluorophore (unmixed channel) e:
        unmixed[e] = sum_r  Winv[e, r] * (x[r] - Offset[r])
        unmixed[e] = max(unmixed[e], 0)
    where Winv = inverse(W), and W is the spectral mixing matrix.

The image is never loaded fully into memory: it is read and written tile by
tile, so this works on whole-slide images far larger than available RAM.

Dependencies (pip installable, no Java/R required):
    numpy, tifffile, zarr, imagecodecs

Usage:
    python3 unmix_ometiff.py INPUT.ome.tiff -o OUTPUT.ome.tiff

See --help for all options, and README.md for details.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger("unmix_ometiff")


# =============================================================================
# Built-in unmixing matrix.
#
# This is the calibrated spectral unmixing matrix for this project's 8-channel
# IF panel (DAPI + Opal 480/520/570/620/690/780 + sample autofluorescence).
# This script is only valid for OME-TIFF images acquired with this panel.
#
# W[i, j] = mean (exposure-time-normalized, background-subtracted) signal
#           measured in detection channel CHANNELS[j] for a pure single-stain
#           sample of fluorophore CHANNELS[i].
# OFFSET[j] = background/dark-current level (in the same units) for
#             detection channel CHANNELS[j], subtracted before unmixing.
# =============================================================================

EMBEDDED_CHANNELS = [
    "DAPI", "OPAL 570", "OPAL 690", "OPAL 480",
    "OPAL 620", "OPAL 780", "OPAL 520", "AUTOFLUO",
]

EMBEDDED_OFFSET = [
    0.674471139706179, 0.00370932226732372, 0.000831974270730399,
    0.974574499996482, 0.00110216241491566, 0.000259193781673541,
    0.00647056952503043, 0.267281656707322,
]

EMBEDDED_W = [
    [0.975400298167193, 0.0243413496212841, 0.0766192678424323, 0.0283393676228804,
     0.0208782429144959, 1.05483093230791e-11, 0.00882206161863657, 0.362043943287824],
    [1.07612884641903e-13, 0.915246755206557, 0.0130153947752757, 9.49985933453889e-14,
     0.0300927474875142, 0.00361817362113619, 0.0141608362432629, 0.00061320740449925],
    [7.81800758043037e-14, 1.0849574878843e-13, 0.799164480601579, 6.69317370808051e-14,
     0.0138512289201699, 3.78703116671946e-14, 3.64759859063135e-14, 0.000902024817653699],
    [0.0244043544791993, 0.0224037374961554, 0.0316985766768704, 0.931962947933819,
     0.145204450606221, 0.174933763216904, 0.0334217111346162, 0.590127439175056],
    [6.47840741103717e-14, 0.0332249718147663, 0.0125664643979876, 9.2510272560079e-05,
     0.759333138878455, 0.0210103868642921, 9.80468964832257e-14, 2.00486265324392e-05],
    [2.65450826465662e-13, 4.02196585849706e-13, 0.0288124126723887, 0.000280533038713823,
     4.07279767887001e-09, 0.794706309879243, 1.91811349964243e-13, 0.000693684017397039],
    [2.87476117221291e-14, 3.58204867884636e-14, 0.0155751988079212, 0.0356004566870339,
     7.59253510548333e-14, 1.67380046728123e-13, 0.93871942844457, 0.0281814076662249],
    [0.000223281271962119, 0.00492724087732081, 0.0218099315562103, 0.00350923906883681,
     0.0302501126422956, 0.00580993318993356, 0.00497599743797159, 0.0172507725591042],
]

DISPLAY_NAME = {
    "DAPI": "DAPI",
    "OPAL 570": "Opal 570",
    "OPAL 690": "Opal 690",
    "OPAL 480": "Opal 480",
    "OPAL 620": "Opal 620",
    "OPAL 780": "Opal 780",
    "OPAL 520": "Opal 520",
    "AUTOFLUO": "Autofluorescence",
}

EXPOSURE_UNIT_TO_SECONDS = {
    "ns": 1e-9, "us": 1e-6, "µs": 1e-6, "ms": 1e-3, "s": 1.0,
    "min": 60.0, "h": 3600.0,
}


# =============================================================================
# Channel name matching (tolerant of case and minor naming differences
# between acquisitions, e.g. "Opal 570" vs "OPAL 570" vs "O570").
# =============================================================================

def normalize_channel_name(name: str) -> str:
    n = (name or "").strip().upper()
    if "DAPI" in n:
        return "DAPI"
    if "AUTOFLUO" in n or "AF" == n or n.endswith(" AF") or "AUTOFLUORESCENCE" in n:
        return "AUTOFLUO"
    m = re.search(r"(\d{3,4})", n)
    if m:
        return f"OPAL {m.group(1)}"
    return n


# =============================================================================
# Unmixing matrix container
# =============================================================================

@dataclass
class UnmixingMatrix:
    channels: list             # canonical (normalized) channel names, fixed order
    offset: np.ndarray          # shape (n,)
    W: np.ndarray                # shape (n, n): W[i, j] as described above
    Winv: np.ndarray = field(init=False)

    def __post_init__(self):
        try:
            self.Winv = np.linalg.inv(self.W)
        except np.linalg.LinAlgError as e:
            raise SystemExit(f"ERROR: unmixing matrix is singular / not invertible: {e}")

    @staticmethod
    def builtin() -> "UnmixingMatrix":
        return UnmixingMatrix(
            channels=list(EMBEDDED_CHANNELS),
            offset=np.array(EMBEDDED_OFFSET, dtype=np.float64),
            W=np.array(EMBEDDED_W, dtype=np.float64),
        )


# =============================================================================
# OME-TIFF reading helpers
# =============================================================================

@dataclass
class SourceImage:
    path: str
    series_index: int
    tif: object                  # tifffile.TiffFile (kept open)
    array: object                # lazy zarr array, shape (C, H, W)
    height: int
    width: int
    channel_names: list          # raw (as found in OME-XML), in channel order
    exposure_seconds: np.ndarray  # shape (C,), seconds
    physical_size_x: float | None
    physical_size_y: float | None
    physical_size_unit: str | None


def _ome_namespace(root) -> dict:
    m = re.match(r"\{(.*)\}", root.tag)
    return {"ome": m.group(1) if m else ""}


def open_source_image(path: str, series_index: int | None) -> SourceImage:
    import tifffile
    import zarr

    try:
        tif = tifffile.TiffFile(path)
    except Exception as e:
        raise SystemExit(f"ERROR: could not open {path} as a TIFF file: {e}")
    if not tif.is_ome:
        raise SystemExit(f"ERROR: {path} does not contain OME-XML metadata (not an OME-TIFF).")

    series_list = tif.series
    if series_index is None:
        # pick the series with the most pixels that has a channel axis: this is
        # the primary full-resolution image (thumbnails/overviews/labels are smaller).
        candidates = [
            (i, s) for i, s in enumerate(series_list)
            if "C" in s.axes and "Y" in s.axes and "X" in s.axes
        ]
        if not candidates:
            raise SystemExit("ERROR: could not find a series with C, Y and X axes.")
        series_index = max(candidates, key=lambda t: t[1].shape[t[1].axes.index("Y")] * t[1].shape[t[1].axes.index("X")])[0]
        log.info("auto-selected series %d (%s) out of %d series", series_index, series_list[series_index].name, len(series_list))

    series = series_list[series_index]
    if set(series.axes) - {"C", "Y", "X"}:
        raise SystemExit(
            f"ERROR: series {series_index} has axes {series.axes!r}; only C,Y,X (single "
            f"Z, single T) is supported by this script."
        )

    za = series.aszarr()
    z = zarr.open(za, mode="r")
    if hasattr(z, "array_keys"):  # pyramidal: group of resolution levels
        level_key = max(z.array_keys(), key=lambda k: int(np.prod(z[k].shape)))
        array = z[level_key]
    else:
        array = z

    c_axis, y_axis, x_axis = (series.axes.index(a) for a in "CYX")
    n_channels, height, width = array.shape[c_axis], array.shape[y_axis], array.shape[x_axis]

    xml_root = ET.fromstring(tif.ome_metadata)
    ns = _ome_namespace(xml_root)
    ome_images = xml_root.findall("ome:Image", ns)
    if series_index >= len(ome_images):
        raise SystemExit("ERROR: could not match OME series to an <Image> element in OME-XML.")
    pixels = ome_images[series_index].find("ome:Pixels", ns)

    channel_names = []
    for ch in pixels.findall("ome:Channel", ns):
        channel_names.append(ch.attrib.get("Name") or ch.attrib.get("ID") or "")
    if len(channel_names) != n_channels:
        raise SystemExit(
            f"ERROR: OME-XML lists {len(channel_names)} channels but pixel data has {n_channels}."
        )

    exposure_seconds = np.ones(n_channels, dtype=np.float64)
    have_exposure = np.zeros(n_channels, dtype=bool)
    for plane in pixels.findall("ome:Plane", ns):
        c = plane.attrib.get("TheC")
        et = plane.attrib.get("ExposureTime")
        if c is None or et is None:
            continue
        c = int(c)
        unit = plane.attrib.get("ExposureTimeUnit", "s")
        factor = EXPOSURE_UNIT_TO_SECONDS.get(unit)
        if factor is None:
            log.warning("unknown ExposureTimeUnit %r for channel %d; assuming seconds", unit, c)
            factor = 1.0
        exposure_seconds[c] = float(et) * factor
        have_exposure[c] = True
    if not have_exposure.all():
        missing = [channel_names[c] for c in range(n_channels) if not have_exposure[c]]
        log.warning(
            "no <Plane ExposureTime> found for channel(s) %s; assuming exposure=1s "
            "(unmixing will be WRONG unless this instrument truly used equal, unit exposure "
            "times for all channels, since the embedded matrix was calibrated on "
            "exposure-time-normalized signal)",
            missing,
        )

    physical_size_x = pixels.attrib.get("PhysicalSizeX")
    physical_size_y = pixels.attrib.get("PhysicalSizeY")
    physical_size_unit = pixels.attrib.get("PhysicalSizeXUnit")

    return SourceImage(
        path=path,
        series_index=series_index,
        tif=tif,
        array=array,
        height=height,
        width=width,
        channel_names=channel_names,
        exposure_seconds=exposure_seconds,
        physical_size_x=float(physical_size_x) if physical_size_x else None,
        physical_size_y=float(physical_size_y) if physical_size_y else None,
        physical_size_unit=physical_size_unit,
    )


def match_channels(src: SourceImage, mat: UnmixingMatrix) -> list:
    """Return, for each entry of mat.channels (in that order), the raw source
    channel index it corresponds to. Raises if the match is not a perfect
    bijection (unmixing requires a square, fully-matched system)."""
    src_norm = [normalize_channel_name(n) for n in src.channel_names]
    if sorted(src_norm) != sorted(mat.channels):
        raise SystemExit(
            "ERROR: image channels do not match this tool's unmixing matrix.\n"
            f"  image channels   : {list(zip(src.channel_names, src_norm))}\n"
            f"  expected channels: {mat.channels}\n"
            "This script only supports images acquired with this project's panel."
        )
    index_of = {c: i for i, c in enumerate(src_norm)}
    return [index_of[c] for c in mat.channels]


# =============================================================================
# Core tiled unmixing
# =============================================================================

@dataclass
class ChannelStats:
    raw_max: float = 0.0
    unmixed_max: float = 0.0


def run_unmixing(src: SourceImage, mat: UnmixingMatrix, raw_index: list,
                  tile_size: int, scratch_path: str) -> list:
    """Process the image tile by tile, writing float32 unmixed results
    (physical units: background-subtracted counts/second) into a memory-mapped
    scratch file of shape (n_channels, H, W). Returns per-channel ChannelStats.
    """
    n = len(mat.channels)
    H, W = src.height, src.width
    Winv = mat.Winv.astype(np.float32)

    # Build explicit mapping: output row e corresponds to mat.channels[e]; the
    # linear combination sums over raw channels r=0..n-1 (image order), with
    # coefficient Winv[e, position_of_raw_channel_r_in_mat.channels].
    # Precompute a permutation so we can operate directly on the array's native
    # channel order (raw_index[k] tells us which array channel is mat.channels[k]).
    pos_in_mat = np.empty(n, dtype=int)         # pos_in_mat[array_channel] = index in mat.channels
    for k, array_ch in enumerate(raw_index):
        pos_in_mat[array_ch] = k
    exposure_array_order = src.exposure_seconds.astype(np.float32)          # indexed by array channel
    offset_array_order = mat.offset[pos_in_mat].astype(np.float32)          # indexed by array channel
    Winv_array_order = Winv[:, pos_in_mat]                                    # columns reindexed to array channel order
    # rows of Winv_array_order are still in mat.channels order (=unmixed output order)

    scratch = np.lib.format.open_memmap(
        scratch_path, mode="w+", dtype=np.float32, shape=(n, H, W)
    )

    stats = [ChannelStats() for _ in range(n)]
    raw_max_array_order = np.zeros(n, dtype=np.float64)

    n_tiles_y = (H + tile_size - 1) // tile_size
    n_tiles_x = (W + tile_size - 1) // tile_size
    n_tiles = n_tiles_y * n_tiles_x
    t_start = time.time()

    tile_i = 0
    for ty in range(n_tiles_y):
        y0, y1 = ty * tile_size, min((ty + 1) * tile_size, H)
        for tx in range(n_tiles_x):
            x0, x1 = tx * tile_size, min((tx + 1) * tile_size, W)
            tile_i += 1

            raw = np.asarray(src.array[:, y0:y1, x0:x1]).astype(np.float32)  # (C, th, tw)
            raw /= exposure_array_order[:, None, None]
            raw_max_array_order = np.maximum(raw_max_array_order, raw.reshape(n, -1).max(axis=1))

            x = raw - offset_array_order[:, None, None]
            th, tw = x.shape[1], x.shape[2]
            unmixed = Winv_array_order @ x.reshape(n, th * tw)
            np.clip(unmixed, 0, None, out=unmixed)
            unmixed = unmixed.reshape(n, th, tw)

            scratch[:, y0:y1, x0:x1] = unmixed

            if tile_i == 1 or tile_i % 25 == 0 or tile_i == n_tiles:
                elapsed = time.time() - t_start
                rate = tile_i / elapsed if elapsed > 0 else 0
                log.info("tile %d/%d (%.1f tiles/s, %.0fs elapsed)", tile_i, n_tiles, rate, elapsed)

    scratch.flush()

    unmixed_max = scratch.reshape(n, -1).max(axis=1)  # cheap: memmap, sequential read
    # translate raw_max (array order) back into mat.channels (unmixed) order for reporting
    raw_max_mat_order = raw_max_array_order[raw_index]
    for k in range(n):
        stats[k].raw_max = float(raw_max_mat_order[k])
        stats[k].unmixed_max = float(unmixed_max[k])

    return stats, scratch


# =============================================================================
# Low-signal check
# =============================================================================

def check_low_signal(mat: UnmixingMatrix, stats: list, ratio_threshold: float, abs_threshold: float) -> list:
    warnings = []
    for k, name in enumerate(mat.channels):
        raw_max = stats[k].raw_max
        unmixed_max = stats[k].unmixed_max
        ratio = (unmixed_max / raw_max) if raw_max > 0 else 0.0
        low_abs = unmixed_max < abs_threshold
        low_rel = ratio < ratio_threshold
        if low_abs or low_rel:
            if low_abs and low_rel:
                reason = "near-zero everywhere, and mostly explained as crosstalk from other channels"
            elif low_abs:
                reason = "near-zero everywhere"
            else:
                reason = "mostly explained as crosstalk from other channels"
            warnings.append(dict(
                channel=DISPLAY_NAME.get(name, name),
                raw_max=raw_max,
                unmixed_max=unmixed_max,
                ratio=ratio,
                reason=reason,
            ))
    return warnings


# =============================================================================
# Output writing (channel-major tile stream, so the OME-TIFF is never fully
# held in memory either)
# =============================================================================

def write_output(scratch, mat: UnmixingMatrix, src: SourceImage, out_path: str,
                  tile_size: int, dtype: str, scale: float | None,
                  drop_autofluo: bool, provenance: dict):
    import tifffile

    n, H, W = scratch.shape
    keep = [k for k, c in enumerate(mat.channels) if not (drop_autofluo and c == "AUTOFLUO")]
    names_out = [DISPLAY_NAME.get(mat.channels[k], mat.channels[k]) for k in keep]

    if dtype == "float32":
        out_dtype = np.float32
        applied_scale = 1.0
    elif dtype == "uint16":
        out_dtype = np.uint16
        if scale is not None:
            applied_scale = scale
        else:
            global_max = float(max(scratch[k].max() for k in keep))
            applied_scale = (60000.0 / global_max) if global_max > 0 else 1.0
    else:
        raise SystemExit(f"ERROR: unsupported --dtype {dtype!r}")

    provenance["output_channels_in_order"] = names_out
    provenance["output_dtype"] = dtype
    if dtype == "uint16":
        provenance["output_scale_factor"] = applied_scale
        provenance["note"] = (
            f"pixel_value(uint16) = round(clip(unmixed_counts_per_second * {applied_scale:.6g}, 0, 65535)); "
            f"divide by {applied_scale:.6g} to recover counts/second"
        )

    ts = tile_size

    def tiles():
        for k in keep:
            for y0 in range(0, H, ts):
                y1 = min(y0 + ts, H)
                for x0 in range(0, W, ts):
                    x1 = min(x0 + ts, W)
                    block = scratch[k, y0:y1, x0:x1]
                    if out_dtype is np.uint16:
                        block = np.clip(np.round(block * applied_scale), 0, 65535).astype(np.uint16)
                    if block.shape != (ts, ts):
                        pad = np.zeros((ts, ts), dtype=out_dtype)
                        pad[: block.shape[0], : block.shape[1]] = block
                        block = pad
                    yield block

    metadata = {
        "axes": "CYX",
        "Channel": {"Name": names_out},
        "Description": json.dumps(provenance, indent=2),
    }
    if src.physical_size_x and src.physical_size_y:
        metadata["PhysicalSizeX"] = src.physical_size_x
        metadata["PhysicalSizeXUnit"] = src.physical_size_unit or "µm"
        metadata["PhysicalSizeY"] = src.physical_size_y
        metadata["PhysicalSizeYUnit"] = src.physical_size_unit or "µm"

    tifffile.imwrite(
        out_path,
        tiles(),
        shape=(len(keep), H, W),
        dtype=out_dtype,
        tile=(ts, ts),
        photometric="minisblack",
        compression="zlib",
        ome=True,
        bigtiff=True,
        metadata=metadata,
    )
    return names_out, applied_scale


# =============================================================================
# CLI
# =============================================================================

def parse_args(argv):
    p = argparse.ArgumentParser(
        prog="unmix_ometiff.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("input", help="raw multiplex IF OME-TIFF image")
    p.add_argument("-o", "--output", required=True, help="output unmixed OME-TIFF")
    p.add_argument("--tile-size", type=int, default=1024,
                    help="process/write in NxN tiles (must be a multiple of 16) [default: 1024]")
    p.add_argument("--dtype", choices=["float32", "uint16"], default="float32",
                    help="output pixel type. float32 (default) preserves the true physical "
                         "unmixed values (background-subtracted counts/second) with no scaling; "
                         "uint16 rescales to fit [0,65535] for smaller files/broader tool support")
    p.add_argument("--scale", type=float, default=None,
                    help="with --dtype uint16: multiply unmixed values by this factor before "
                         "rounding to uint16 (instead of the default: auto-scale so the global "
                         "max maps to ~60000)")
    p.add_argument("--series", type=int, default=None,
                    help="index of the OME series to unmix [default: auto-detect the largest "
                         "series with C,Y,X axes]")
    p.add_argument("--drop-autofluorescence", action="store_true",
                    help="do not include the unmixed autofluorescence channel in the output")
    p.add_argument("--low-signal-ratio-threshold", type=float, default=0.02,
                    help="warn if a channel's unmixed max is below this fraction of its raw "
                         "(exposure-normalized) max [default: 0.02]")
    p.add_argument("--low-signal-abs-threshold", type=float, default=1.0,
                    help="warn if a channel's unmixed max (counts/second) is below this "
                         "absolute value everywhere in the image [default: 1.0]")
    p.add_argument("--scratch-dir", default=None,
                    help="directory for the temporary scratch file (float32, same pixel count "
                         "as the output) [default: system temp dir; consider a fast local disk "
                         "or /dev/shm for large images]")
    p.add_argument("--report", default=None,
                    help="path to write a JSON processing report [default: <output>.report.json]")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.tile_size % 16 != 0 or args.tile_size <= 0:
        raise SystemExit("ERROR: --tile-size must be a positive multiple of 16")
    if not os.path.isfile(args.input):
        raise SystemExit(f"ERROR: input file not found: {args.input}")

    mat = UnmixingMatrix.builtin()
    log.info("unmixing matrix channels: %s", ", ".join(DISPLAY_NAME.get(c, c) for c in mat.channels))

    src = open_source_image(args.input, args.series)
    log.info("image: %dx%d px, %d channels: %s", src.width, src.height, len(src.channel_names), src.channel_names)

    raw_index = match_channels(src, mat)

    scratch_dir = args.scratch_dir or tempfile.gettempdir()
    os.makedirs(scratch_dir, exist_ok=True)
    scratch_fd, scratch_path = tempfile.mkstemp(suffix=".unmixed.npy", dir=scratch_dir)
    os.close(scratch_fd)

    try:
        stats, scratch = run_unmixing(src, mat, raw_index, args.tile_size, scratch_path)

        warnings = check_low_signal(mat, stats, args.low_signal_ratio_threshold, args.low_signal_abs_threshold)
        for w in warnings:
            log.warning(
                "LOW SIGNAL: channel %r -- unmixed max=%.3g is only %.1f%% of raw max=%.3g (%s)",
                w["channel"], w["unmixed_max"], 100 * w["ratio"], w["raw_max"], w["reason"],
            )
        if not warnings:
            log.info("no low-signal channels detected")

        provenance = {
            "generator": "unmix_ometiff.py",
            "source_file": os.path.basename(args.input),
            "source_series": src.series_index,
            "unmixing_channels_in_order": [DISPLAY_NAME.get(c, c) for c in mat.channels],
            "formula": "unmixed[e] = max(0, sum_r Winv[e,r] * (raw[r]/exposure_seconds[r] - Offset[r]))",
            "units": "background-subtracted camera counts per second of exposure",
            "low_signal_warnings": warnings,
        }

        # write_output fills in provenance["output_*"] in place before embedding
        # it as the OME <Description>, so the same JSON also goes to the report.
        write_output(
            scratch, mat, src, args.output, args.tile_size,
            args.dtype, args.scale, args.drop_autofluorescence, provenance,
        )

        report_path = args.report or (args.output + ".report.json")
        with open(report_path, "w") as fh:
            json.dump(provenance, fh, indent=2)
        log.info("wrote %s", args.output)
        log.info("wrote %s", report_path)

    finally:
        try:
            del scratch
        except NameError:
            pass
        if os.path.exists(scratch_path):
            os.remove(scratch_path)


if __name__ == "__main__":
    main()
