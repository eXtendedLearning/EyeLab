#!/usr/bin/env python3
"""
Generate ArUco markers for EyeLab EMA testing.

Dictionary: DICT_4X4_50
Physical size: 12mm markers for the flangia's 16mm grid spacing.

Usage:
    python generate_markers.py --output markers/ --count 20
    python generate_markers.py --output markers/ --ids 0,1,2,5,10
    python generate_markers.py --output markers/ --count 20 --dpi 300
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


# EyeLab marker specification (flangia / L-shaped structure)
ARUCO_DICT = cv2.aruco.DICT_4X4_50   # 4x4 bit, 50 unique IDs
MARKER_SIZE_MM = 20.0                  # Default physical marker edge length (mm)
GRID_SPACING_MM = 26.0                 # Default grid spacing on the printed sheet (mm)
# Physical border between markers: 26 - 20 = 6 mm gap => 3 mm quiet zone each side.
#
# 20 mm is the project standard and matches experiment/calibration/boards/aruco_markers_20mm_A4.pdf.
# It is only a DEFAULT: each structure stores its own size in that structure's
# marker config (defaultMarkerSizeMm), and individual markers may override it
# (MarkerCorrespondence.marker_size_mm). Whatever is configured must match the
# printed marker, because a size mismatch scales every pose linearly while
# leaving the reprojection residual at zero -- no quality gate can detect it.


def mm_to_px(mm: float, dpi: int) -> int:
    """Convert millimetres to pixels at given DPI."""
    return int(round(mm * dpi / 25.4))


def generate_markers(
    output_dir: str,
    dpi: int = 300,
    marker_ids: list[int] | None = None,
    add_id_label: bool = True,
    marker_size_mm: float = MARKER_SIZE_MM,
    grid_spacing_mm: float = GRID_SPACING_MM,
    label_prefix: str = "aruco",
) -> None:
    """
    Generate ArUco markers as PNG images ready for printing.

    The images include a white border sized so that, when printed at the given DPI,
    each marker occupies exactly one grid cell (16 mm) and the black pattern is 12 mm.

    Args:
        output_dir:    Directory to write marker PNGs into.
        dpi:           Dots per inch for the output images.
        marker_ids:    List of ArUco IDs to generate. If None, generates 0–9.
        add_id_label:  Draw the numeric ID below the marker image.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)

    if marker_ids is None:
        marker_ids = list(range(10))
    if marker_size_mm <= 0:
        raise ValueError("marker_size_mm must be greater than zero.")
    if grid_spacing_mm < marker_size_mm:
        raise ValueError("grid_spacing_mm must be greater than or equal to marker_size_mm.")

    # Pixel sizes at the requested DPI
    marker_px = mm_to_px(marker_size_mm, dpi)    # black pattern region
    border_px = mm_to_px((grid_spacing_mm - marker_size_mm) / 2.0, dpi)
    total_px = marker_px + 2 * border_px

    print(f"Generating {len(marker_ids)} marker(s):")
    print("  Dictionary   : DICT_4X4_50 (4×4 bit, 50 unique IDs)")
    print(f"  Marker size  : {marker_size_mm} mm ({marker_px} px at {dpi} DPI)")
    print(f"  Grid spacing : {grid_spacing_mm} mm ({total_px} px per cell)")
    print(f"  Border       : {(grid_spacing_mm - marker_size_mm) / 2:.1f} mm ({border_px} px)")
    print(f"  Output       : {output_path.resolve()}\n")

    for mid in marker_ids:
        # generateImageMarker writes the marker into a (marker_px × marker_px) image
        marker_img = cv2.aruco.generateImageMarker(aruco_dict, mid, marker_px)

        # Pad with white border to reach grid-cell size
        padded = cv2.copyMakeBorder(
            marker_img,
            border_px, border_px, border_px, border_px,
            cv2.BORDER_CONSTANT,
            value=255,
        )

        if add_id_label:
            # Add a narrow label strip below the marker showing the ID
            label_height = max(20, border_px)
            label = np.full((label_height, total_px), 255, dtype=np.uint8)
            cv2.putText(
                label,
                f"{label_prefix}{mid + 1:02d}  |  ID {mid}  |  DICT_4X4_50  |  {marker_size_mm:.0f}mm",
                (4, label_height - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                0,
                1,
                cv2.LINE_AA,
            )
            padded = np.vstack([padded, label])

        out_file = output_path / f"aruco{mid + 1:02d}.png"
        cv2.imwrite(str(out_file), padded)
        print(f"  Saved: {out_file.name}")

    print(f"\nAll markers saved to {output_path.resolve()}")
    _print_instructions(dpi, marker_px, total_px, marker_size_mm, grid_spacing_mm)


def _print_instructions(
    dpi: int,
    marker_px: int,
    total_px: int,
    marker_size_mm: float,
    grid_spacing_mm: float,
) -> None:
    print("\n=== PRINTING INSTRUCTIONS ===")
    print("1. Print at EXACTLY 100% scale (disable 'fit to page').")
    print(f"2. Set printer DPI to {dpi}.")
    print("3. Verify physical size after printing:")
    print(f"     - Black pattern area : {marker_size_mm} mm x {marker_size_mm} mm")
    print(f"     - Full cell (incl. border) : {grid_spacing_mm} mm x {grid_spacing_mm} mm")
    print("4. Use matte paper to reduce glare in lab lighting.")
    print("5. Laminate markers for durability during impact hammer testing.\n")
    print("=== PLACEMENT ON FLANGIA ===")
    print("Place markers on the L-shaped flangia at 16 mm grid intervals.")
    print("The outer white border aligns markers to the grid automatically.")
    print("Optimal detection distance: 0.3 m – 1.5 m.\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate printable ArUco markers for EyeLab EMA testing.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--output", "-o",
        default="markers",
        help="Output directory for marker PNG files (default: markers/)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Printer DPI (default: 300)",
    )
    parser.add_argument(
        "--marker-size-mm",
        type=float,
        default=MARKER_SIZE_MM,
        help=f"Black marker edge length in millimetres (default: {MARKER_SIZE_MM})",
    )
    parser.add_argument(
        "--grid-spacing-mm",
        type=float,
        default=GRID_SPACING_MM,
        help=f"Printable cell size including border in millimetres (default: {GRID_SPACING_MM})",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=10,
        help="Number of markers to generate starting from ID 0 (default: 10)",
    )
    parser.add_argument(
        "--ids",
        type=str,
        default=None,
        help="Comma-separated list of specific marker IDs (e.g. '0,1,5,10'). "
             "Overrides --count.",
    )
    parser.add_argument(
        "--no-label",
        action="store_true",
        help="Omit the ID label strip below each marker",
    )

    args = parser.parse_args()

    if args.ids is not None:
        try:
            ids = [int(x.strip()) for x in args.ids.split(",")]
        except ValueError:
            print("ERROR: --ids must be a comma-separated list of integers.", file=sys.stderr)
            return 1
        max_id = max(ids)
        if max_id >= 50:
            print(
                f"ERROR: DICT_4X4_50 only has IDs 0–49 (requested ID {max_id}).",
                file=sys.stderr,
            )
            return 1
    else:
        if args.count > 50:
            print(
                f"ERROR: DICT_4X4_50 only has 50 unique IDs (requested {args.count}).",
                file=sys.stderr,
            )
            return 1
        ids = list(range(args.count))

    generate_markers(
        output_dir=args.output,
        dpi=args.dpi,
        marker_ids=ids,
        add_id_label=not args.no_label,
        marker_size_mm=args.marker_size_mm,
        grid_spacing_mm=args.grid_spacing_mm,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
