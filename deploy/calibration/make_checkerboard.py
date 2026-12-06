r"""Generate a checkerboard image to show on a tablet for camera calibration.

The board is drawn pixel-exact (whole-pixel squares, no scaling) and centred
on a white background. The white margin separates the outer squares from the
tablet's black bezel, which would otherwise merge with them and confuse the
corner detector. Show the image 1:1: an image with exactly the screen's
resolution fills the screen without scaling in a normal photo viewer.

    python make_checkerboard.py --width 2360 --height 1640 --squares 10x7 \
        --square-px 180 --ppi 264 --out checkerboard_ipad10.png

The square size in millimetres follows from the screen's pixel density. It
only sets the scale of the board's position (needed later for the
camera-to-table transform); the intrinsic calibration does not depend on it.
"""

import argparse

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--width', type=int, required=True,
                        help='screen width in pixels (landscape)')
    parser.add_argument('--height', type=int, required=True,
                        help='screen height in pixels (landscape)')
    parser.add_argument('--squares', default='10x7',
                        help='squares across x down; inner corners are one fewer each')
    parser.add_argument('--square-px', type=int, required=True)
    parser.add_argument('--ppi', type=float, required=True,
                        help='screen pixel density, for the square size in mm')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    cols, rows = (int(v) for v in args.squares.lower().split('x'))
    board_w, board_h = cols * args.square_px, rows * args.square_px
    margin_x = (args.width - board_w) // 2
    margin_y = (args.height - board_h) // 2
    if min(margin_x, margin_y) < args.square_px // 2:
        raise SystemExit(f'margin {min(margin_x, margin_y)} px is under half a '
                         'square; use smaller squares')
    if (cols + rows) % 2 == 0:
        print('warning: an even + even or odd + odd square count looks the same '
              "after a 180° turn, so the board's orientation is ambiguous")

    image = np.full((args.height, args.width), 255, dtype=np.uint8)
    for row in range(rows):
        for col in range(cols):
            if (row + col) % 2 == 0:          # top-left square is black
                y = margin_y + row * args.square_px
                x = margin_x + col * args.square_px
                image[y:y + args.square_px, x:x + args.square_px] = 0
    Image.fromarray(image).save(args.out)

    mm_per_px = 25.4 / args.ppi
    print(f'wrote {args.out}: {args.width}×{args.height} px')
    print(f'{cols}×{rows} squares of {args.square_px} px, inner corners '
          f'{cols - 1}×{rows - 1} (pass --board {cols - 1}x{rows - 1})')
    print(f'square size {args.square_px * mm_per_px:.3f} mm at {args.ppi:g} ppi; '
          f'{cols - 1} squares = {(cols - 1) * args.square_px * mm_per_px:.1f} mm '
          '(check with a ruler)')
    print(f'white margin {margin_x} px left/right, {margin_y} px top/bottom')


if __name__ == '__main__':
    main()
