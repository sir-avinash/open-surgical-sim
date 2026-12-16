"""Turn a video into a looping GIF with ffmpeg (two-pass palette: palettegen, then paletteuse).

  python -m vantage gif in.mp4 out.gif --start 4 --duration 10 --width 720 --fps 10
"""
import argparse
import os
import subprocess
import sys
import tempfile


def make_gif(src, dst, start=0., duration=None, width=720, fps=10, speed=1., colors=128, dither='bayer:bayer_scale=4'):
    """Write `dst`. `speed` > 1 plays the clip faster (reported by the caller: do not hide a speed-up)."""
    time_args = ['-ss', str(start)] + (['-t', str(duration)] if duration else [])
    vf = f'setpts=PTS/{speed},fps={fps},scale={width}:-1:flags=lanczos'
    with tempfile.TemporaryDirectory() as tmp:
        palette = os.path.join(tmp, 'palette.png')
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', *time_args, '-i', src, '-vf', f'{vf},palettegen=max_colors={colors}:stats_mode=diff', palette], check=True)
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', *time_args, '-i', src, '-i', palette, '-lavfi',
                        f'{vf}[x];[x][1:v]paletteuse=dither={dither}:diff_mode=rectangle', '-loop', '0', dst], check=True)
    return os.path.getsize(dst)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src'); ap.add_argument('dst')
    ap.add_argument('--start', type=float, default=0.); ap.add_argument('--duration', type=float)
    ap.add_argument('--width', type=int, default=720); ap.add_argument('--fps', type=int, default=10)
    ap.add_argument('--speed', type=float, default=1.); ap.add_argument('--colors', type=int, default=128)
    a = ap.parse_args(argv)
    size = make_gif(a.src, a.dst, a.start, a.duration, a.width, a.fps, a.speed, a.colors)
    print(f'{a.dst}: {size / 1e6:.2f} MB')
    return 0


if __name__ == '__main__':
    sys.exit(main())
