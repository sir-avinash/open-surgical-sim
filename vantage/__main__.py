"""`python -m vantage <command> ...` dispatches to the command-line tools in `vantage.scripts`."""
import importlib
import importlib.util
import sys

COMMANDS = {
    'episode': ('vantage.scripts.run_episode', 'run the scripted oracle of one task on the CPU and print a JSON summary'),
    'generate': ('vantage.scripts.generate_toy_dataset', 'physics + render one wave of the toy dataset (needs Isaac Sim)'),
    'assemble': ('vantage.scripts.assemble_toy_dataset', 'assemble generator output into h5 files, index and splits'),
    'synthetic': ('vantage.scripts.make_synthetic_dataset', 'write a small synthetic dataset without physics or rendering'),
    'validate': ('vantage.scripts.validate_toy_format', 'validate an assembled dataset: storage, labels, loader, splits, noise (F1-F12)'),
    'validate-raw': ('vantage.scripts.validate_toy_dataset', 'validate generator output: viewpoints, randomization, determinism, success, contrast'),
    'validate-geometry': ('vantage.scripts.validate_toy_geometry', 'check camera labels against rendered tool-tip markers'),
    'validate-rules': ('vantage.scripts.validate_toy_rules', 'check the viewpoint clearance, contrast and exposure rules'),
    'grid': ('vantage.scripts.make_toy_grid', 'build the multi-view grid video and contact sheets from a dataset'),
    'gif': ('vantage.scripts.make_gif', 'turn a video into a looping GIF with ffmpeg (two-pass palette)'),
    'visuomotor': ('vantage.scripts.vm_run', 'run the vision-only NeedleRings controller (needs Isaac Sim)'),
}


def available():
    out = {}
    for name, (module, text) in COMMANDS.items():
        try:
            if importlib.util.find_spec(module) is not None:
                out[name] = (module, text)
        except ModuleNotFoundError:
            continue
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = available()
    if not argv or argv[0] in ('-h', '--help'):
        print('usage: python -m vantage <command> [options]   (each command accepts --help)\n')
        for name, (_, text) in commands.items():
            print(f'  {name:<11} {text}')
        return 0
    if argv[0] == '--version':
        from vantage import __version__
        print(__version__)
        return 0
    if argv[0] not in commands:
        print(f'unknown command {argv[0]!r}; available: {", ".join(commands)}', file=sys.stderr)
        return 2
    module = importlib.import_module(commands[argv[0]][0])
    sys.argv = [f'python -m vantage {argv[0]}'] + argv[1:]
    result = module.main()
    return 0 if result is None else result


if __name__ == '__main__':
    sys.exit(main())
