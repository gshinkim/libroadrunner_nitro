"""Release description for a GitHub Release of roadrunner-nitro: what it is and a pip install command per wheel.

    python .github/release_notes.py <owner/repo> <tag> <folder with the wheels>   -> markdown on stdout

Run by .github/workflows/wheels.yml for each v* tag; the commands link to that release's own wheel files.
"""
import os
import sys

# wheel platform tag (a substring of the file name) -> what a tester calls the platform
PLATFORMS = [
    ('win_amd64', 'Windows (x64)'),
    ('macosx_11_0_arm64', 'macOS (Apple Silicon)'),
    ('macosx_10_12_x86_64', 'macOS (Intel)'),
    ('manylinux_2_28_x86_64', 'Linux (x86_64)'),
    ('manylinux_2_28_aarch64', 'Linux (ARM64)'),
]


def main(repo, tag, folder):
    wheels = sorted(f for f in os.listdir(folder) if f.endswith('.whl'))
    base = 'https://github.com/%s/releases/download/%s/' % (repo, tag)
    version = tag.lstrip('v')
    candidate = any(x in version for x in ('rc', 'a', 'b'))
    out = ['## roadrunner-nitro %s' % version, '',
           'An extended version of [libroadrunner](https://github.com/sys-bio/roadrunner): the same Python API and '
           'results, plus model fitting and bifurcation analysis. Use it as '
           '`import roadrunner_nitro as roadrunner`.', '',
           'It also fits models to data (`roadrunner_nitro.fit`, and `rrc_fit.h` in the C library): PEtab problems '
           '(versions 1 and 2) or a model and a data table, exact gradients (also through events that change '
           'species, parameters or compartment sizes), multistart with four local optimizers (trust-region least '
           'squares, Levenberg-Marquardt, L-BFGS-B, Nelder-Mead) and global optimizers, Fisher and profile '
           'likelihood intervals, the bootstrap, priors, and residuals. Bifurcation analysis '
           '(`roadrunner_nitro.bifurcation`, `rrc_bif.h`): steady states followed in a parameter with their '
           'stability, folds, branch points and Hopf points located and classified, fold and Hopf curves in two '
           'parameters, periodic orbits and automatic diagrams. Bode plots (`RoadRunner.bode`, `rrc_bode.h`): the '
           'frequency response at the steady state, exact. Documentation: '
           'https://hsauro.github.io/libroadrunner_nitro/', '']
    if candidate:
        out += ['**Release candidate for testing.** Please report problems as issues on this repository.', '']
    out += ['### Install', '',
            'Needs Python 3.10 or newer; no Rust or compiler. Pick the line for your computer:', '',
            '| Platform | Command |', '| --- | --- |']
    for key, label in PLATFORMS:
        for w in wheels:
            if key in w:
                out.append('| %s | `pip install %s%s` |' % (label, base, w))
    rest = [w for w in wheels if not any(k in w for k, _ in PLATFORMS)]
    for w in rest:
        out.append('| other | `pip install %s%s` |' % (base, w))
    out += ['', 'Check it: `python -c "import roadrunner_nitro as rn; print(rn.__version__)"`', '',
            'The wheels and the source package are also listed under **Assets** below.']
    print('\n'.join(out))


if __name__ == '__main__':
    main(*sys.argv[1:4])
