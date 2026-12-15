"""Run `evc3d evolve` with different weight mutation sizes.

usage: evolve_with_weight_std.py [--neural-weight-std S] [--neural-init-std S]
                                 [--brain-weight-std S] [evolve options...]

--neural-weight-std  smallest neural weight mutation step (Genotype.MIN_NEURAL_WEIGHT_MUTATION_STD)
--neural-init-std    weights of newly created neural connections (Genotype.NEURAL_INITIALIZATION_STD)
--brain-weight-std   smallest graph-brain weight mutation step (Genotype.MIN_BRAIN_WEIGHT_MUTATION_STD)

Options not given keep their defaults. (The first mutation-size experiment ran
before --neural-init-std existed; there --neural-weight-std also set the
initialization, which does not matter for a fixed body that starts at zero.)
Mutation happens in the main process and workers only evaluate, so the override
applies to every child.
"""
import sys
from evc3d.cli import main
from evc3d.genotype import Genotype

SETTINGS = {
    "--neural-weight-std": "MIN_NEURAL_WEIGHT_MUTATION_STD",
    "--neural-init-std": "NEURAL_INITIALIZATION_STD",
    "--brain-weight-std": "MIN_BRAIN_WEIGHT_MUTATION_STD",
}

if __name__ == "__main__":
    args = sys.argv[1:]
    for option, attribute in SETTINGS.items():
        if option in args:
            index = args.index(option)
            setattr(Genotype, attribute, float(args[index + 1]))
            del args[index:index + 2]
    main(["evolve", *args])
