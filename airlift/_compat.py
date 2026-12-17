"""Compatibility fixes for the pinned gym 0.23.1 dependency.

gym 0.23.1 wraps NumPy's ``Generator`` in ``gym.utils.seeding.RandomNumberGenerator``
and pickles it through ``RandomNumberGenerator._generator_ctor``, which accepts a
single bit-generator name.  NumPy 1.25 changed ``Generator.__reduce__`` to pass
two arguments, and NumPy 2 passes a bit-generator instance, so pickling any seeded
environment (``AirliftEnv.save``/``load``, scenario files, joblib workers) fails
with newer NumPy releases.

``apply()`` replaces that constructor with one that accepts every NumPy pickle
format and still returns a ``RandomNumberGenerator``.  The replacement keeps gym's
qualified name, so pickles keep referring to
``gym.utils.seeding.RandomNumberGenerator._generator_ctor`` exactly as before.
"""

_PATCH_FLAG = "_airlift_pickle_compat"


def _generator_ctor(*args, **kwargs):
    from gym.utils.seeding import RandomNumberGenerator
    from numpy.random import _pickle as numpy_pickle

    numpy_ctor = getattr(numpy_pickle, "__generator_ctor")
    generator = numpy_ctor(*args, **kwargs)
    return RandomNumberGenerator(generator.bit_generator)


def apply():
    try:
        from gym.utils import seeding
    except ImportError:  # pragma: no cover - gym is a core dependency
        return

    rng_class = getattr(seeding, "RandomNumberGenerator", None)
    if rng_class is None or getattr(rng_class, _PATCH_FLAG, False):
        return

    _generator_ctor.__module__ = rng_class.__module__
    _generator_ctor.__qualname__ = rng_class.__qualname__ + "._generator_ctor"
    rng_class._generator_ctor = staticmethod(_generator_ctor)
    setattr(rng_class, _PATCH_FLAG, True)
