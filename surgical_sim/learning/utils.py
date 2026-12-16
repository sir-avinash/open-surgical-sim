"""Adapted from SurRoL Dev cb797f3 (MIT, Copyright 2021 Med-AIR@CUHK).

The learning equations and source quirks are retained. See provenance.json
and LICENSE for source files and the scope of platform adaptations.
"""


class AttrDict(dict):
    __setattr__ = dict.__setitem__

    def __getattr__(self, attr):
        # Take care that getattr() raises AttributeError, not KeyError.
        # Required e.g. for hasattr(), deepcopy and OrderedDict.
        try:
            return self.__getitem__(attr)
        except KeyError:
            raise AttributeError("Attribute %r not found" % attr)

    def __getstate__(self):
        return self

    def __setstate__(self, d):
        self = d

import itertools
from functools import reduce
import numpy as np

def listdict2dictlist(LD):
    """ Converts a list of dicts to a dict of lists """

    # Take intersection of keys
    keys = reduce(lambda x,y: x & y, (map(lambda d: d.keys(), LD)))
    return AttrDict({k: [dic[k] for dic in LD] for k in keys})

def joinListDictList(LDL):
    """Joins a list of dictionaries that contain lists."""
    DLL = listdict2dictlist(LDL)
    return type(LDL[0])({k: np.array(list(itertools.chain.from_iterable(DLL[k]))) for k in DLL})

def joinListDict(LD):
    """Joins a list of dictionaries that contain lists."""
    DL = listdict2dictlist(LD)
    return type(LD[0])({k: np.array(DL[k]) for k in DL})

def joinListList(LL):
    """Joins a list of dictionaries that contain lists."""
    return type(LL[0])(itertools.chain.from_iterable(LL))
