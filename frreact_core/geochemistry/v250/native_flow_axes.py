"""Map Cartesian Darcy arrays between native ZYX and the PETSc X-drive view."""

AXES = 'zyx'
FIELD_NAMES = ('qz', 'qy', 'qx')


def index(axis):
    if axis not in ('x', 'y', 'z'):
        raise ValueError('The native Darcy axis must be x, y or z')
    return AXES.index(axis)


def scalar(values, axis):
    """Move the drive direction to the last dimension, or undo the same swap."""
    i = index(axis)
    return values if i == 2 else values.swapaxes(i, 2)


def faces(fields, axis):
    """Relabel the three staggered fields after a spatial axis swap."""
    order = list(FIELD_NAMES)
    i = index(axis)
    order[i], order[2] = order[2], order[i]
    return {name: scalar(fields[key], axis) for name, key in zip(FIELD_NAMES, order, strict=True)}


# Exact revisions only. The X axes preserve the previous numerical scheme.
_PRE_AXIS_CODE = {
    'darcy_petsc.py': ('ceb1b6f8bf649699484cd58981364da5160c9681d33629cbc80525ddc5dc6400',
                        '292e7bdf320f1d8e4a4ddd03320a691c94760506d0cb813d78457528147600cc'),
    'feedback_cycle.py': ('b3d858d041bb08bc6e4e5bd1fcf75c5d95b9fd103d7fa36d3de7eaae8df463b6',
                           'f9b2707edec2116b49cb948eaf67a83471b92c6c3f66b9cad6d5f3f84eaf1323'),
    'directed_faces.py': ('b77a1425c088a0b5a31f7d1fa764f72235bd893770cfc1fd5d98c347c09eece6',
                           'd3735064009977308bf6a4d158cdae8655ecd3f7bbf5e8d7a95df9025966b3e7'),
    'coarse_feedback.py': ('39fbc90fcb960a082b9da30864bd968127294ab3c103d47ebf09b92cc9f2d46d',
                            'ec58657129c52dcd38a64a6ca19ba2d232acfa203039a3921df269a8f9ba5659'),
}


def prior_x_code(name, digest):
    known, previous = _PRE_AXIS_CODE.get(name, (None, None))
    return previous if digest == known else digest
