"""Finite wetted volume for CT reactions. Opt-in overlay for the registered native driver."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from geochemistry.v250.multisite import ReactionOwners as RegisteredOwners


def complete_masks(shared, contact, permissions):
    """Cover all wetted mobile growth, retaining the registered rock-only facet.

    Each positive change must be charged once to the total constraint, including
    a sole non-rock support. The original owner has projected out the film.
    """
    mobile = len(contact)
    wet = (contact > 0).astype(float) @ (permissions > 0) > 0
    masks = shared.precipitate
    if wet.shape != masks[:mobile,0].shape or np.any(masks[:mobile,0] & ~wet):
        raise ValueError("Capacity facet exceeds permitted wet supports")
    if np.any(masks[:mobile,1] & ~wet):
        raise ValueError("Exclusive growth outside total support")
    masks[:mobile,0] = wet
    return shared


class ReactionOwners(RegisteredOwners):
    def shared_body_capacity(self):
        return complete_masks(super().shared_body_capacity(), self.mobile.contact, self.mobile.weights)


def install(data):
    """Install only in the rank-zero CT coordinator, after validation of the base plan."""
    from transport_runtime import reaction
    if reaction.ReactionOwners not in (RegisteredOwners, ReactionOwners):
        raise ValueError("Unexpected reaction owner")
    reaction.ReactionOwners = ReactionOwners
    path = Path(__file__)
    data["implementation_source_sha256"] = {
        **data["implementation_source_sha256"], path.name:sha256(path.read_bytes()).hexdigest()}
