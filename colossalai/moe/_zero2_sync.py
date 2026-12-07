"""Fixed post-backward gradient schedules for the MoE ZeRO-2 optimizer.

Only whole optimizer-owned Parameters have presence bits. A zero gradient is
present; a missing gradient is synthesized only when another replica used that
Parameter. The helper does not own gradient stores or optimizer state, so skipping
a globally unused Parameter cannot discard an earlier microbatch's gradients.
"""

import hashlib
import json

import torch
import torch.distributed as dist


class MoeZero2GradSync:
    """Agree presence and drain one semantic replica group at a time.

    ``working_param_groups`` is the original working-Parameter mapping retained
    by LowLevelZeroOptimizer, not the underlying optimizer's temporary master list.
    ``group_order`` starts with the dense DP group, which must contain every rank
    in subsequent routed-expert replica subgroups. With tensor parallelism each
    replica group contains only copies of the same TP coordinate.
    Group deduplication uses object identity, matching ``param_to_pg`` and the
    existing ZeRO stores. Membership, ordering and tensor metadata are static.

    Collectives below exchange only metadata and presence. The optimizer supplies
    its real bucket insertion and reduce-scatter callbacks. It must disable its
    gradient hooks and ensure all stores are empty at each group boundary.
    """

    def __init__(
        self,
        working_param_groups,
        param_to_pg,
        named_parameters,
        group_order,
        *,
        tracked_parameters=None,
        tp_group=None,
    ):
        self._working = working_param_groups
        self._param_to_pg = param_to_pg
        self._tp_group = tp_group
        self._groups = []
        for group in group_order:
            if not any(group is existing for existing in self._groups):
                self._groups.append(group)
        self._group_keys = tuple(working_param_groups)
        self._members = [(key, tuple(working_param_groups[key])) for key in self._group_keys]
        self._entries = [[] for _ in self._groups]
        self._snapshots = []
        self._tracked = []
        self._device = torch.device("cpu")
        errors = []
        if tracked_parameters is not None:
            for parameter in tracked_parameters:
                if isinstance(parameter, torch.nn.Parameter):
                    if not self._tracked:
                        self._device = parameter.device
                    self._tracked.append((parameter, self._signature(parameter)))
                else:
                    errors.append("tracked optimizer ownership must refer to Parameters")
        names = {}
        for name, parameter in named_parameters:
            names.setdefault(id(parameter), []).append(name)
        seen = set()
        metadata = [[] for _ in self._groups]
        for optimizer_group, parameters in self._members:
            for position, parameter in enumerate(parameters):
                if not isinstance(parameter, torch.nn.Parameter):
                    errors.append("optimizer ownership must refer to Parameters")
                    continue
                if not self._snapshots:
                    self._device = parameter.device
                if id(parameter) in seen:
                    errors.append("a Parameter occurs more than once in the optimizer schedule")
                    continue
                seen.add(id(parameter))
                aliases = sorted(set(names.get(id(parameter), [])))
                if not aliases:
                    errors.append("an optimizer Parameter has no model name")
                group = param_to_pg.get(parameter)
                group_index = next((index for index, candidate in enumerate(self._groups) if group is candidate), None)
                if parameter not in param_to_pg or group_index is None:
                    errors.append("an optimizer Parameter has no group in group_order")
                    continue
                signature = self._signature(parameter)
                self._snapshots.append((parameter, group, signature))
                descriptor = {
                    "optimizer_group": optimizer_group,
                    "position": position,
                    "names": aliases,
                    "shape": list(parameter.shape),
                    "stride": list(parameter.stride()),
                    "dtype": str(parameter.dtype),
                    # Device indices are rank-local; device types must agree.
                    "device_type": parameter.device.type,
                    "requires_grad": parameter.requires_grad,
                    "layout": str(parameter.layout),
                }
                metadata[group_index].append(descriptor)
                if parameter.requires_grad:
                    self._entries[group_index].append((optimizer_group, parameter))
        if not self._groups:
            if errors or any(parameters for _, parameters in self._members):
                raise RuntimeError("MoE ZeRO-2 schedule requires a dense replica group")
            return
        # Every group exchanges the same fixed packet size, even when its parameter
        # schedule is empty or locally invalid. No variable-size presence is sent
        # before these schemas have been checked.
        for group, descriptors in zip(self._groups, metadata):
            # Even an empty optimizer group participates in step's norm loop.
            # Compare the complete ordered key schema on every replica group,
            # rather than inferring it from parameters that happened to exist.
            schema = {"optimizer_group_keys": self._group_keys, "parameters": descriptors}
            if tp_group is not None:
                # Equal-shaped left and right TP slices are different parameters.
                schema["tp_rank"] = dist.get_rank(tp_group)
            digest = hashlib.sha256(json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()).digest()
            packet = torch.tensor([int(bool(errors)), *digest], dtype=torch.int32, device=self._device)
            gathered = [torch.empty_like(packet) for _ in range(dist.get_world_size(group))]
            dist.all_gather(gathered, packet, group=group)
            if any(bool(other[0].item()) or not torch.equal(other[1:], packet[1:]) for other in gathered):
                errors.append("replicas disagree about the optimizer-owned parameter schedule")
        # A mismatch in one expert subgroup must also stop the other subgroups
        # before any rank starts gradient communication on the shared dense group.
        self._agree_valid("; ".join(errors))

    @staticmethod
    def _signature(parameter):
        return (
            tuple(parameter.shape),
            tuple(parameter.stride()),
            parameter.dtype,
            parameter.device,
            parameter.requires_grad,
            parameter.layout,
        )

    def _agree_valid(self, local_error):
        if not self._groups:
            return
        invalid = torch.tensor([int(bool(local_error))], dtype=torch.int32, device=self._device)
        dist.all_reduce(invalid, op=dist.ReduceOp.MAX, group=self._groups[0])
        if self._tp_group is not None:
            # All DP rows must agree before the optimizer enters TP norm collectives.
            dist.all_reduce(invalid, op=dist.ReduceOp.MAX, group=self._tp_group)
        if invalid.item():
            detail = local_error or "another replica reported an invalid schedule"
            raise RuntimeError(f"MoE ZeRO-2 schedule validation failed: {detail}")

    def _local_error(self):
        try:
            if tuple(self._working) != self._group_keys:
                return "optimizer group membership or order changed after initialization"
            for key, parameters in self._members:
                if tuple(id(parameter) for parameter in self._working[key]) != tuple(
                    id(parameter) for parameter in parameters
                ):
                    return "optimizer Parameter membership or order changed after initialization"
            for parameter, group, signature in self._snapshots:
                if self._param_to_pg.get(parameter) is not group or self._signature(parameter) != signature:
                    return "Parameter metadata, requires_grad, or replica group changed after initialization"
                if parameter.grad is not None and parameter.grad.layout != torch.strided:
                    return "sparse gradients are unsupported by the dense ZeRO-2 buckets"
            for parameter, signature in self._tracked:
                if self._signature(parameter) != signature:
                    return "an original optimizer Parameter changed metadata or requires_grad after initialization"
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as error:
            # Do not leave peers entering presence collectives when this rank's
            # originally valid working mapping has become malformed.
            return f"optimizer schedule metadata became invalid ({type(error).__name__})"
        return ""

    def validate(self, *, invalid_reason=None):
        """Agree validity before an optimizer operation, without reducing gradients.

        The owner may report invalid master membership or unreduced gradients via
        ``invalid_reason`` so that every dense replica stops before later step
        collectives, including gradient norm and parameter all-gather.
        """
        local_error = "; ".join(error for error in (self._local_error(), invalid_reason) if error)
        self._agree_valid(local_error)

    def reduce(self, add_to_bucket, flush, assert_empty, *, invalid_reason=None):
        """Queue current gradients, preserving accumulated shards from earlier calls.

        ``add_to_bucket(parameter, optimizer_group_id)`` and ``flush()`` remain
        owned by ZeRO. A flush must finish/reset its current bucket before return.
        All other buckets must stay empty throughout the current group's work.
        """
        pending_error = None
        if not invalid_reason and not self._local_error():
            try:
                assert_empty()
            except (AssertionError, RuntimeError, ValueError) as error:
                pending_error = f"pending bucket state before gradient scheduling: {error}"
        self.validate(invalid_reason=invalid_reason or pending_error)
        for group, entries in zip(self._groups, self._entries):
            if entries:
                presence = torch.tensor(
                    [int(parameter.grad is not None) for _, parameter in entries],
                    dtype=torch.int32,
                    device=self._device,
                )
                dist.all_reduce(presence, op=dist.ReduceOp.MAX, group=group)
                for (optimizer_group, parameter), active in zip(entries, presence.tolist()):
                    if not active:
                        continue
                    if parameter.grad is None:
                        parameter.grad = torch.zeros_like(parameter)
                    add_to_bucket(parameter, optimizer_group)
            flush()
            assert_empty()
