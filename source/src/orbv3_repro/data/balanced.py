"""Deterministic budgeted packing within ONE immutable optimizer update.

No model changes, dropping, duplication, padding, or RNG use. Force-loss pairs
are indivisible. A plan is committed only after the optimizer update succeeds.
This opt-in implementation is disabled by default.
"""
from dataclasses import dataclass, asdict
from hashlib import sha256
import json
import math


class BudgetExceeded(ValueError):
    pass


@dataclass(frozen=True)
class Budget:
    atoms: int = 1000
    edges: int = 120000
    attention: int = 250000
    structures: int = 16

    def __post_init__(self):
        if min(self.atoms, self.edges, self.attention, self.structures) <= 0:
            raise ValueError('All budgets must be positive')


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def rank_pair_quotas(samples, world):
    """Distribute indivisible pairs; lower ranks receive the remainder."""
    if world < 1 or samples % 2 or samples < 2 * world:
        raise ValueError('Need at least one complete force2 pair per rank')
    base, extra = divmod(samples // 2, world)
    return [base + (rank < extra) for rank in range(world)]


@dataclass
class Plan:
    slots: list  # [rank][micro][sample index within locked update]
    input_ids: list
    costs: list
    budget: Budget
    cursor: int = 0
    epoch: int = 0

    @property
    def signature(self):
        return digest(asdict(self))

    def audit(self):
        world = len(self.slots)
        k = len(self.slots[0])
        n = len(self.input_ids)
        flat = [i for rank in self.slots for slot in rank for i in slot]
        assert sorted(flat) == list(range(n)), 'missing/duplicated samples'
        assert len(set(self.input_ids)) == n, 'input IDs must be unique'
        assert all(len(rank) == k for rank in self.slots), 'unaligned collectives'
        quotas = rank_pair_quotas(n, world)
        assert all(sum(map(len, slots)) == 2 * quotas[r]
                   for r, slots in enumerate(self.slots))
        for rank in self.slots:
            for slot in rank:
                assert slot and len(slot) % 2 == 0
                assert all(slot[i+1] == slot[i]+1 and slot[i] % 2 == 0
                           for i in range(0, len(slot), 2)), 'force2 pairs changed'
                total = [sum(self.costs[i][d] for i in slot) for d in range(3)]
                assert all(x <= y for x, y in zip(total, [self.budget.atoms,
                            self.budget.edges, self.budget.attention]))
                assert len(slot) <= self.budget.structures
        return {'passed': True, 'world': world, 'samples': n, 'slots_per_rank': k,
                'signature': self.signature, 'micro_sizes': [[len(s) for s in r] for r in self.slots]}


def make_plan(ids, atoms, edges=None, *, world=32, budget=Budget(), cursor=0, epoch=0):
    """LPT-style scheduling of force2 groups across ranks AND micro slots.

    Edges may be exact prebuilt-graph counts, or a safe natoms*120 bound. No
    filtered samples: an oversized force pair fails before any CUDA allocation.
    Integer tie breaks make plans stable independently of Python/global RNG.
    """
    n = len(ids)
    quotas = rank_pair_quotas(n, world)
    if len(atoms) != n or len(set(ids)) != n:
        raise ValueError('Need unique complete force2 samples')
    if edges is None:
        edges = [120*a for a in atoms]
    if len(edges) != n or any(a < 1 or e < 0 for a,e in zip(atoms, edges)):
        raise ValueError('Invalid graph metadata')
    costs = [[int(a), int(e), int(a)*int(a)] for a,e in zip(atoms,edges)]
    caps = [budget.atoms, budget.edges, budget.attention, budget.structures]
    groups = [[sum(costs[i+j][d] for j in (0,1)) for d in range(3)]+[2]
              for i in range(0,n,2)]
    for i,g in enumerate(groups):
        if any(x > cap for x,cap in zip(g,caps)):
            raise BudgetExceeded(f'force2 group {i}, IDs {ids[2*i:2*i+2]}, costs {g} exceeds {caps}; no sample dropped')
    load = lambda g: max(x/cap for x,cap in zip(g,caps))
    order = sorted(range(len(groups)), key=lambda i: (-load(groups[i]),-sum(groups[i][:3]),i))
    lower = max(1, *(math.ceil(sum(g[d] for g in groups)/(caps[d]*world)) for d in range(4)))
    for k in range(lower, min(quotas)+1):
        cells = [[[0]*4 for _ in range(k)] for _ in range(world)]
        slots = [[[] for _ in range(k)] for _ in range(world)]
        counts = [0]*world
        totals = [[0]*4 for _ in range(world)]
        failed = False
        for index,gid in enumerate(order):
            g = groups[gid]
            options=[]
            # First seed every cell: no empty DDP/normalizer slot is permitted.
            for r in range(world):
                if counts[r] == quotas[r]: continue
                for s in range(k):
                    c=cells[r][s]
                    if index < world*k and slots[r][s]: continue
                    new=[a+b for a,b in zip(c,g)]
                    if any(x > cap for x,cap in zip(new,caps)): continue
                    options.append(((load(new),load(totals[r]),counts[r],s,r),r,s,new))
            if not options:
                failed=True;break
            _,r,s,new=min(options)
            cells[r][s]=new;slots[r][s].extend([2*gid,2*gid+1]);counts[r]+=1
            totals[r]=[a+b for a,b in zip(totals[r],g)]
        if not failed:
            plan=Plan(slots,list(ids),costs,budget,cursor,epoch);plan.audit();return plan
    raise BudgetExceeded('No aligned packing found; fail before training, never silently drop samples')


class UpdateCursor:
    """Transactional cursor. Prefetch/planning never advances checkpoint state."""
    def __init__(self, sample_cursor=0, epoch=0, data_fingerprint='', seed=20250904):
        self.sample_cursor=sample_cursor;self.epoch=epoch
        self.data_fingerprint=data_fingerprint;self.seed=seed;self.pending=None

    def stage(self, plan):
        if self.pending is not None: raise RuntimeError('Uncommitted update')
        if (plan.cursor,plan.epoch)!=(self.sample_cursor,self.epoch): raise ValueError('Wrong cursor')
        plan.audit();self.pending=plan

    def commit(self, signature):
        if self.pending is None or signature != self.pending.signature: raise ValueError('Wrong plan')
        self.sample_cursor+=len(self.pending.input_ids);self.pending=None

    def state_dict(self):
        return {'version':1,'sample_cursor':self.sample_cursor,'epoch':self.epoch,
                'data_fingerprint':self.data_fingerprint,'seed':self.seed}

    @classmethod
    def restore(cls,state,*,data_fingerprint,seed):
        if state['version']!=1 or state['data_fingerprint']!=data_fingerprint or state['seed']!=seed:
            raise ValueError('Data/seed/cursor contract mismatch')
        return cls(state['sample_cursor'],state['epoch'],data_fingerprint,seed)


class PlannedBatches(list):
    """Trainer marker with validated optimizer-update identity and slot count."""
    def __init__(self, batches, plan, rank):
        super().__init__(batches)
        self.plan=plan;self.rank=rank
        self.plan.audit()
        if len(self)!=len(plan.slots[rank]): raise ValueError('Wrong slot count')
        if [len(x.n_node) for x in self] != [len(x) for x in plan.slots[rank]]:
            raise ValueError('Batch structures differ from plan')
        self.samples_per_rank=sum(map(len, plan.slots[rank]))
        self.global_samples=len(plan.input_ids)

    def loss_weight(self, local_micro_samples):
        """DDP averages ranks, so uneven shares must use global sample weight."""
        return len(self.plan.slots) * local_micro_samples / self.global_samples


class BalancedUpdateLoader:
    """Opt-in optimizer-window loader, separate from the legacy micro loader.

    ``source_sampler`` is the original global-permutation sampler. Its full
    epoch order and atom metadata stay authoritative. Epoch transitions/tail
    policy remain the caller's responsibility: an incomplete GBS never trains.
    Checkpoints call state_dict only at optimizer boundaries; planning and
    materialization cannot consume a checkpoint cursor. The prototype has no
    multiprocessing prefetch; Trainer.fit uses it only when explicitly enabled.
    """
    def __init__(self, source_sampler, dataset, collate, *, rank, world,
                 global_batch_size=2048, budget=Budget(), data_fingerprint):
        if source_sampler.sampling_mode != 'global_permutation':
            raise ValueError('Requires original global permutation')
        rank_pair_quotas(global_batch_size, world)
        self.source=source_sampler;self.dataset=dataset;self.collate=collate
        self.rank=rank;self.world=world;self.gbs=global_batch_size;self.budget=budget
        self.cursor=UpdateCursor(source_sampler.sample_cursor,source_sampler.epoch,
                                 data_fingerprint,source_sampler.seed)

    def next_update(self):
        if self.cursor.pending is not None: raise RuntimeError('Previous optimizer update uncommitted')
        start=self.cursor.sample_cursor
        ids=list(map(int,self.source._global_order()[start:start+self.gbs]))
        if len(ids)!=self.gbs: raise StopIteration
        sizes=self.source._global_sizes()
        plan=make_plan(ids,[int(sizes[i]) for i in ids],world=self.world,
                       budget=self.budget,cursor=start,epoch=self.cursor.epoch)
        batches=[]
        for slot in plan.slots[self.rank]:
            graphs=[]
            for i in slot:
                # Bound read-only shard handles in synchronous loading; graph
                # contents and per-item seeded augmentation are unchanged.
                if len(getattr(self.dataset, '_databases', {})) >= 128:
                    self.dataset._close_connections()
                graphs.append(self.dataset[ids[i]])
            batch=self.collate(graphs)
            if int(batch.n_node.sum())>self.budget.atoms or int(batch.n_edge.sum())>self.budget.edges:
                raise BudgetExceeded('Actual constructed graph exceeds plan budget; cursor not consumed')
            batches.append(batch)
        self.cursor.stage(plan)
        return PlannedBatches(batches,plan,self.rank)

    def mark_consumed(self, signature):
        self.cursor.commit(signature)
        # Retain the native checkpoint schema; its cursor means completed
        # training samples and advances once per successful optimizer update.
        self.source.sample_cursor = self.cursor.sample_cursor
        self.source.shard_cursor = 0

    def state_dict(self):
        return {'cursor':self.cursor.state_dict(),'budget':asdict(self.budget),
                'world':self.world,'global_batch_size':self.gbs,'algorithm':('pair-lpt-v2-global-weight' if self.gbs % (2*self.world) else 'pair-lpt-v1')}

    def load_state_dict(self,state):
        contract={k:state[k] for k in ('budget','world','global_batch_size','algorithm')}
        expected={k:self.state_dict()[k] for k in contract}
        if contract!=expected: raise ValueError('Packing contract differs on resume')
        self.cursor=UpdateCursor.restore(state['cursor'],data_fingerprint=self.cursor.data_fingerprint,
                                         seed=self.source.seed)
        self.source.set_epoch(self.cursor.epoch)
        if hasattr(self.dataset,'set_epoch'): self.dataset.set_epoch(self.cursor.epoch)
