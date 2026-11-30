"""Strict tri-state aggregation. None means unavailable, never zero."""


def aggregate(rows, budget):
    selected = rows[:budget]
    result = {'budget': budget, 'attempts': len(selected), 'budget_shortfall': max(0, budget-len(selected))}
    for name in ('stable', 'unique', 'novel', 'sun'):
        values = [r.get(name) for r in selected]
        count = None if any(v is None for v in values) else sum(values)
        result[f'{name}_count'] = count
        result[f'{name}_rate'] = None if count is None or not selected else count / len(selected)
    return result


def budget_curve(rows, budget):
    return [aggregate(rows, k) for k in range(1, budget + 1)]
