"""Local-only MatterSim and official MatterGen energy/reference adapters.

Never instantiate an upstream default reference (which may trigger a download).
"""
from pathlib import Path
import math


class MatterSimBackend:
    def __init__(self, checkpoint, device='cpu', reference=None, correction='TRI2024', threshold=0.1):
        self.checkpoint = Path(checkpoint).resolve()
        if not self.checkpoint.is_file():
            raise ValueError('an existing local MatterSim checkpoint is required')
        self.device, self.threshold, self.correction = device, threshold, correction
        self.reference = None
        if reference is not None:
            if correction != 'TRI2024':
                raise ValueError('pinned TRI2024 reference requires TRI2024 corrections')
            from .reference_loader import load_reference
            self.reference = load_reference(Path(reference))
        self.initialization_seconds = None

    def evaluate(self, structure, output_path):
        from mattergen.evaluation.utils.relaxation import relax_structures
        # One structure per call preserves exact candidate correspondence even on failure.
        relaxed, energies = relax_structures([structure], device=self.device,
                                             potential_load_path=str(self.checkpoint))
        if len(relaxed) != 1 or len(energies) != 1 or not math.isfinite(float(energies[0])):
            raise ValueError('incomplete or nonfinite MatterSim output')
        final = relaxed[0]
        final.to(filename=str(output_path), fmt='cif')
        return final, float(energies[0])

    def stability(self, structure, energy):
        if self.reference is None:
            return None
        from mattergen.evaluation.metrics.energy import EnergyMetricsCapability
        from mattergen.evaluation.utils.metrics_structure_summary import MetricsStructureSummary
        from mattergen.evaluation.reference.correction_schemes import TRI110Compatibility2024
        summary = MetricsStructureSummary.from_structure_and_energy(
            structure, energy, original_structure=structure,
            energy_correction_scheme=TRI110Compatibility2024())
        capability = EnergyMetricsCapability([summary], self.reference, self.threshold)
        value = float(capability.energy_above_hull[0])
        if not math.isfinite(value):
            raise ValueError('nonfinite upstream hull energy')
        return value

    def reference_structures(self, structure):
        if self.reference is None:
            return None
        formula = structure.composition.reduced_formula
        # ReferenceDataset offers lazy indexed chemical-system access.
        chemsys = '-'.join(sorted(e.symbol for e in structure.composition.elements))
        return [e.structure for e in self.reference.entries_by_chemsys.get(chemsys, [])
                if e.composition.reduced_formula == formula]

    def close(self):
        if self.reference is not None:
            self.reference.impl.cleanup()
            self.reference = None
