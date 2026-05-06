"""
PhysiCell Integration Module — LGG-ABM
=======================================
Segundo nivel de resolución: simulación espacial con PhysiCell/BioFVM
para perfiles de pacientes representativos identificados en la cohorte virtual.

Flujo:
  VirtualPatient (parámetros ODE)
      ↓ mapper.py        — conversión de unidades + mapeo biológico
  PhysiCell values dict
      ↓ xml_writer.py    — genera PhysiCell_settings.xml por paciente
  PhysiCell XML
      ↓ runner.py        — compila y ejecuta ./project, lee output CSV
  PhysiCell trajectories
      ↓ comparator.py    — valida cruzando ODE trayectoria vs PhysiCell
  Figuras de comparación

Uso típico:
    from physicell.mapper    import ode_to_physicell
    from physicell.xml_writer import write_patient_xml
    from physicell.runner    import run_physicell
    from physicell.comparator import compare_ode_physicell
"""

from .mapper     import ode_to_physicell, PhysiCellParams
from .xml_writer import write_patient_xml
from .runner     import run_physicell, read_physicell_output
from .comparator import compare_ode_physicell

__all__ = [
    "ode_to_physicell", "PhysiCellParams",
    "write_patient_xml",
    "run_physicell", "read_physicell_output",
    "compare_ode_physicell",
]
